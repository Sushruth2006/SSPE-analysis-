"""Zero-Shot External Clinical Validation on Temple University Hospital (TUH) EEG Corpora.

Evaluates frozen `sspe_transformer_v3.pth` (unified Common Average Reference, `montage_mode="average"`,
production `120 uV` block-max sieve) strictly 100% zero-shot across 4 pre-registered, patient-disjoint
Temple University Hospital clinical cohorts (`data/benchmarks/tuh/tuh_selection_manifest.json`):
- `TUH_TUEV_GPED`      : TUEV v2.0.1 `eval` Generalized Periodic Epileptiform Discharges (closest SSPE mimic!)
- `TUH_TUEV_PLED_SPSW` : TUEV v2.0.1 `eval` Periodic Lateralized Discharges & Spike-and-Slow-Wave
- `TUH_TUSZ_Seizure`   : TUSZ v2.0.6 `eval` Adult/Pediatric Hospital Seizures (ABSZ, TCSZ, GNSZ, FNSZ, CPSZ)
- `TUH_TUSL_Slowing`   : TUSL v2.0.1 Diffuse Encephalopathy Slowing

Strict DUA & Privacy Compliance:
- Raw TUH `.edf` and annotation files remain strictly inside gitignored `data/benchmarks/tuh/`.
- Only aggregate metrics and de-identified TUH recording IDs are written to `eval_results/tuh_mimics_report.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmark_neuro import _evaluate_non_sspe_recording
from evalmetric import _build_signal_config_from_meta, _json_safe, _resolve_device_routing
from sspe_core.checkpoint import load_checkpoint
from sspe_core.preprocessing import load_and_preprocess_edf
from sspe_core.runtime import InferenceEngine
from sspe_core.utils import configure_logging


_TUEV_CODE_MAP: dict[str, tuple[str, int]] = {
    "1": ("SPSW", 3),
    "2": ("GPED", 3),
    "3": ("PLED", 3),
    "4": ("EYEM", 1),
    "5": ("ARTF", 1),
    "6": ("BCKG", 2),
}


def _merge_intervals(intervals: list[tuple[float, float]], gap_tol: float = 0.25) -> list[tuple[float, float]]:
    """Merge overlapping or nearly touching `(start, end)` intervals."""
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + gap_tol:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(a, b) for a, b in merged]


def _rows_to_events_df(rows: list[dict[str, Any]], dur_s: float) -> pd.DataFrame:
    """Convert merged `(onset, end, trial_type, label)` rows to standard BIDS-style DataFrame."""
    if not rows:
        return pd.DataFrame(
            [
                {
                    "onset": 0.0,
                    "duration": float(dur_s),
                    "trial_type": "BACKGROUND",
                    "center": float(dur_s) / 2.0,
                    "end": float(dur_s),
                    "raw_trial_type": "BACKGROUND",
                    "label": 2,
                }
            ]
        )
    out = pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)
    out["onset"] = np.clip(out["onset"].astype(float), 0.0, float(dur_s))
    out["end"] = np.clip(out["end"].astype(float), out["onset"], float(dur_s))
    out["duration"] = np.maximum(out["end"] - out["onset"], 0.0)
    out["center"] = out["onset"] + 0.5 * out["duration"]
    out = out[out["duration"] > 0.05].reset_index(drop=True)
    if out.empty:
        return _rows_to_events_df([], dur_s)
    return out


def parse_tuev_rec_to_events_df(rec_path: Path, dur_s: float) -> pd.DataFrame:
    """Parse TUH TUEV `.rec` (`chan,start,stop,code`) into merged recording-level event intervals."""
    by_label: dict[tuple[str, int], list[tuple[float, float]]] = {}
    if rec_path.exists():
        for ln in rec_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split(",")
            if len(parts) < 4:
                continue
            code = parts[3].strip()
            if code not in _TUEV_CODE_MAP:
                continue
            try:
                s = float(parts[1])
                e = float(parts[2])
            except ValueError:
                continue
            key = _TUEV_CODE_MAP[code]
            by_label.setdefault(key, []).append((s, e))

    rows: list[dict[str, Any]] = []
    for (ttype, cls_id), spans in by_label.items():
        for s, e in _merge_intervals(spans):
            rows.append(
                {
                    "onset": s,
                    "end": e,
                    "trial_type": ttype,
                    "raw_trial_type": ttype,
                    "label": int(cls_id),
                }
            )
    return _rows_to_events_df(rows, dur_s)


def parse_tuh_csv_to_events_df(csv_path: Path, dur_s: float) -> pd.DataFrame:
    """Parse TUH TUSZ / TUSL `.csv` (`channel,start_time,stop_time,label,confidence`) into merged events."""
    by_label: dict[tuple[str, int], list[tuple[float, float]]] = {}
    if csv_path.exists():
        lines = [
            ln.strip()
            for ln in csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
        for ln in lines[1:]:
            parts = ln.split(",")
            if len(parts) < 4:
                continue
            lb = parts[3].strip().lower()
            try:
                s = float(parts[1])
                e = float(parts[2])
            except ValueError:
                continue
            if lb == "bckg":
                key = ("BACKGROUND", 2)
            elif lb in ("eyem", "artf", "chew", "shiv", "elpp", "musc"):
                key = (lb.upper(), 1)
            else:
                key = (lb.upper(), 3)
            by_label.setdefault(key, []).append((s, e))

    rows: list[dict[str, Any]] = []
    for (ttype, cls_id), spans in by_label.items():
        for s, e in _merge_intervals(spans):
            rows.append(
                {
                    "onset": s,
                    "end": e,
                    "trial_type": ttype,
                    "raw_trial_type": ttype,
                    "label": int(cls_id),
                }
            )
    return _rows_to_events_df(rows, dur_s)


def _edf_signal_payload_hash(edf_path: Path, n_bytes: int = 65536) -> str:
    """Hash the post-header EDF waveform bytes to detect hidden TUEV session duplicates."""
    with open(edf_path, "rb") as f:
        hdr = f.read(256)
        try:
            hdr_bytes = int(hdr[184:192].decode("ascii", errors="ignore").strip() or "256")
        except ValueError:
            hdr_bytes = 256
        f.seek(max(hdr_bytes, 256))
        payload = f.read(n_bytes)
    return hashlib.sha256(payload).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-shot external validation on Temple University Hospital (TUH) EEGs.")
    parser.add_argument("--weights", type=str, default="sspe_transformer_v3.pth")
    parser.add_argument("--manifest", type=str, default="data/benchmarks/tuh/tuh_selection_manifest.json")
    parser.add_argument("--out-json", type=str, default="eval_results/tuh_mimics_report.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--amp-threshold-uv", type=float, default=120.0)
    parser.add_argument("--max-duration-sec", type=float, default=0.0, help="0 = full recording")
    args = parser.parse_args()

    logger = configure_logging("INFO", name="tuh_bench")
    t0 = time.time()

    man_p = Path(args.manifest)
    if not man_p.exists():
        logger.error("TUH selection manifest not found at %s", man_p)
        return 1
    manifest = json.loads(man_p.read_text(encoding="utf-8"))

    tuh_base = man_p.parent
    corpus_roots = {
        "TUH_TUEV_GPED": tuh_base / "tuev_v201" / "edf" / "eval",
        "TUH_TUEV_PLED_SPSW": tuh_base / "tuev_v201" / "edf" / "eval",
        "TUH_TUSZ_Seizure": tuh_base / "tusz_v206" / "edf" / "eval",
        "TUH_TUSL_Slowing": tuh_base / "tusl_v201" / "edf",
    }

    records_to_run: list[dict[str, Any]] = []
    for sg in ("TUH_TUEV_GPED", "TUH_TUEV_PLED_SPSW", "TUH_TUSZ_Seizure", "TUH_TUSL_Slowing"):
        root = corpus_roots[sg]
        for rec in manifest.get(sg, []):
            edf_p = root / rec["rel_edf"]
            lbl_p = root / rec["rel_label"]
            note = ""
            if sg == "TUH_TUEV_GPED":
                note = f"TUEV eval GPED={rec.get('n_gped', 0)} PLED={rec.get('n_pled', 0)} SPSW={rec.get('n_spsw', 0)}"
            elif sg == "TUH_TUEV_PLED_SPSW":
                note = f"TUEV eval PLED={rec.get('n_pled', 0)} SPSW={rec.get('n_spsw', 0)}"
            elif sg == "TUH_TUSZ_Seizure":
                note = f"TUSZ eval dom={rec.get('dominant_seizure', '')} sz_ch_sec={rec.get('sz_ch_sec', 0)}"
            else:
                note = f"TUSL slow_rows={rec.get('slow_rows', 0)} seiz_rows={rec.get('seiz_rows', 0)}"
            records_to_run.append(
                {
                    "subgroup": sg,
                    "recording_id": f"{rec['patient_id']}_{Path(rec['rel_edf']).stem}",
                    "patient_id": str(rec["patient_id"]),
                    "edf_path": edf_p,
                    "label_path": lbl_p,
                    "clinical_note": note,
                }
            )

    model, meta = load_checkpoint(args.weights, device="cpu", for_inference=True)
    sig_cfg = _build_signal_config_from_meta(meta)
    cal_meta = dict(meta.get("calibration") or {})
    threshold = float(cal_meta.get("optimal_threshold", 0.50))
    temperature = float(cal_meta.get("temperature", 1.0))
    class_bias = cal_meta.get("class_bias")
    amp_thr = float(args.amp_threshold_uv)
    cond_dim = int(model.config.cond_dim)

    inf_cfg, enable_ov, pt_dev = _resolve_device_routing(
        args.device, batch_size=int(args.batch_size), threshold=threshold
    )
    engine = InferenceEngine(
        model=model,
        inference_cfg=inf_cfg,
        signal_cfg=sig_cfg,
        temperature=temperature,
        class_bias=class_bias,
        enable_openvino=enable_ov,
        pytorch_device=pt_dev,
    )

    logger.info(
        "Evaluating %d Temple University Hospital (TUH) EEGs zero-shot | weights=%s | backend=%s | thr=%.2f | sieve=%.0f uV | montage=%s",
        len(records_to_run), args.weights, engine.backend_name, threshold, amp_thr, sig_cfg.montage_mode,
    )

    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    seen_payload_hashes: dict[str, str] = {}
    for idx, rec in enumerate(records_to_run, 1):
        edf_p: Path = rec["edf_path"]
        lbl_p: Path = rec["label_path"]
        rid = str(rec["recording_id"])
        sg = str(rec["subgroup"])
        if not edf_p.exists():
            logger.warning("[%02d/%02d] Missing %s — skipping", idx, len(records_to_run), edf_p)
            skipped.append({"recording_id": rid, "subgroup": sg, "reason": "missing_edf"})
            continue

        sig_hash = _edf_signal_payload_hash(edf_p)
        if sig_hash in seen_payload_hashes:
            logger.info(
                "[%02d/%02d] Deduplicating %s (identical EDF waveform payload to %s, hash=%s)",
                idx, len(records_to_run), rid, seen_payload_hashes[sig_hash], sig_hash,
            )
            skipped.append(
                {
                    "recording_id": rid,
                    "subgroup": sg,
                    "reason": f"duplicate_waveform_payload_of_{seen_payload_hashes[sig_hash]}",
                }
            )
            continue
        seen_payload_hashes[sig_hash] = rid

        try:
            data_uv, edf_meta = load_and_preprocess_edf(str(edf_p), cfg=sig_cfg)
        except Exception as exc:
            logger.warning("[%02d/%02d] Failed to load %s (%s) — skipping", idx, len(records_to_run), rid, exc)
            skipped.append({"recording_id": rid, "subgroup": sg, "reason": str(exc)})
            continue

        emg_rms = edf_meta.get("emg_hf_rms_uv")
        if args.max_duration_sec > 0:
            max_samps = int(round(args.max_duration_sec * sig_cfg.fs))
            data_uv = data_uv[:, :max_samps]
            if emg_rms is not None:
                emg_rms = emg_rms[:max_samps]
        dur_s = float(data_uv.shape[1]) / float(sig_cfg.fs)
        if dur_s < float(sig_cfg.window_sec):
            logger.warning("[%02d/%02d] Too short (%.1fs) %s — skipping", idx, len(records_to_run), dur_s, rid)
            skipped.append({"recording_id": rid, "subgroup": sg, "reason": f"short_duration_{dur_s:.1f}s"})
            del data_uv
            continue

        if lbl_p.suffix.lower() == ".rec":
            ev_df = parse_tuev_rec_to_events_df(lbl_p, dur_s)
        else:
            ev_df = parse_tuh_csv_to_events_df(lbl_p, dur_s)

        res = _evaluate_non_sspe_recording(
            rec_id=rid,
            group_name=sg,
            expected_category="MIMIC",
            data_uv=data_uv,
            events_df=ev_df,
            sig_cfg=sig_cfg,
            engine=engine,
            threshold=threshold,
            amp_threshold_uv=amp_thr,
            tta=True,
            cond_dim=cond_dim,
            emg_hf_rms_uv=emg_rms,
        )
        res.pop("y_true", None)
        res.pop("win_probs", None)
        res["patient_id"] = rec["patient_id"]
        res["orig_sfreq"] = edf_meta.get("orig_sfreq")
        res["clinical_note"] = rec["clinical_note"]
        results.append(res)

        verdict = str(res.get("verdict", ""))
        rej = bool(res.get("non_sspe_rejected", False))
        logger.info(
            "  [%02d/%02d] %-26s | %-18s | dur=%5.0fs | WinSpec=%6.2f%% | FalseNMS=%3d (%6.1f/hr) | SSPE=%.3f | Mimic=%.3f | %s (%s)",
            idx, len(records_to_run), rid[:26], sg, dur_s,
            float(res.get("window_specificity", 0.0)) * 100.0,
            int(res.get("n_false_nms_events", 0)),
            float(res.get("fpr_per_hr", 0.0)),
            float(res.get("sspe_score", 0.0)),
            float(res.get("mimic_score", 0.0)),
            verdict,
            "PASS" if rej else "FP",
        )
        del data_uv
        gc.collect()

    n_tot = len(results)
    n_rej = sum(1 for r in results if bool(r.get("non_sspe_rejected", False)))
    n_confirmed_sspe = sum(1 for r in results if str(r.get("verdict")) == "CONFIRMED_SSPE")
    total_hours = sum(float(r.get("duration_sec", 0.0)) for r in results) / 3600.0
    win_specs = [float(r.get("window_specificity", 0.0)) for r in results]
    fpr_hrs = [float(r.get("fpr_per_hr", 0.0)) for r in results]
    sspe_scores = [float(r.get("sspe_score", 0.0)) for r in results]
    mimic_scores = [float(r.get("mimic_score", 0.0)) for r in results]

    subgroup_summary: dict[str, Any] = {}
    for sg in ("TUH_TUEV_GPED", "TUH_TUEV_PLED_SPSW", "TUH_TUSZ_Seizure", "TUH_TUSL_Slowing"):
        sub = [r for r in results if str(r["group"]) == sg]
        if not sub:
            continue
        subgroup_summary[sg] = {
            "n_recordings": len(sub),
            "total_hours": round(sum(float(r.get("duration_sec", 0.0)) for r in sub) / 3600.0, 2),
            "n_rejected": sum(1 for r in sub if bool(r.get("non_sspe_rejected", False))),
            "n_confirmed_sspe": sum(1 for r in sub if str(r.get("verdict")) == "CONFIRMED_SSPE"),
            "confirmed_sspe_specificity": round(
                (len(sub) - sum(1 for r in sub if str(r.get("verdict")) == "CONFIRMED_SSPE")) / len(sub), 4
            ),
            "recording_specificity": round(
                sum(1 for r in sub if bool(r.get("non_sspe_rejected", False))) / len(sub), 4
            ),
            "mean_window_specificity": round(float(np.mean([float(r["window_specificity"]) for r in sub])), 4),
            "median_fpr_per_hr": round(float(np.median([float(r.get("fpr_per_hr", 0.0)) for r in sub])), 2),
            "median_sspe_score": round(float(np.median([float(r["sspe_score"]) for r in sub])), 4),
            "median_mimic_score": round(float(np.median([float(r["mimic_score"]) for r in sub])), 4),
            "median_stereotypy_r": round(float(np.median([float(r.get("recording_stereotypy_r", 0.0)) for r in sub])), 4),
        }

    # Compute vs-HeldOut-SSPE ROC-AUC automatically if benchmark_neuro_report.json exists
    vs_sspe_roc: dict[str, Any] = {}
    bm_path = _REPO_ROOT / "eval_results" / "benchmark_neuro_report.json"
    if bm_path.exists() and results:
        bm = json.loads(bm_path.read_text(encoding="utf-8"))
        sspe_recs = bm.get("held_out_sspe", {}).get("recordings", [])
        if sspe_recs:
            y_bin = [1] * len(sspe_recs) + [0] * len(results)
            s_scores = [float(r["sspe_score"]) for r in sspe_recs] + [float(r["sspe_score"]) for r in results]
            m_scores = [float(r["sspe_score"]) - float(r["mimic_score"]) for r in sspe_recs] + [
                float(r["sspe_score"]) - float(r["mimic_score"]) for r in results
            ]
            st_scores = [float(r.get("recording_stereotypy_r", 0.0)) for r in sspe_recs] + [
                float(r.get("recording_stereotypy_r", 0.0)) for r in results
            ]
            vs_sspe_roc = {
                "n_heldout_sspe": len(sspe_recs),
                "n_tuh_non_sspe": len(results),
                "sspe_score_roc_auc": round(float(roc_auc_score(y_bin, s_scores)), 4),
                "differential_margin_roc_auc": round(float(roc_auc_score(y_bin, m_scores)), 4),
                "stereotypy_r_roc_auc": round(float(roc_auc_score(y_bin, st_scores)), 4),
            }

    report = {
        "weights": args.weights,
        "backend": engine.backend_name,
        "montage_mode": sig_cfg.montage_mode,
        "amp_threshold_uv": amp_thr,
        "threshold": threshold,
        "zero_shot_unseen": True,
        "selection_protocol": manifest.get("selection_protocol", ""),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_recordings": n_tot,
        "n_skipped": len(skipped),
        "total_hours": round(total_hours, 2),
        "n_rejected": n_rej,
        "n_confirmed_sspe": n_confirmed_sspe,
        "confirmed_sspe_specificity": round((n_tot - n_confirmed_sspe) / max(n_tot, 1), 4),
        "recording_specificity": round(n_rej / max(n_tot, 1), 4),
        "mean_window_specificity": round(float(np.mean(win_specs)) if win_specs else 0.0, 4),
        "min_window_specificity": round(float(np.min(win_specs)) if win_specs else 0.0, 4),
        "median_false_nms_per_hour": round(float(np.median(fpr_hrs)) if fpr_hrs else 0.0, 2),
        "mean_false_nms_per_hour": round(float(np.mean(fpr_hrs)) if fpr_hrs else 0.0, 2),
        "median_sspe_score": round(float(np.median(sspe_scores)) if sspe_scores else 0.0, 4),
        "median_mimic_score": round(float(np.median(mimic_scores)) if mimic_scores else 0.0, 4),
        "vs_heldout_sspe_roc": vs_sspe_roc,
        "subgroup_summary": subgroup_summary,
        "skipped": skipped,
        "recordings": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    logger.info(
        "DONE TUH Zero-Shot Benchmark: %d/%d (%.1f%%) rejected | CONFIRMED_SSPE FP=%d/%d | Mean WinSpec=%.2f%% | Margin AUC=%.4f | Saved -> %s",
        n_rej, n_tot, 100.0 * n_rej / max(n_tot, 1),
        n_confirmed_sspe, n_tot,
        100.0 * report["mean_window_specificity"],
        float(vs_sspe_roc.get("differential_margin_roc_auc", float("nan"))),
        out_p,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
