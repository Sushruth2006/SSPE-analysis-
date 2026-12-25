"""Zero-Shot Differential Benchmark on Real Hospital ICU Continuous EEGs (Helsinki NICU + Optional TUH/I-CARE).

Evaluates `sspe_transformer_v3.pth` (unified Common Average Reference, `montage_mode="average"`)
on 16 real hospital ICU 19-ch EEGs (`data/benchmarks/helsinki_icu/icu_manifest.json`) plus any
optional credentialed `.edf` files dropped into `data/benchmarks/icu_mimics/`.

Outputs:
- `eval_results/icu_mimics_report.json`
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmark_neuro import _evaluate_non_sspe_recording
from evalmetric import _build_signal_config_from_meta, _json_safe, _resolve_device_routing
from sspe_core.checkpoint import load_checkpoint
from sspe_core.config import InferenceConfig
from sspe_core.preprocessing import load_and_preprocess_edf, parse_bids_events
from sspe_core.runtime import InferenceEngine
from sspe_core.utils import configure_logging


def _empty_events_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["onset", "duration", "trial_type", "center", "end", "raw_trial_type", "label"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-shot benchmark on real hospital ICU EEGs.")
    parser.add_argument("--weights", type=str, default="sspe_transformer_v3.pth")
    parser.add_argument("--manifest", type=str, default="data/benchmarks/helsinki_icu/icu_manifest.json")
    parser.add_argument("--extra-edf-dir", type=str, default="data/benchmarks/icu_mimics")
    parser.add_argument("--out-json", type=str, default="eval_results/icu_mimics_report.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--amp-threshold-uv", type=float, default=120.0, help="Block-max sieve threshold (matches compneuro.py/benchmark_neuro.py 120 uV).")
    parser.add_argument("--max-duration-sec", type=float, default=0.0, help="0 = full recording")
    args = parser.parse_args()

    logger = configure_logging("INFO", name="icu_bench")
    t0 = time.time()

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

    records_to_run: list[dict[str, Any]] = []
    manifest_p = Path(args.manifest)
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        for r in man.get("records", []):
            records_to_run.append(dict(r))
    else:
        logger.warning("ICU manifest not found at %s", manifest_p)

    extra_dir = Path(args.extra_edf_dir)
    if extra_dir.exists():
        for edf_p in sorted(extra_dir.glob("*.edf")):
            tsv_p = edf_p.with_name(f"{edf_p.stem}_events.tsv")
            records_to_run.append(
                {
                    "edf_path": str(edf_p),
                    "tsv_path": str(tsv_p) if tsv_p.exists() else "",
                    "recording_id": f"extra_icu_{edf_p.stem}",
                    "subgroup": "Extra_Credentialed_ICU",
                    "clinical_note": "User-provided ICU EDF",
                }
            )

    if not records_to_run:
        logger.error("No ICU EDF recordings found to evaluate.")
        return 1

    logger.info(
        "Evaluating %d real hospital ICU EEGs zero-shot | weights=%s | thr=%.2f | montage=%s",
        len(records_to_run), args.weights, threshold, sig_cfg.montage_mode,
    )

    results: list[dict[str, Any]] = []
    for idx, rec in enumerate(records_to_run, 1):
        edf_path = rec["edf_path"]
        tsv_path = rec.get("tsv_path", "")
        rid = str(rec["recording_id"])
        sg = str(rec["subgroup"])
        if not os.path.exists(edf_path):
            logger.warning("[%d/%d] Missing %s — skipping", idx, len(records_to_run), edf_path)
            continue
        data_uv, edf_meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
        emg_rms = edf_meta.get("emg_hf_rms_uv")
        if args.max_duration_sec > 0:
            max_samps = int(round(args.max_duration_sec * sig_cfg.fs))
            data_uv = data_uv[:, :max_samps]
            if emg_rms is not None:
                emg_rms = emg_rms[:max_samps]
        dur_s = float(data_uv.shape[1]) / float(sig_cfg.fs)
        ev_df = parse_bids_events(tsv_path) if tsv_path and os.path.exists(tsv_path) else _empty_events_df()
        if not ev_df.empty and args.max_duration_sec > 0:
            ev_df = ev_df[ev_df["onset"] < dur_s].copy()
            ev_df["end"] = np.minimum(ev_df["end"], dur_s)
            ev_df["duration"] = np.maximum(ev_df["end"] - ev_df["onset"], 0.0)
            ev_df["center"] = ev_df["onset"] + 0.5 * ev_df["duration"]
        if ev_df.empty:
            ev_df = pd.DataFrame(
                [{"onset": 0.0, "duration": dur_s, "trial_type": "BACKGROUND", "center": dur_s / 2.0, "end": dur_s, "raw_trial_type": "BACKGROUND", "label": 2}]
            )

        has_seizures = bool(int(rec.get("n_seizure_intervals", 0)) > 0 or (ev_df["label"] == 3).any())
        expected_cat = "MIMIC" if has_seizures else "CONTROL"
        res = _evaluate_non_sspe_recording(
            rec_id=rid,
            group_name=sg,
            expected_category=expected_cat,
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
        # Strip raw per-window arrays before JSON persistence (prevents >1 MB bloat)
        res.pop("y_true", None)
        res.pop("win_probs", None)
        res["clinical_note"] = rec.get("clinical_note", "")
        results.append(res)
        verdict = str(res.get("verdict", ""))
        rej = bool(res.get("non_sspe_rejected", False))
        logger.info(
            "  [%02d/%02d] %-12s | %-28s | WinSpec=%6.2f%% | FalseNMS=%2d (%.2f/hr) | SSPE_Score=%.3f | Mimic=%.3f | %s (%s)",
            idx, len(records_to_run), rid, sg,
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
    win_specs = [float(r.get("window_specificity", 0.0)) for r in results]
    fpr_hrs = [float(r.get("fpr_per_hr", 0.0)) for r in results]
    sspe_scores = [float(r.get("sspe_score", 0.0)) for r in results]
    mimic_scores = [float(r.get("mimic_score", 0.0)) for r in results]

    subgroup_summary: dict[str, Any] = {}
    for sg in sorted({str(r["group"]) for r in results}):
        sub = [r for r in results if str(r["group"]) == sg]
        subgroup_summary[sg] = {
            "n_recordings": len(sub),
            "n_rejected": sum(1 for r in sub if bool(r.get("non_sspe_rejected", False))),
            "n_confirmed_sspe": sum(1 for r in sub if str(r.get("verdict")) == "CONFIRMED_SSPE"),
            "recording_specificity": round(
                sum(1 for r in sub if bool(r.get("non_sspe_rejected", False))) / max(len(sub), 1), 4
            ),
            "mean_window_specificity": round(float(np.mean([float(r["window_specificity"]) for r in sub])), 4),
            "median_fpr_per_hr": round(float(np.median([float(r.get("fpr_per_hr", 0.0)) for r in sub])), 2),
            "median_sspe_score": round(float(np.median([float(r["sspe_score"]) for r in sub])), 4),
            "median_mimic_score": round(float(np.median([float(r["mimic_score"]) for r in sub])), 4),
        }

    report = {
        "weights": args.weights,
        "montage_mode": sig_cfg.montage_mode,
        "amp_threshold_uv": amp_thr,
        "threshold": threshold,
        "zero_shot_unseen": True,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_recordings": n_tot,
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
        "subgroup_summary": subgroup_summary,
        "recordings": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    logger.info(
        "DONE ICU Zero-Shot Benchmark: %d/%d (%.1f%%) rejected | Mean WinSpec=%.2f%% | Saved -> %s",
        n_rej, n_tot, 100.0 * n_rej / max(n_tot, 1),
        100.0 * report["mean_window_specificity"], out_p,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
