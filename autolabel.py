"""CLI for the 4-stage neurophysiology-first SSPE Auto-Labeller."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from sspe_core.autolabel import (
    AutoLabelConfig,
    autolabel_array,
    autolabel_recording,
    evaluate_detection_against_human,
    resolve_autolabel_torch_device,
)
from sspe_core.checkpoint import build_signal_config_from_meta, load_checkpoint
from sspe_core.config import InferenceConfig, SignalConfig
from sspe_core.mimic_benchmarks import build_mimic_suite
from sspe_core.preprocessing import preprocess_mimic_array
from sspe_core.runtime import InferenceEngine
from sspe_core.utils import (
    configure_logging,
    deduplicate_edf_paths,
    extract_visit_metadata,
    set_seed,
)


def _build_optional_inference_engine(
    ai_verify: bool,
    weights: str | None,
    device: str,
    logger: Any = None,
) -> InferenceEngine | None:
    """Build OpenVINO GPU/NPU/CPU or PyTorch GPU InferenceEngine when `--ai-verify` is enabled."""
    if not ai_verify:
        return None
    w_path = weights
    if not w_path:
        for cand in ("sspe_transformer_v3.pth", "sspe_transformer_v2.pth", "sspe_transformer_weights.pth"):
            if os.path.exists(cand):
                w_path = cand
                break
    if not w_path or not os.path.exists(w_path):
        if logger:
            logger.warning("--ai-verify requested but no checkpoint found; running pure DSP auto-labelling.")
        return None

    sig_cfg = SignalConfig()
    req = (device or "auto").strip().lower()
    use_ov = req in ("auto", "gpu", "npu")
    if req == "gpu":
        dev_order = ("GPU", "NPU", "CPU")
    elif req == "npu":
        dev_order = ("NPU", "GPU", "CPU")
    elif req == "cpu":
        dev_order = ("CPU",)
    else:
        dev_order = InferenceConfig().device_order
    inf_cfg = InferenceConfig(device_order=dev_order)

    pt_dev = resolve_autolabel_torch_device(device)
    model, ckpt = load_checkpoint(w_path, device=str(pt_dev), for_inference=True)
    temp = float(ckpt.get("calibration", {}).get("temperature", 1.0))
    bias = ckpt.get("calibration", {}).get("class_bias")
    engine = InferenceEngine(
        model=model,
        inference_cfg=inf_cfg,
        signal_cfg=sig_cfg,
        temperature=temp,
        class_bias=bias,
        enable_openvino=use_ov,
        pytorch_device=pt_dev,
    )
    if logger:
        logger.info("AI-verify InferenceEngine initialized on backend: %s", engine.backend_name)
    return engine


def _worker_validate_human(task: tuple[str, str, float, str]) -> dict[str, Any]:
    """Multiprocessing worker for validating one human-labeled EDF."""
    edf_path, tsv_path, tol_sec, device = task
    sig_cfg = SignalConfig()
    cfg = AutoLabelConfig()
    pred_df, summary = autolabel_recording(
        edf_path=edf_path,
        sig_cfg=sig_cfg,
        cfg=cfg,
        prefer_human=False,
        device=device,
    )
    res_active = evaluate_detection_against_human(
        pred_df, tsv_path, tol_sec=tol_sec, span_mode="active"
    )
    res_rev = evaluate_detection_against_human(
        pred_df, tsv_path, tol_sec=tol_sec, span_mode="reviewed"
    )
    res_full = evaluate_detection_against_human(
        pred_df, tsv_path, tol_sec=tol_sec, span_mode="full_tsv"
    )
    return {
        "file": os.path.basename(edf_path),
        "patient_id": summary.get("patient_id", ""),
        "active": res_active,
        "reviewed": res_rev,
        "full_tsv": res_full,
        "summary": summary,
    }


def _worker_generate_tsv(
    task: tuple[str, str, bool, str | None, str],
    inference_engine: InferenceEngine | None = None,
) -> dict[str, Any]:
    """Generate one BIDS TSV in `auto_labels/`."""
    edf_path, out_tsv, prefer_human, human_tsv, device = task
    sig_cfg = SignalConfig()
    cfg = AutoLabelConfig()
    pred_df, summary = autolabel_recording(
        edf_path=edf_path,
        sig_cfg=sig_cfg,
        cfg=cfg,
        prefer_human=prefer_human,
        human_tsv_path=human_tsv,
        device=device,
        inference_engine=inference_engine,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_tsv)), exist_ok=True)
    pred_df.to_csv(out_tsv, sep="\t", index=False)
    counts = pred_df["trial_type"].astype(str).value_counts().to_dict() if len(pred_df) else {}
    return {
        "file": os.path.basename(edf_path),
        "out_tsv": out_tsv,
        "patient_id": summary.get("patient_id", ""),
        "prefer_human_used": bool(prefer_human and human_tsv and os.path.exists(human_tsv)),
        "n_rows": int(len(pred_df)),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "summary": summary,
    }


def run_validate_against_human(
    data_dir: str,
    tol_sec: float = 2.0,
    workers: int = 1,
    device: str = "auto",
    logger: Any = None,
) -> dict[str, Any]:
    """Validate auto-labeller (hiding TSVs) across all human-labeled EDFs in `data_dir`."""
    all_edfs = deduplicate_edf_paths(data_dir)
    tasks: list[tuple[str, str, float, str]] = []
    for edf_path in all_edfs:
        stem = os.path.splitext(edf_path)[0]
        tsv_path = f"{stem}_events.tsv"
        if os.path.exists(tsv_path):
            tasks.append((edf_path, tsv_path, tol_sec, device))

    if not tasks:
        raise FileNotFoundError(f"No paired EDF + *_events.tsv files found in '{data_dir}'.")

    pt_dev = resolve_autolabel_torch_device(device)
    eff_workers = 1 if pt_dev.type != "cpu" else int(max(1, workers))
    results: list[dict[str, Any]] = []
    if eff_workers > 1:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            futs = [ex.submit(_worker_validate_human, t) for t in tasks]
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda r: r["file"].lower())
    else:
        for t in tasks:
            results.append(_worker_validate_human(t))

    print("\n=== Human Gold-Standard Validation (TSVs hidden during detection) ===")
    print(
        f"{'File':20s} | {'GT':>4s} | {'Pred':>4s} | {'TP':>4s} | {'FP':>4s} | {'FN':>4s} | "
        f"{'Sens':>6s} | {'Prec':>6s} | {'F1':>6s} | {'Span':>7s} | {'StereoR':>7s}"
    )
    print("-" * 102)

    tot_act_tp, tot_act_fp, tot_act_fn = 0, 0, 0
    tot_tp, tot_fp, tot_fn = 0, 0, 0
    tot_full_tp, tot_full_fp, tot_full_fn = 0, 0, 0

    for r in results:
        act = r["active"]
        rev = r["reviewed"]
        full = r["full_tsv"]
        tot_act_tp += act["tp"]
        tot_act_fp += act["fp"]
        tot_act_fn += act["fn"]
        tot_tp += rev["tp"]
        tot_fp += rev["fp"]
        tot_fn += rev["fn"]
        tot_full_tp += full["tp"]
        tot_full_fp += full["fp"]
        tot_full_fn += full["fn"]
        st_r = r["summary"].get("recording_stereotypy_r", 0.0)
        print(
            f"{r['file']:20s} | {act['n_gt_sspe']:4d} | {act['n_pred_sspe']:4d} | "
            f"{act['tp']:4d} | {act['fp']:4d} | {act['fn']:4d} | "
            f"{act['sensitivity']*100:5.1f}% | {act['precision']*100:5.1f}% | {act['f1']*100:5.1f}% | "
            f"{act['t_max_eval_sec']:6.1f}s | {st_r:7.3f}"
        )

    act_sens = tot_act_tp / (tot_act_tp + tot_act_fn) if (tot_act_tp + tot_act_fn) > 0 else 0.0
    act_prec = tot_act_tp / (tot_act_tp + tot_act_fp) if (tot_act_tp + tot_act_fp) > 0 else 0.0
    act_f1 = (2 * tot_act_tp / (2 * tot_act_tp + tot_act_fp + tot_act_fn)) if (2 * tot_act_tp + tot_act_fp + tot_act_fn) > 0 else 0.0

    sens = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    f1 = (2 * tot_tp / (2 * tot_tp + tot_fp + tot_fn)) if (2 * tot_tp + tot_fp + tot_fn) > 0 else 0.0

    full_sens = tot_full_tp / (tot_full_tp + tot_full_fn) if (tot_full_tp + tot_full_fn) > 0 else 0.0
    full_prec = tot_full_tp / (tot_full_tp + tot_full_fp) if (tot_full_tp + tot_full_fp) > 0 else 0.0
    full_f1 = (
        2 * tot_full_tp / (2 * tot_full_tp + tot_full_fp + tot_full_fn)
        if (2 * tot_full_tp + tot_full_fp + tot_full_fn) > 0
        else 0.0
    )

    print("-" * 102)
    print(
        f"ACTIVE ANNOTATED SPAN ({len(results)} files): TP={tot_act_tp} FP={tot_act_fp} FN={tot_act_fn} | "
        f"Sensitivity={act_sens*100:.2f}% | Precision={act_prec*100:.2f}% | F1={act_f1*100:.2f}%"
    )
    print(
        f"REVIEWED SPAN TOTAL ({len(results)} files): TP={tot_tp} FP={tot_fp} FN={tot_fn} | "
        f"Sensitivity={sens*100:.2f}% | Precision={prec*100:.2f}% | F1={f1*100:.2f}%"
    )
    print(
        f"FULL TSV SPAN TOTAL ({len(results)} files): TP={tot_full_tp} FP={tot_full_fp} FN={tot_full_fn} | "
        f"Sensitivity={full_sens*100:.2f}% | Precision={full_prec*100:.2f}% | F1={full_f1*100:.2f}%"
    )

    return {
        "n_files": len(results),
        "active": {"tp": tot_act_tp, "fp": tot_act_fp, "fn": tot_act_fn, "sensitivity": act_sens, "precision": act_prec, "f1": act_f1},
        "reviewed": {"tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "sensitivity": sens, "precision": prec, "f1": f1},
        "full_tsv": {"tp": tot_full_tp, "fp": tot_full_fp, "fn": tot_full_fn, "sensitivity": full_sens, "precision": full_prec, "f1": full_f1},
        "per_file": results,
    }


def run_validate_benchmarks(
    manifest_path: str = "data/benchmarks/benchmark_manifest.json",
    device: str = "auto",
    inference_engine: InferenceEngine | None = None,
    logger: Any = None,
) -> dict[str, Any]:
    """Validate specificity (>= 95% clean / near-zero false SSPE) on non-SSPE benchmarks."""
    sig_cfg = SignalConfig()
    cfg = AutoLabelConfig()

    print("\n=== Non-SSPE Specificity Audit (test_epilepsy + test_control + test mimic suite) ===")
    report: dict[str, Any] = {"real_benchmarks": [], "synthetic_mimics": []}

    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            bm = json.load(f)
        splits = bm.get("splits", {})
        eval_paths = [
            ("test_epilepsy", p) for p in splits.get("test_epilepsy", [])
        ] + [
            ("test_control", p) for p in splits.get("test_control", [])
        ]
        for split_name, edf_path in eval_paths:
            if not os.path.exists(edf_path):
                continue
            df, summary = autolabel_recording(
                edf_path,
                sig_cfg=sig_cfg,
                cfg=cfg,
                prefer_human=False,
                device=device,
                inference_engine=inference_engine,
            )
            n_sspe = int((df["trial_type"].astype(str) == "SSPE").sum()) if len(df) else 0
            n_amb = int((df["trial_type"].astype(str) == "AMBIGUOUS_SKIP").sum()) if len(df) else 0
            dur_hr = max(float(summary.get("duration_sec", 0.0)) / 3600.0, 1e-6)
            # Window-level specificity proxy: 8s windows without false SSPE / total 8s windows
            n_wins = max(1, int(float(summary.get("duration_sec", 60.0)) // 8.0))
            spec = max(0.0, 1.0 - (float(n_sspe) / float(n_wins)))
            print(
                f"  [{split_name:14s}] {os.path.basename(edf_path):16s} | dur={summary['duration_sec']:6.1f}s | "
                f"false_SSPE={n_sspe:3d} ({n_sspe/dur_hr:5.2f}/hr) | AMBIG={n_amb:3d} | spec={spec*100:6.2f}%"
            )
            report["real_benchmarks"].append(
                {
                    "split": split_name,
                    "file": os.path.basename(edf_path),
                    "duration_sec": summary["duration_sec"],
                    "false_sspe": n_sspe,
                    "ambiguous": n_amb,
                    "fpr_per_hr": n_sspe / dur_hr,
                    "specificity": spec,
                }
            )

    # Synthetic mimic suite (strictly split="test") conditioned with identical EDF filter/notch/montage
    suite = build_mimic_suite(split="test", fs=sig_cfg.fs, seed_offset=1000)
    for name, (raw_mimic_uv, _events_df) in suite.items():
        data_uv, emg_rms = preprocess_mimic_array(raw_mimic_uv, cfg=sig_cfg)
        df, summary = autolabel_array(
            data_uv=data_uv,
            meta={"patient_id": name, "duration_sec": data_uv.shape[1] / float(sig_cfg.fs), "emg_hf_rms_uv": emg_rms},
            sig_cfg=sig_cfg,
            cfg=cfg,
            prefer_human=False,
            device=device,
            inference_engine=inference_engine,
        )
        n_sspe = int((df["trial_type"].astype(str) == "SSPE").sum()) if len(df) else 0
        n_amb = int((df["trial_type"].astype(str) == "AMBIGUOUS_SKIP").sum()) if len(df) else 0
        n_veto = int((df["trial_type"].astype(str) == "NON_SSPE_NEURO").sum()) if len(df) else 0
        n_wins = max(1, int(float(summary.get("duration_sec", 120.0)) // 8.0))
        spec = max(0.0, 1.0 - (float(n_sspe) / float(n_wins)))
        print(
            f"  [mimic_test    ] {name:24s} | dur={summary['duration_sec']:6.1f}s | "
            f"false_SSPE={n_sspe:3d} | vetoed={n_veto:3d} | AMBIG={n_amb:3d} | spec={spec*100:6.2f}%"
        )
        report["synthetic_mimics"].append(
            {
                "name": name,
                "duration_sec": summary["duration_sec"],
                "false_sspe": n_sspe,
                "vetoed_non_sspe": n_veto,
                "ambiguous": n_amb,
                "specificity": spec,
            }
        )

    all_specs = [r["specificity"] for r in report["real_benchmarks"]] + [
        r["specificity"] for r in report["synthetic_mimics"]
    ]
    total_false = sum(r["false_sspe"] for r in report["real_benchmarks"]) + sum(
        r["false_sspe"] for r in report["synthetic_mimics"]
    )
    mean_spec = float(np.mean(all_specs)) if all_specs else 1.0
    print(f"BENCHMARK SPECIFICITY SUMMARY: total_false_SSPE={total_false} | mean_specificity={mean_spec*100:.2f}%")
    report["total_false_sspe"] = int(total_false)
    report["mean_specificity"] = mean_spec
    return report


def _read_existing_tsv_record(edf_path: str, out_tsv: str, pat_id: str, prefer_human_used: bool) -> dict[str, Any]:
    """Load summary metadata from an already-generated TSV when `--resume` skips reprocessing."""
    existing_df = pd.read_csv(out_tsv, sep="\t")
    counts = existing_df["trial_type"].astype(str).value_counts().to_dict() if len(existing_df) else {}
    return {
        "file": os.path.basename(edf_path),
        "out_tsv": out_tsv,
        "patient_id": pat_id,
        "prefer_human_used": prefer_human_used,
        "n_rows": int(len(existing_df)),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "summary": {"patient_id": pat_id, "resumed": True},
    }


def run_generate_corpus(
    data_dir: str = "data/train",
    out_dir: str = "auto_labels",
    split_manifest_path: str = "splits/patient_split_manifest_v4.json",
    autolabel_manifest_path: str = "splits/autolabel_manifest_v4.json",
    n_unlabeled: int = 80,
    n_extra_test_unlabeled: int = 10,
    label_all: bool = False,
    include_test: bool = False,
    resume: bool = False,
    prefer_human: bool = True,
    workers: int = 1,
    device: str = "auto",
    inference_engine: InferenceEngine | None = None,
    seed: int = 42,
    logger: Any = None,
) -> dict[str, Any]:
    """
    Generate `auto_labels_v4/` BIDS TSVs across EDF recordings while strictly keeping held-out
    test patients (and any `excluded_header_siblings`) out of `autolabel_train_patients`.
    """
    if not os.path.exists(split_manifest_path):
        raise FileNotFoundError(f"Missing split manifest '{split_manifest_path}'.")
    with open(split_manifest_path, "r", encoding="utf-8") as f:
        split_manifest = json.load(f)

    human_train_patients = set(split_manifest.get("train_patients", []))
    human_test_patients = set(split_manifest.get("test_patients", []))
    excluded_siblings = set(split_manifest.get("excluded_header_siblings", []))

    all_edfs = deduplicate_edf_paths(data_dir)
    human_train_tasks: list[tuple[str, str, bool, str | None, str]] = []
    heldout_test_tasks: list[tuple[str, str, bool, str | None, str]] = []
    unlabeled_pool: list[tuple[str, str, int]] = []

    import mne
    mne.set_log_level("ERROR")

    for edf_path in all_edfs:
        pat_id = extract_visit_metadata(edf_path)["patient_id"]
        stem = os.path.splitext(edf_path)[0]
        human_tsv = f"{stem}_events.tsv"
        out_tsv = os.path.join(out_dir, f"{os.path.basename(stem)}_events.tsv")
        if pat_id in excluded_siblings:
            continue
        if pat_id in human_test_patients:
            if include_test:
                heldout_test_tasks.append((edf_path, out_tsv, False, None, device))
            continue
        if os.path.exists(human_tsv):
            if pat_id in human_train_patients:
                human_train_tasks.append((edf_path, out_tsv, prefer_human, human_tsv, device))
        else:
            try:
                raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
                try:
                    n_ann = len(raw.annotations)
                finally:
                    raw.close()
            except Exception:
                n_ann = 0
            unlabeled_pool.append((edf_path, pat_id, n_ann))

    rng = np.random.default_rng(seed)
    unlabeled_pool.sort(key=lambda x: (-x[2], x[1]))

    eff_extra_test = 0 if label_all else int(max(0, n_extra_test_unlabeled))
    unique_unl_pats = sorted({p for _, p, _ in unlabeled_pool})
    rng.shuffle(unique_unl_pats)
    extra_test_pats = sorted(unique_unl_pats[:eff_extra_test])
    extra_test_set = set(extra_test_pats)

    remaining_pool = [item for item in unlabeled_pool if item[1] not in extra_test_set]
    if label_all or n_unlabeled >= len(remaining_pool):
        selected_unlabeled = list(remaining_pool)
    else:
        sub_c_s = [item for item in remaining_pool if "sub_c_s" in os.path.basename(item[0]).lower()]
        rich_ann = [item for item in remaining_pool if item[2] >= 3 and item not in sub_c_s]
        other_unl = [item for item in remaining_pool if item not in sub_c_s and item not in rich_ann]
        rng.shuffle(other_unl)

        selected_unlabeled = []
        sub_lim = None if n_unlabeled > 70 else 20
        rich_lim = None if n_unlabeled > 70 else 50
        for bucket in (sub_c_s[:sub_lim], rich_ann[:rich_lim], other_unl):
            for item in bucket:
                if len(selected_unlabeled) >= n_unlabeled:
                    break
                if item not in selected_unlabeled:
                    selected_unlabeled.append(item)

    unlabeled_tasks = [
        (edf_path, os.path.join(out_dir, f"{os.path.splitext(os.path.basename(edf_path))[0]}_events.tsv"), False, None, device)
        for edf_path, _, _ in selected_unlabeled
    ]

    train_tasks = human_train_tasks + unlabeled_tasks
    all_tasks = train_tasks + heldout_test_tasks
    os.makedirs(out_dir, exist_ok=True)

    pending_tasks: list[tuple[str, str, bool, str | None, str]] = []
    resumed_records: dict[str, dict[str, Any]] = {}
    for t in all_tasks:
        edf_path, out_tsv, pref_h, h_tsv, _ = t
        if resume and os.path.exists(out_tsv):
            pid = extract_visit_metadata(edf_path)["patient_id"]
            resumed_records[os.path.basename(edf_path)] = _read_existing_tsv_record(
                edf_path, out_tsv, pid, bool(pref_h and h_tsv and os.path.exists(h_tsv))
            )
        else:
            pending_tasks.append(t)

    pt_dev = resolve_autolabel_torch_device(device)
    use_gpu_single = (inference_engine is not None) or (pt_dev.type != "cpu")
    eff_workers = 1 if use_gpu_single else int(max(1, workers))

    if logger:
        logger.info(
            "Auto-labelling %d pending / %d total recordings (resumed=%d, workers=%d, torch=%s, ai_backend=%s; %d human test isolated).",
            len(pending_tasks),
            len(all_tasks),
            len(resumed_records),
            eff_workers,
            pt_dev,
            inference_engine.backend_name if inference_engine is not None else "disabled",
            len(human_test_patients),
        )

    generated: list[dict[str, Any]] = list(resumed_records.values())
    skipped_files: list[dict[str, str]] = []
    if pending_tasks:
        if eff_workers > 1:
            with ProcessPoolExecutor(max_workers=eff_workers) as ex:
                fut_to_task = {ex.submit(_worker_generate_tsv, t): t for t in pending_tasks}
                for fut in as_completed(fut_to_task):
                    t = fut_to_task[fut]
                    try:
                        generated.append(fut.result())
                    except Exception as exc:
                        fname = os.path.basename(t[0])
                        if logger:
                            logger.warning("Skipping %s: %s", fname, exc)
                        skipped_files.append({"file": fname, "reason": str(exc)})
        else:
            for t in pending_tasks:
                try:
                    generated.append(_worker_generate_tsv(t, inference_engine=inference_engine))
                except Exception as exc:
                    fname = os.path.basename(t[0])
                    if logger:
                        logger.warning("Skipping %s: %s", fname, exc)
                    skipped_files.append({"file": fname, "reason": str(exc)})
    generated.sort(key=lambda r: r["file"].lower())
    skipped_files.sort(key=lambda r: r["file"].lower())

    heldout_test_files = {os.path.basename(t[0]) for t in heldout_test_tasks}
    train_records = [g for g in generated if g["file"] not in heldout_test_files]
    autolabel_train_patients = sorted({g["patient_id"] for g in train_records})
    manifest = {
        "schema_version": "1.0",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": int(seed),
        "base_split_manifest": os.path.abspath(split_manifest_path),
        "auto_labels_dir": os.path.abspath(out_dir),
        "human_train_patients": sorted(human_train_patients),
        "autolabel_train_patients": autolabel_train_patients,
        "test_patients_human": sorted(human_test_patients),
        "excluded_header_siblings": sorted(excluded_siblings),
        "test_patients_unlabeled_extra": extra_test_pats,
        "test_patients_all": sorted(human_test_patients | excluded_siblings | extra_test_set),
        "n_generated_tsvs": len(generated),
        "n_train_tsvs": len(train_records),
        "n_skipped_files": len(skipped_files),
        "skipped_files": skipped_files,
        "class_totals": {},
        "recordings": train_records,
    }
    class_totals: dict[str, int] = {}
    for g in train_records:
        for k, v in g["counts"].items():
            class_totals[k] = class_totals.get(k, 0) + int(v)
    manifest["class_totals"] = class_totals

    os.makedirs(os.path.dirname(os.path.abspath(autolabel_manifest_path)), exist_ok=True)
    with open(autolabel_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nGenerated/verified {len(generated)} BIDS TSVs in '{out_dir}/' ({len(train_records)} train, {len(generated) - len(train_records)} held-out).")
    print(f"Saved isolated split manifest to '{autolabel_manifest_path}'.")
    print("Train label totals:", class_totals)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Neurophysiology-first 4-stage SSPE Auto-Labeller CLI (GPU/OpenVINO accelerated)."
    )
    parser.add_argument("--data-dir", type=str, default="data/train")
    parser.add_argument("--out-dir", type=str, default="auto_labels_v4")
    parser.add_argument("--manifest", type=str, default="splits/patient_split_manifest_v4.json")
    parser.add_argument("--autolabel-manifest", type=str, default="splits/autolabel_manifest_v4.json")
    parser.add_argument("--benchmark-manifest", type=str, default="data/benchmarks/benchmark_manifest.json")
    parser.add_argument("--validate-against-human", action="store_true")
    parser.add_argument("--validate-benchmarks", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--all", action="store_true", dest="label_all", help="Label ALL available EDFs (ignores --n-unlabeled cap and sets --n-extra-test 0).")
    parser.add_argument("--include-test", action="store_true", help="Also write TSVs for held-out test EDFs into --out-dir without adding them to train manifest.")
    parser.add_argument("--resume", action="store_true", help="Skip EDFs whose output *_events.tsv already exists in --out-dir.")
    parser.add_argument("--edf", type=str, default=None, help="Single EDF path to auto-label.")
    parser.add_argument("--out-tsv", type=str, default=None, help="Output TSV for --edf.")
    parser.add_argument("--prefer-human", action="store_true", default=True)
    parser.add_argument("--no-prefer-human", action="store_false", dest="prefer_human")
    parser.add_argument("--n-unlabeled", type=int, default=80)
    parser.add_argument("--n-extra-test", type=int, default=10)
    parser.add_argument("--tol-sec", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "gpu", "npu", "cpu", "cuda", "xpu"], help="Compute device ('auto' uses CUDA/XPU for batched DSP and OpenVINO GPU for --ai-verify).")
    parser.add_argument("--ai-verify", action="store_true", help="Run OpenVINO GPU / PyTorch GPU Transformer adjudication on candidate bursts.")
    parser.add_argument("--weights", type=str, default=None, help="Optional checkpoint path for --ai-verify (defaults to sspe_transformer_v3.pth).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    set_seed(args.seed)
    logger = configure_logging(level=args.log_level, name="autolabel")

    if not (args.validate_against_human or args.validate_benchmarks or args.generate or args.edf):
        parser.print_help()
        return 0

    pt_dev = resolve_autolabel_torch_device(args.device)
    engine = _build_optional_inference_engine(
        ai_verify=args.ai_verify,
        weights=args.weights,
        device=args.device,
        logger=logger,
    )
    logger.info(
        "AutoLabeller compute backend | PyTorch DSP: %s | AI Verify: %s",
        pt_dev,
        engine.backend_name if engine is not None else "disabled",
    )

    if args.edf:
        stem = os.path.splitext(args.edf)[0]
        human_tsv = f"{stem}_events.tsv"
        out_tsv = args.out_tsv or os.path.join(args.out_dir, f"{os.path.basename(stem)}_events.tsv")
        df, summary = autolabel_recording(
            args.edf,
            prefer_human=args.prefer_human,
            human_tsv_path=human_tsv if os.path.exists(human_tsv) else None,
            device=args.device,
            inference_engine=engine,
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_tsv)), exist_ok=True)
        df.to_csv(out_tsv, sep="\t", index=False)
        print(f"Wrote {len(df)} events to {out_tsv} | summary={summary}")

    if args.validate_against_human:
        run_validate_against_human(
            data_dir=args.data_dir,
            tol_sec=args.tol_sec,
            workers=args.workers,
            device=args.device,
            logger=logger,
        )

    if args.validate_benchmarks:
        run_validate_benchmarks(
            manifest_path=args.benchmark_manifest,
            device=args.device,
            inference_engine=engine,
            logger=logger,
        )

    if args.generate:
        run_generate_corpus(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            split_manifest_path=args.manifest,
            autolabel_manifest_path=args.autolabel_manifest,
            n_unlabeled=args.n_unlabeled,
            n_extra_test_unlabeled=args.n_extra_test,
            label_all=args.label_all,
            include_test=args.include_test,
            resume=args.resume,
            prefer_human=args.prefer_human,
            workers=args.workers,
            device=args.device,
            inference_engine=engine,
            seed=args.seed,
            logger=logger,
        )

    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
