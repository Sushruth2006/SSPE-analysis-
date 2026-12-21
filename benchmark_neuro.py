"""Differential Diagnosis Benchmark Suite for SSPE vs. Epilepsy, Controls & Neurological Mimics."""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
import os
import time
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from evalmetric import (
    _build_signal_config_from_meta,
    _compute_patient_metrics,
    _evaluate_recording_windows,
    _json_safe,
    _resolve_device_routing,
    compute_calibration_and_paz,
)
from sspe_core.biophysics import (
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.checkpoint import load_checkpoint
from sspe_core.config import InferenceConfig, SignalConfig
from sspe_core.mimic_benchmarks import build_mimic_suite
from sspe_core.preprocessing import (
    _classify_trial_type,
    fast_block_max_sieve,
    load_and_preprocess_edf,
    parse_bids_events,
)
from sspe_core.runtime import InferenceEngine
from sspe_core.staging import (
    deduplicate_and_compute_ibi,
    verify_recording_sspe_differential,
)
from sspe_core.utils import (
    configure_logging,
    deduplicate_edf_paths,
    extract_visit_metadata,
    set_seed,
)


def _preprocess_mimic_array(
    data_uv: np.ndarray,
    cfg: SignalConfig,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Match `load_and_preprocess_edf` pre-LPF 30-70 Hz EMG + 0.5-30 Hz bandpass on mimic arrays."""
    fs = float(cfg.fs)
    nyquist = fs / 2.0
    clean = np.nan_to_num(data_uv.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)

    emg_hf_rms_uv: np.ndarray | None = None
    hf_hi = min(70.0, nyquist - 2.0)
    if fs >= 130.0 and hf_hi > 32.0 and clean.shape[1] > 32:
        sos_hf = butter(4, [30.0 / nyquist, hf_hi / nyquist], btype="band", output="sos")
        hf_sq = np.square(sosfiltfilt(sos_hf, clean, axis=1))
        med_sq = np.median(hf_sq, axis=0)
        win_rms = max(1, int(round(0.25 * fs)))
        smooth_sq = uniform_filter1d(med_sq, size=win_rms, mode="nearest")
        emg_hf_rms_uv = np.sqrt(np.maximum(smooth_sq, 0.0)).astype(np.float32)

    h_freq = min(cfg.h_freq_hz, nyquist - 0.5) if nyquist > cfg.l_freq_hz + 1.0 else None
    filtered = mne.filter.filter_data(
        clean,
        sfreq=fs,
        l_freq=cfg.l_freq_hz,
        h_freq=h_freq,
        n_jobs=1,
        verbose="ERROR",
    )
    return filtered, emg_hf_rms_uv


def _sample_labeled_window_starts(
    events_df: pd.DataFrame,
    n_samples: int,
    cfg: SignalConfig,
    slide_sec: float = 2.0,
    max_bg_windows: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build window starts, ground-truth labels, and binary `is_ictal_or_mimic` flags across
    explicit BIDS intervals for non-SSPE benchmark specificity evaluation.
    """
    fs = int(cfg.fs)
    win_len = int(cfg.window_samples)
    if n_samples < win_len:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)

    starts: list[int] = []
    labels: list[int] = []
    is_active_mimic: list[bool] = []
    seen_starts: set[int] = set()

    # Prioritize active mimic/seizure/artifact intervals first, then background
    for _, row in events_df[events_df["label"].isin([1, 3])].iterrows():
        lbl = int(row["label"])
        onset_s = float(row["onset"])
        dur_s = max(float(row["duration"]), 0.0)
        end_s = onset_s + dur_s
        step_samps = max(1, int(round(slide_sec * fs)))
        if dur_s > 3.0 and dur_s >= cfg.window_sec:
            s0 = max(0, min(int(round(onset_s * fs)), n_samples - win_len))
            s1 = max(s0, min(n_samples - win_len, int(round(end_s * fs)) - win_len))
            cand_list = list(range(s0, s1 + 1, step_samps))
        elif dur_s > 3.0:
            c = max(0, min(int(round((float(row["center"]) - 0.5 * cfg.window_sec) * fs)), n_samples - win_len))
            cand_list = [c]
            for delta in (-step_samps, step_samps):
                cand = max(0, min(c + delta, n_samples - win_len))
                if cand not in cand_list:
                    cand_list.append(cand)
        else:
            c = int(round((float(row["center"]) - 0.5 * cfg.window_sec) * fs))
            cand_list = [max(0, min(c, n_samples - win_len))]

        for s in cand_list:
            if s not in seen_starts:
                seen_starts.add(s)
                starts.append(s)
                labels.append(lbl)
                is_active_mimic.append(lbl == 3)

    bg_rows = events_df[events_df["label"] == 2]
    bg_starts: list[int] = []
    for _, row in bg_rows.iterrows():
        onset_s = float(row["onset"])
        dur_s = max(float(row["duration"]), 0.0)
        if dur_s < cfg.window_sec:
            c = int(round((float(row["center"]) - 0.5 * cfg.window_sec) * fs))
            bg_starts.append(max(0, min(c, n_samples - win_len)))
        else:
            s0 = max(0, int(round(onset_s * fs)))
            s1 = min(n_samples - win_len, int(round((onset_s + dur_s) * fs)) - win_len)
            bg_starts.extend(range(s0, max(s0 + 1, s1 + 1), win_len))

    bg_uniq = [s for s in sorted(set(bg_starts)) if s not in seen_starts]
    if len(bg_uniq) > max_bg_windows:
        idx_pick = np.linspace(0, len(bg_uniq) - 1, max_bg_windows, dtype=int)
        bg_uniq = [bg_uniq[i] for i in idx_pick]
    for s in bg_uniq:
        seen_starts.add(s)
        starts.append(s)
        labels.append(2)
        is_active_mimic.append(False)

    if not starts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    return (
        np.asarray(starts, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(is_active_mimic, dtype=bool),
    )


def _run_recording_differential(
    rec_id: str,
    data_uv: np.ndarray,
    sig_cfg: SignalConfig,
    engine: InferenceEngine,
    cwt_summaries: dict[str, Any],
    ctx_summaries: dict[str, Any],
    threshold: float,
    amp_threshold_uv: float,
    tta: bool,
    cond_dim: int,
    fallback_window_starts: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """
    Run full-recording sieve + NMS + `verify_recording_sspe_differential` on one recording.
    Returns `(differential_result, nms_events, n_sieve_windows)`.
    """
    win_len = int(sig_cfg.window_samples)
    batch_chunk = max(int(engine.inf_cfg.batch_size) * 4, 256)

    sieve_starts = fast_block_max_sieve(
        data_uv,
        window_samples=win_len,
        step_samples=int(sig_cfg.step_samples),
        broken_uv=float(sig_cfg.broken_channel_uv),
        amp_threshold_uv=float(amp_threshold_uv),
        flat_std_uv=float(sig_cfg.flat_channel_std_uv),
    )

    eval_starts = sieve_starts
    if eval_starts.size == 0 and fallback_window_starts is not None and fallback_window_starts.size > 0:
        eval_starts = fallback_window_starts

    all_probs_parts: list[np.ndarray] = []
    candidates: list[dict[str, Any]] = []
    waveforms_by_id: dict[str, np.ndarray] = {}

    for s in range(0, len(eval_starts), batch_chunk):
        chunk = eval_starts[s : s + batch_chunk]
        feats = extract_window_features_batch(
            data_uv,
            chunk,
            cwt_summaries,
            cfg=sig_cfg,
            context_summaries=ctx_summaries,
        )
        phys_in = (
            feats["physics_14d"][:, :cond_dim]
            if cond_dim > 8
            else feats["physics_8d"][:, :cond_dim]
        )
        phys_in = np.nan_to_num(phys_in, nan=0.0, posinf=0.0, neginf=0.0)
        pred = engine.predict_batch(feats["norm_wins"], phys_in, tta=tta)
        all_probs_parts.append(pred["probs"])

        if sieve_starts.size > 0:
            for i in range(len(chunk)):
                p_sspe = float(pred["sspe_prob"][i])
                if p_sspe >= threshold:
                    t_burst = float(feats["true_burst_time_sec"][i])
                    bid = f"{rec_id}_{t_burst:.3f}_{int(chunk[i])}"
                    probs_i = pred["probs"][i]
                    phys_i = feats["physics_14d"][i]
                    candidates.append(
                        {
                            "Burst_ID": bid,
                            "true_burst_time": t_burst,
                            "conf": p_sspe,
                            "Confidence": p_sspe,
                            "P_Artifact": float(probs_i[1]) if probs_i.shape[0] >= 2 else 0.0,
                            "P_NonSSPE": float(probs_i[3]) if probs_i.shape[0] >= 4 else 0.0,
                            "Macro_Periodicity_4_16s": float(phys_i[12]),
                            "Fast_Rhythmicity_05_35Hz": float(phys_i[13]),
                            "physics": phys_i,
                        }
                    )
                    waveforms_by_id[bid] = feats["raw_wins"][i].astype(np.float32, copy=True)

    nms_events = deduplicate_and_compute_ibi(
        candidates,
        refractory_sec=float(engine.inf_cfg.nms_refractory_sec),
        stitch_sec=3.0,
    )
    all_window_probs = (
        np.concatenate(all_probs_parts, axis=0)
        if all_probs_parts
        else None
    )

    # Keep only NMS waveforms for memory efficiency
    nms_bids = {str(ev["Burst_ID"]) for ev in nms_events}
    nms_waves = {bid: waveforms_by_id[bid] for bid in nms_bids if bid in waveforms_by_id}

    diff_res = verify_recording_sspe_differential(
        burst_rows=nms_events,
        waveforms_by_id=nms_waves,
        all_window_probs=all_window_probs,
        context_summaries=ctx_summaries,
    )
    return diff_res, nms_events, int(len(sieve_starts))


def _evaluate_non_sspe_recording(
    rec_id: str,
    group_name: str,
    expected_category: str,
    data_uv: np.ndarray,
    events_df: pd.DataFrame,
    sig_cfg: SignalConfig,
    engine: InferenceEngine,
    threshold: float,
    amp_threshold_uv: float,
    tta: bool,
    cond_dim: int,
    emg_hf_rms_uv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate window-level specificity, 4-class accuracy, FPR/hr, and recording differential verdict."""
    n_samples = int(data_uv.shape[1])
    dur_sec = float(n_samples) / float(sig_cfg.fs)
    dur_hr = max(dur_sec / 3600.0, 1e-6)
    batch_chunk = max(int(engine.inf_cfg.batch_size) * 4, 256)

    cwt_summaries = precompute_recording_cwt_summaries(data_uv, cfg=sig_cfg)
    ctx_summaries = precompute_recording_context_features(
        data_uv, cfg=sig_cfg, emg_hf_rms_uv=emg_hf_rms_uv
    )

    starts, y_true, is_active_mimic = _sample_labeled_window_starts(
        events_df, n_samples=n_samples, cfg=sig_cfg, slide_sec=2.0, max_bg_windows=80
    )

    probs_parts: list[np.ndarray] = []
    for s in range(0, len(starts), batch_chunk):
        chunk = starts[s : s + batch_chunk]
        feats = extract_window_features_batch(
            data_uv, chunk, cwt_summaries, cfg=sig_cfg, context_summaries=ctx_summaries
        )
        phys_in = (
            feats["physics_14d"][:, :cond_dim]
            if cond_dim > 8
            else feats["physics_8d"][:, :cond_dim]
        )
        phys_in = np.nan_to_num(phys_in, nan=0.0, posinf=0.0, neginf=0.0)
        pred = engine.predict_batch(feats["norm_wins"], phys_in, tta=tta)
        probs_parts.append(pred["probs"])

    win_probs = np.concatenate(probs_parts, axis=0) if probs_parts else np.empty((0, engine.model.config.num_clinical_classes), dtype=np.float32)
    p_sspe = win_probs[:, 0] if win_probs.shape[0] > 0 else np.empty(0, dtype=np.float32)
    pred_cls = np.argmax(win_probs, axis=1) if win_probs.shape[0] > 0 else np.empty(0, dtype=np.int64)

    win_spec = float(np.mean(p_sspe < threshold)) if p_sspe.size > 0 else 1.0
    win_4cls_acc = float(np.mean(pred_cls == y_true)) if y_true.size > 0 else float("nan")
    ictal_spec = (
        float(np.mean(p_sspe[is_active_mimic] < threshold))
        if np.any(is_active_mimic)
        else float("nan")
    )
    interictal_mask = (y_true == 2)
    interictal_spec = (
        float(np.mean(p_sspe[interictal_mask] < threshold))
        if np.any(interictal_mask)
        else float("nan")
    )

    diff_res, nms_events, n_sieve = _run_recording_differential(
        rec_id=rec_id,
        data_uv=data_uv,
        sig_cfg=sig_cfg,
        engine=engine,
        cwt_summaries=cwt_summaries,
        ctx_summaries=ctx_summaries,
        threshold=threshold,
        amp_threshold_uv=amp_threshold_uv,
        tta=tta,
        cond_dim=cond_dim,
        fallback_window_starts=starts,
    )

    n_false_events = int(len(nms_events))
    fpr_hr = float(n_false_events / dur_hr)
    verdict = str(diff_res["verdict"])
    is_non_sspe_correct = verdict not in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE")

    if expected_category == "MIMIC":
        exact_match = verdict == "NON_SSPE_EPILEPTIFORM_MIMIC"
    elif expected_category == "ARTIFACT":
        exact_match = verdict == "ARTIFACT_DOMINATED"
    else:
        exact_match = verdict in ("NORMAL_OR_NONSPECIFIC", "ARTIFACT_DOMINATED")

    del cwt_summaries, ctx_summaries
    gc.collect()

    return {
        "recording_id": rec_id,
        "group": group_name,
        "expected_category": expected_category,
        "duration_sec": dur_sec,
        "n_eval_windows": int(len(starts)),
        "n_sieve_windows": int(n_sieve),
        "n_false_nms_events": n_false_events,
        "fpr_per_hr": fpr_hr,
        "window_specificity": win_spec,
        "ictal_or_mimic_specificity": ictal_spec,
        "interictal_bg_specificity": interictal_spec,
        "window_4class_acc": win_4cls_acc,
        "max_p_sspe": float(np.max(p_sspe)) if p_sspe.size > 0 else 0.0,
        "mean_p_sspe": float(np.mean(p_sspe)) if p_sspe.size > 0 else 0.0,
        "verdict": verdict,
        "non_sspe_rejected": bool(is_non_sspe_correct),
        "exact_differential_match": bool(exact_match),
        "recording_stereotypy_r": diff_res["recording_stereotypy_r"],
        "sspe_score": diff_res["sspe_score"],
        "mimic_score": diff_res["mimic_score"],
        "macro_periodicity_median": diff_res["macro_periodicity_median"],
        "fast_rhythmicity_median": diff_res["fast_rhythmicity_median"],
        "y_true": y_true,
        "win_probs": win_probs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neurological Differential Diagnosis Benchmark Suite for SSPE Transformer v3."
    )
    parser.add_argument("--weights", type=str, default="sspe_transformer_v3.pth")
    parser.add_argument("--data-dir", type=str, default="data/train")
    parser.add_argument("--manifest", type=str, default="splits/autolabel_manifest.json")
    parser.add_argument("--benchmark-manifest", type=str, default="data/benchmarks/benchmark_manifest.json")
    parser.add_argument("--out-json", type=str, default="eval_results/benchmark_neuro_report.json")
    parser.add_argument("--device", type=str, choices=("auto", "gpu", "npu", "cpu", "cuda"), default="auto")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--tol-sec", type=float, default=1.5)
    parser.add_argument("--amp-threshold-uv", type=float, default=120.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args(argv)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(int(args.seed))
    logger = configure_logging(level=args.log_level, name="sspe_bench")

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Checkpoint not found: '{args.weights}'")

    load_dev = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    model, ckpt_meta = load_checkpoint(args.weights, device=load_dev, for_inference=True)
    sig_cfg = _build_signal_config_from_meta(ckpt_meta)
    calib_meta = dict(ckpt_meta.get("calibration") or {})
    n_classes = int(model.config.num_clinical_classes)
    cond_dim = int(model.config.cond_dim)

    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(calib_meta.get("optimal_threshold", InferenceConfig().threshold))
    )
    temperature = float(calib_meta.get("temperature", 1.0))
    class_bias = calib_meta.get("class_bias")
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
    tta = not bool(args.no_tta)

    logger.info(
        "Benchmarking '%s' (classes=%d, cond_dim=%d, T=%.3f, thr=%.3f) on backend=%s",
        args.weights,
        n_classes,
        cond_dim,
        temperature,
        threshold,
        engine.backend_name,
    )

    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Held-Out Human SSPE Test Patients (test_patients_human)
    # ------------------------------------------------------------------
    manifest_path = args.manifest
    if not os.path.exists(manifest_path):
        manifest_path = os.path.join("splits", "patient_split_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        split_manifest = json.load(f)
    test_human_pats = set(
        split_manifest.get("test_patients_human") or split_manifest.get("test_patients") or []
    )

    sspe_patient_rows: list[dict[str, Any]] = []
    sspe_y_all_list: list[np.ndarray] = []
    sspe_probs_all_list: list[np.ndarray] = []
    sspe_logits_all_list: list[np.ndarray] = []
    sspe_rec_diffs: list[dict[str, Any]] = []

    for edf_path in deduplicate_edf_paths(args.data_dir):
        stem = os.path.splitext(edf_path)[0]
        tsv_path = f"{stem}_events.tsv"
        if not os.path.exists(tsv_path):
            continue
        pat_id = extract_visit_metadata(edf_path)["patient_id"]
        if pat_id not in test_human_pats:
            continue

        events_df = parse_bids_events(tsv_path)
        data_uv, rec_meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
        cwt_summaries = precompute_recording_cwt_summaries(data_uv, cfg=sig_cfg)
        ctx_summaries = (
            precompute_recording_context_features(
                data_uv, cfg=sig_cfg, emg_hf_rms_uv=rec_meta.get("emg_hf_rms_uv")
            )
            if cond_dim > 8
            else None
        )

        win_eval = _evaluate_recording_windows(
            data_uv=data_uv,
            cwt_summaries=cwt_summaries,
            sig_cfg=sig_cfg,
            engine=engine,
            events_df=events_df,
            amp_threshold_uv=float(args.amp_threshold_uv),
            tta=tta,
            cond_dim=cond_dim,
            context_summaries=ctx_summaries,
        )

        pat_rec = {
            "patient_id": pat_id,
            "evt_y_true": win_eval["evt_y_true"],
            "evt_probs": win_eval["evt_probs"],
            "recordings": [
                {
                    "recording_id": rec_meta["recording_id"],
                    "duration_sec": float(rec_meta["duration_sec"]),
                    "events_df": events_df,
                    "sieve_records": win_eval["sieve_records"],
                    "labeled_df": win_eval["labeled_df"],
                    "evt_probs": win_eval["evt_probs"],
                }
            ],
        }
        pm_active = _compute_patient_metrics(
            pat_rec,
            threshold=threshold,
            tol_sec=float(args.tol_sec),
            refractory_sec=float(inf_cfg.nms_refractory_sec),
            span_mode="annotated_active",
        )

        diff_res, nms_events, _ = _run_recording_differential(
            rec_id=rec_meta["recording_id"],
            data_uv=data_uv,
            sig_cfg=sig_cfg,
            engine=engine,
            cwt_summaries=cwt_summaries,
            ctx_summaries=ctx_summaries or {},
            threshold=threshold,
            amp_threshold_uv=float(args.amp_threshold_uv),
            tta=tta,
            cond_dim=cond_dim,
        )

        verdict = str(diff_res["verdict"])
        is_sspe_diag = verdict in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE")
        sspe_rec_diffs.append(
            {
                "recording_id": rec_meta["recording_id"],
                "patient_id": pat_id,
                "verdict": verdict,
                "sspe_confirmed_or_possible": bool(is_sspe_diag),
                "exact_confirmed_sspe": verdict == "CONFIRMED_SSPE",
                "n_nms_bursts": len(nms_events),
                "recording_stereotypy_r": diff_res["recording_stereotypy_r"],
                "sspe_score": diff_res["sspe_score"],
                "mimic_score": diff_res["mimic_score"],
                "active_f1": pm_active["f1"],
                "active_sens": pm_active["sensitivity"],
                "active_prec": pm_active["precision"],
            }
        )
        sspe_patient_rows.append(pm_active)
        if win_eval["evt_y_true"].size > 0:
            sspe_y_all_list.append(win_eval["evt_y_true"])
            sspe_probs_all_list.append(win_eval["evt_probs"])
            sspe_logits_all_list.append(win_eval["evt_logits"])

        logger.info(
            "[SSPE-TEST] %-14s | verdict=%-26s | bursts=%3d | stereoR=%.3f | actF1=%.3f",
            pat_id,
            verdict,
            len(nms_events),
            diff_res["recording_stereotypy_r"],
            pm_active["f1"] if not math.isnan(pm_active["f1"]) else 0.0,
        )

        del data_uv, cwt_summaries, ctx_summaries, win_eval
        gc.collect()

    y_sspe_all = np.concatenate(sspe_y_all_list, axis=0) if sspe_y_all_list else np.empty(0, dtype=np.int64)
    p_sspe_all = np.concatenate(sspe_probs_all_list, axis=0) if sspe_probs_all_list else np.empty((0, n_classes), dtype=np.float32)
    l_sspe_all = np.concatenate(sspe_logits_all_list, axis=0) if sspe_logits_all_list else np.empty((0, n_classes), dtype=np.float32)

    sspe_cal = compute_calibration_and_paz(
        y_true=y_sspe_all,
        logits=l_sspe_all,
        probs=p_sspe_all,
        threshold=threshold,
        n_bins=15,
    )
    y_bin_sspe = (y_sspe_all == 0).astype(np.int64)
    sspe_pr_auc = float(average_precision_score(y_bin_sspe, p_sspe_all[:, 0])) if np.unique(y_bin_sspe).size >= 2 else float("nan")
    sspe_roc_auc = float(roc_auc_score(y_bin_sspe, p_sspe_all[:, 0])) if np.unique(y_bin_sspe).size >= 2 else float("nan")
    tp_probs_sspe = p_sspe_all[y_sspe_all == 0, 0] if np.any(y_sspe_all == 0) else np.empty(0, dtype=np.float32)
    sspe_med_tp_prob = float(np.median(tp_probs_sspe)) if tp_probs_sspe.size > 0 else float("nan")

    tot_tp = sum(m["tp"] for m in sspe_patient_rows)
    tot_fp = sum(m["fp"] for m in sspe_patient_rows)
    tot_fn = sum(m["fn"] for m in sspe_patient_rows)
    sspe_active_micro_f1 = float(2.0 * tot_tp / max(2 * tot_tp + tot_fp + tot_fn, 1))
    sspe_active_macro_f1 = float(np.nanmean([m["f1"] for m in sspe_patient_rows])) if sspe_patient_rows else float("nan")

    # ------------------------------------------------------------------
    # 2. Held-Out Siena Epilepsy + EEGMMIDB Controls + Biophysical Mimics
    # ------------------------------------------------------------------
    non_sspe_results: list[dict[str, Any]] = []

    if os.path.exists(args.benchmark_manifest):
        with open(args.benchmark_manifest, "r", encoding="utf-8") as f:
            bm = json.load(f)
        bm_splits = bm.get("splits", {})

        for edf_path in bm_splits.get("test_epilepsy", []):
            if not os.path.exists(edf_path):
                continue
            tsv_path = f"{os.path.splitext(edf_path)[0]}_events.tsv"
            events_df = parse_bids_events(tsv_path)
            data_uv, rec_meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
            res = _evaluate_non_sspe_recording(
                rec_id=rec_meta["recording_id"],
                group_name="test_epilepsy",
                expected_category="MIMIC",
                data_uv=data_uv,
                events_df=events_df,
                sig_cfg=sig_cfg,
                engine=engine,
                threshold=threshold,
                amp_threshold_uv=float(args.amp_threshold_uv),
                tta=tta,
                cond_dim=cond_dim,
                emg_hf_rms_uv=rec_meta.get("emg_hf_rms_uv"),
            )
            non_sspe_results.append(res)
            logger.info(
                "[%s] %-16s | winSpec=%.2f%% | 4clsAcc=%.1f%% | FPR/hr=%.2f | verdict=%s",
                res["group"],
                res["recording_id"],
                res["window_specificity"] * 100.0,
                res["window_4class_acc"] * 100.0 if not math.isnan(res["window_4class_acc"]) else 0.0,
                res["fpr_per_hr"],
                res["verdict"],
            )
            del data_uv
            gc.collect()

        for edf_path in bm_splits.get("test_control", []):
            if not os.path.exists(edf_path):
                continue
            tsv_path = f"{os.path.splitext(edf_path)[0]}_events.tsv"
            events_df = parse_bids_events(tsv_path)
            data_uv, rec_meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
            res = _evaluate_non_sspe_recording(
                rec_id=rec_meta["recording_id"],
                group_name="test_control",
                expected_category="CONTROL",
                data_uv=data_uv,
                events_df=events_df,
                sig_cfg=sig_cfg,
                engine=engine,
                threshold=threshold,
                amp_threshold_uv=float(args.amp_threshold_uv),
                tta=tta,
                cond_dim=cond_dim,
                emg_hf_rms_uv=rec_meta.get("emg_hf_rms_uv"),
            )
            non_sspe_results.append(res)
            logger.info(
                "[%s] %-16s | winSpec=%.2f%% | 4clsAcc=%.1f%% | FPR/hr=%.2f | verdict=%s",
                res["group"],
                res["recording_id"],
                res["window_specificity"] * 100.0,
                res["window_4class_acc"] * 100.0 if not math.isnan(res["window_4class_acc"]) else 0.0,
                res["fpr_per_hr"],
                res["verdict"],
            )
            del data_uv
            gc.collect()

    # Synthetic Biophysical Mimics (strictly split="test")
    mimic_suite = build_mimic_suite(split="test", fs=sig_cfg.fs, seed_offset=1000, duration_sec=120.0)
    for name, (raw_uv, raw_ev_df) in mimic_suite.items():
        ev_df = raw_ev_df.copy()
        ev_df["onset"] = pd.to_numeric(ev_df["onset"], errors="coerce").fillna(0.0)
        ev_df["duration"] = pd.to_numeric(ev_df["duration"], errors="coerce").fillna(0.0)
        ev_df["center"] = ev_df["onset"] + ev_df["duration"] / 2.0
        ev_df["end"] = ev_df["onset"] + ev_df["duration"]
        ev_df["raw_trial_type"] = ev_df["trial_type"].astype(str).str.strip()
        ev_df["label"] = ev_df["raw_trial_type"].str.upper().map(_classify_trial_type).astype(int)

        filt_uv, emg_rms = _preprocess_mimic_array(raw_uv, cfg=sig_cfg)
        exp_cat = "ARTIFACT" if "artifact" in name else "MIMIC"
        res = _evaluate_non_sspe_recording(
            rec_id=name,
            group_name="mimic_test",
            expected_category=exp_cat,
            data_uv=filt_uv,
            events_df=ev_df,
            sig_cfg=sig_cfg,
            engine=engine,
            threshold=threshold,
            amp_threshold_uv=float(args.amp_threshold_uv),
            tta=tta,
            cond_dim=cond_dim,
            emg_hf_rms_uv=emg_rms,
        )
        non_sspe_results.append(res)
        logger.info(
            "[mimic_test] %-24s | winSpec=%.2f%% | 4clsAcc=%.1f%% | FPR/hr=%.2f | verdict=%s",
            name,
            res["window_specificity"] * 100.0,
            res["window_4class_acc"] * 100.0 if not math.isnan(res["window_4class_acc"]) else 0.0,
            res["fpr_per_hr"],
            res["verdict"],
        )
        del filt_uv, raw_uv
        gc.collect()

    # ------------------------------------------------------------------
    # 3. Aggregate Gates & Differential Table
    # ------------------------------------------------------------------
    sspe_rec_acc = (
        float(np.mean([r["sspe_confirmed_or_possible"] for r in sspe_rec_diffs]))
        if sspe_rec_diffs
        else 0.0
    )
    non_sspe_reject_acc = (
        float(np.mean([r["non_sspe_rejected"] for r in non_sspe_results]))
        if non_sspe_results
        else 0.0
    )
    non_sspe_exact_acc = (
        float(np.mean([r["exact_differential_match"] for r in non_sspe_results]))
        if non_sspe_results
        else 0.0
    )
    total_recordings = len(sspe_rec_diffs) + len(non_sspe_results)
    overall_diff_acc = (
        float(
            (
                sum(int(r["sspe_confirmed_or_possible"]) for r in sspe_rec_diffs)
                + sum(int(r["exact_differential_match"]) for r in non_sspe_results)
            )
            / max(total_recordings, 1)
        )
    )
    overall_sspe_vs_non_acc = (
        float(
            (
                sum(int(r["sspe_confirmed_or_possible"]) for r in sspe_rec_diffs)
                + sum(int(r["non_sspe_rejected"]) for r in non_sspe_results)
            )
            / max(total_recordings, 1)
        )
    )

    min_non_sspe_win_spec = (
        float(min(r["window_specificity"] for r in non_sspe_results))
        if non_sspe_results
        else 1.0
    )
    mean_non_sspe_win_spec = (
        float(np.mean([r["window_specificity"] for r in non_sspe_results]))
        if non_sspe_results
        else 1.0
    )

    targets = {
        "sspe_pr_auc_ge_095": bool(sspe_pr_auc >= 0.95),
        "sspe_roc_auc_ge_095": bool(sspe_roc_auc >= 0.95),
        "sspe_active_f1_ge_085": bool(max(sspe_active_micro_f1, sspe_active_macro_f1) >= 0.85),
        "sspe_med_tp_prob_ge_080": bool(sspe_med_tp_prob >= 0.80),
        "sspe_ece_le_008": bool(sspe_cal["ece"] <= 0.08),
        "non_sspe_all_win_spec_ge_095": bool(min_non_sspe_win_spec >= 0.95),
        "recording_differential_acc_100": bool(overall_diff_acc >= 0.9999 and overall_sspe_vs_non_acc >= 0.9999),
    }

    clean_non_sspe = [
        {k: v for k, v in r.items() if k not in ("y_true", "win_probs")}
        for r in non_sspe_results
    ]

    report = {
        "config": {
            "weights": os.path.abspath(args.weights),
            "backend": engine.backend_name,
            "threshold": threshold,
            "temperature": temperature,
            "class_bias": class_bias,
            "elapsed_sec": float(time.perf_counter() - t0),
        },
        "held_out_sspe": {
            "n_patients": len(sspe_rec_diffs),
            "pr_auc_pooled": sspe_pr_auc,
            "roc_auc_pooled": sspe_roc_auc,
            "active_micro_f1": sspe_active_micro_f1,
            "active_macro_f1": sspe_active_macro_f1,
            "median_tp_p_sspe": sspe_med_tp_prob,
            "ece": sspe_cal["ece"],
            "brier_score": sspe_cal["brier_score"],
            "aurc": sspe_cal["aurc"],
            "recording_sspe_detection_acc": sspe_rec_acc,
            "recordings": sspe_rec_diffs,
        },
        "held_out_non_sspe": {
            "n_recordings": len(clean_non_sspe),
            "min_window_specificity": min_non_sspe_win_spec,
            "mean_window_specificity": mean_non_sspe_win_spec,
            "non_sspe_rejection_acc": non_sspe_reject_acc,
            "exact_differential_acc": non_sspe_exact_acc,
            "recordings": clean_non_sspe,
        },
        "summary": {
            "overall_differential_accuracy": overall_diff_acc,
            "overall_sspe_vs_non_sspe_accuracy": overall_sspe_vs_non_acc,
            "targets": targets,
            "all_targets_passed": bool(all(targets.values())),
        },
    }

    # Print formatted differential table
    print("\n" + "=" * 98)
    print("  NEUROLOGICAL DIFFERENTIAL DIAGNOSIS BENCHMARK REPORT (HELD-OUT COHORTS)")
    print("=" * 98)
    print(
        f"SSPE Test (n={len(sspe_rec_diffs)}): PR-AUC={sspe_pr_auc:.4f} | ROC-AUC={sspe_roc_auc:.4f} | "
        f"Active F1(mic/mac)={sspe_active_micro_f1:.4f}/{sspe_active_macro_f1:.4f} | "
        f"Med TP P={sspe_med_tp_prob:.4f} | ECE={sspe_cal['ece']:.4f}"
    )
    print(
        f"Differential Accuracy: Exact={overall_diff_acc*100:.1f}% | "
        f"SSPE-vs-NonSSPE={overall_sspe_vs_non_acc*100:.1f}% | "
        f"Min Non-SSPE Spec={min_non_sspe_win_spec*100:.2f}%"
    )
    print("\n--- Held-Out Human SSPE Patients ---")
    print(f"  {'Patient':>12s} | {'Verdict':>26s} | {'Bursts':>6s} | {'StereoR':>7s} | {'SSPE_Sc':>7s} | {'ActF1':>6s}")
    print("  " + "-" * 78)
    for r in sspe_rec_diffs:
        print(
            f"  {r['patient_id']:>12s} | {r['verdict']:>26s} | {r['n_nms_bursts']:6d} | "
            f"{r['recording_stereotypy_r']:7.3f} | {r['sspe_score']:7.3f} | {r['active_f1']:6.3f}"
        )

    print("\n--- Held-Out Epilepsy, Healthy Controls & Neurological Mimics ---")
    print(
        f"  {'Recording':>24s} | {'Group':>13s} | {'WinSpec':>7s} | {'4ClsAcc':>7s} | "
        f"{'FPR/hr':>6s} | {'Verdict':>26s} | {'OK':>3s}"
    )
    print("  " + "-" * 98)
    for r in clean_non_sspe:
        acc_s = f"{r['window_4class_acc']*100:6.1f}%" if not math.isnan(r["window_4class_acc"]) else "   N/A "
        ok_s = "YES" if (r["non_sspe_rejected"] and r["exact_differential_match"]) else " NO"
        print(
            f"  {r['recording_id']:>24s} | {r['group']:>13s} | {r['window_specificity']*100:6.2f}% | "
            f"{acc_s:>7s} | {r['fpr_per_hr']:6.2f} | {r['verdict']:>26s} | {ok_s:>3s}"
        )

    print("\n--- Target Gate Summary ---")
    for k, passed in targets.items():
        print(f"  {k:34s}: {'PASS' if passed else 'FAIL'}")
    print("=" * 98 + "\n")

    if args.out_json:
        parent = os.path.dirname(os.path.abspath(args.out_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(_json_safe(report), f, indent=2)
        logger.info("Saved benchmark report to '%s'.", args.out_json)

    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
