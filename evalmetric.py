"""Clinical & calibration evaluation suite for the SSPE RadermeckerTransformer (3-class 8D & 4-class 14D)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
import os
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
import torch

from sspe_core.biophysics import (
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.checkpoint import load_checkpoint
from sspe_core.config import CLASS_NAMES_3, CLASS_NAMES_4, InferenceConfig, SignalConfig
from sspe_core.preprocessing import (
    fast_block_max_sieve,
    load_and_preprocess_edf,
    parse_bids_events,
)
from sspe_core.runtime import InferenceEngine, softmax_np
from sspe_core.staging import deduplicate_and_compute_ibi
from sspe_core.utils import (
    configure_logging,
    deduplicate_edf_paths,
    extract_visit_metadata,
    set_seed,
)


CLASS_LABELS: tuple[str, str, str] = CLASS_NAMES_3
SWEEP_THRESHOLDS: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `evalmetric.py`."""
    parser = argparse.ArgumentParser(
        description=(
            "Neurologist-grade clinical evaluation and calibration suite for SSPE "
            "Radermecker complex detection (supports 4-class 14D and legacy 3-class 8D)."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/train",
        help="Directory containing EDF recordings and matching *_events.tsv files.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="splits/patient_split_manifest.json",
        help="Path to patient split manifest JSON (prevents train leakage).",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("test", "val_fold", "all"),
        default="test",
        help="Evaluation split from manifest ('test', 'val_fold', or explicit 'all').",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Validation fold index when --split val_fold is selected.",
    )
    parser.add_argument(
        "--eval-span",
        type=str,
        choices=("full", "annotated_active", "both"),
        default="both",
        help=(
            "Evaluation span mode on sparse human TSVs: 'full', 'annotated_active', "
            "or 'both' (reports both full-recording and active annotated-span metrics)."
        ),
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="sspe_transformer_v3.pth",
        help="Path to trained checkpoint (.pth, v3.0/v2.0 or legacy state_dict).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "gpu", "npu", "cpu", "cuda"),
        default="auto",
        help="Inference device routing ('auto' tries OpenVINO GPU->NPU->CPU then PyTorch).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="SSPE probability threshold (defaults to checkpoint optimal_threshold or 0.40).",
    )
    parser.add_argument(
        "--tol-sec",
        type=float,
        default=1.5,
        help="Temporal matching tolerance (seconds) around [onset - tol, onset + duration + tol].",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional directory for saving evaluation JSON and diagnostic PNG plots.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional explicit path for exported JSON evaluation report.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging verbosity (DEBUG, INFO, WARNING, ERROR).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--amp-threshold-uv",
        type=float,
        default=120.0,
        help="Minimum peak-to-peak amplitude (uV) for the fast_block_max_sieve.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=500,
        help="Patient-clustered bootstrap iterations for 95%% confidence intervals.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for evaluation and bootstrap resampling.",
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable polarity-inverted TTA probability averaging.",
    )
    return parser


def _json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/non-finite objects into strict JSON-safe primitives."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _resolve_device_routing(
    device_arg: str,
    batch_size: int,
    threshold: float,
) -> tuple[InferenceConfig, bool, str | None]:
    """Map CLI `--device` into InferenceConfig + OpenVINO/PyTorch flags."""
    mode = device_arg.lower().strip()
    if mode == "auto":
        inf_cfg = InferenceConfig(
            batch_size=batch_size,
            threshold=threshold,
            device_order=("GPU", "NPU", "CPU"),
        )
        return inf_cfg, True, None
    if mode == "gpu":
        inf_cfg = InferenceConfig(
            batch_size=batch_size,
            threshold=threshold,
            device_order=("GPU",),
        )
        return inf_cfg, True, None
    if mode == "npu":
        inf_cfg = InferenceConfig(
            batch_size=batch_size,
            threshold=threshold,
            device_order=("NPU",),
        )
        return inf_cfg, True, None
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Device 'cuda' was requested, but torch.cuda.is_available() is False.")
        inf_cfg = InferenceConfig(batch_size=batch_size, threshold=threshold)
        return inf_cfg, False, "cuda"
    inf_cfg = InferenceConfig(batch_size=batch_size, threshold=threshold)
    return inf_cfg, False, "cpu"


def _build_signal_config_from_meta(meta: Mapping[str, Any]) -> SignalConfig:
    """Construct a SignalConfig aligned with checkpoint preprocessing metadata."""
    pre = dict(meta.get("preprocessing_config") or {})
    defaults = SignalConfig()
    return SignalConfig(
        fs=int(pre.get("fs", defaults.fs)),
        window_sec=float(pre.get("window_sec", defaults.window_sec)),
        window_samples=int(pre.get("window_samples", defaults.window_samples)),
        step_sec=float(pre.get("step_sec", defaults.step_sec)),
        step_samples=int(pre.get("step_samples", defaults.step_samples)),
        notch_hz=float(pre.get("notch_hz", defaults.notch_hz)),
        l_freq_hz=float(pre.get("l_freq_hz", defaults.l_freq_hz)),
        h_freq_hz=float(pre.get("h_freq_hz", defaults.h_freq_hz)),
        iqr_floor_uv=float(pre.get("iqr_floor_uv", defaults.iqr_floor_uv)),
        broken_channel_uv=float(pre.get("broken_channel_uv", defaults.broken_channel_uv)),
        flat_channel_std_uv=float(pre.get("flat_channel_std_uv", defaults.flat_channel_std_uv)),
        standard_10_20=tuple(pre.get("channels", defaults.standard_10_20)),
        left_idx=tuple(pre.get("left_idx", defaults.left_idx)),
        right_idx=tuple(pre.get("right_idx", defaults.right_idx)),
        cwt_freqs=tuple(float(f) for f in pre.get("cwt_freqs", defaults.cwt_freqs)),
        montage_mode=str(pre.get("montage_mode", defaults.montage_mode)),
    )


def _select_eval_edfs(
    data_dir: str,
    manifest_path: str,
    split: str,
    fold: int,
    logger: Any,
) -> tuple[list[str], set[str] | None]:
    """
    Filter EDF recordings according to the patient split manifest so training data
    is never silently evaluated. Supports both `patient_split_manifest.json` and
    `autolabel_manifest.json`.
    """
    all_edfs = deduplicate_edf_paths(data_dir)
    if not all_edfs:
        raise FileNotFoundError(f"No EDF files found in '{data_dir}'.")

    paired_edfs: list[str] = []
    for edf_path in all_edfs:
        stem = os.path.splitext(edf_path)[0]
        tsv_path = f"{stem}_events.tsv"
        if os.path.exists(tsv_path):
            paired_edfs.append(edf_path)

    if not paired_edfs:
        raise FileNotFoundError(f"No EDF + '_events.tsv' pairs found in '{data_dir}'.")

    if split == "all":
        logger.warning(
            "Evaluating with '--split all' across %d paired EDFs in '%s'.",
            len(paired_edfs),
            data_dir,
        )
        return paired_edfs, None

    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Split manifest '{manifest_path}' not found for --split '{split}'."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if split == "test":
        raw_test = manifest.get("test_patients") or manifest.get("test_patients_human") or []
        allowed_patients = {str(p) for p in raw_test}
    elif split == "val_fold":
        folds = manifest.get("folds")
        if not folds and manifest.get("base_split_manifest") and os.path.exists(manifest["base_split_manifest"]):
            with open(manifest["base_split_manifest"], "r", encoding="utf-8") as bf:
                folds = json.load(bf).get("folds", [])
        folds = folds or []
        fold_entry = next((fd for fd in folds if int(fd.get("fold", -1)) == int(fold)), None)
        if fold_entry is None:
            available = [int(fd.get("fold", -1)) for fd in folds]
            raise ValueError(f"Fold {fold} not found in '{manifest_path}' (available: {available}).")
        allowed_patients = {str(p) for p in fold_entry.get("val_patients", [])}
    else:
        raise ValueError(f"Unsupported split '{split}'.")

    if not allowed_patients:
        raise ValueError(f"Split '{split}' (fold={fold}) in '{manifest_path}' contains 0 patients.")

    filtered = [
        p for p in paired_edfs if extract_visit_metadata(p)["patient_id"] in allowed_patients
    ]
    if not filtered:
        raise FileNotFoundError(
            f"No EDF recordings in '{data_dir}' matched the {len(allowed_patients)} "
            f"patients in split '{split}' (fold={fold})."
        )

    logger.info(
        "Split filter '%s'%s: selected %d/%d paired EDFs across %d target patients.",
        split,
        f" (fold={fold})" if split == "val_fold" else "",
        len(filtered),
        len(paired_edfs),
        len(allowed_patients),
    )
    return filtered, allowed_patients


def _centered_window_start(
    center_sec: float,
    fs: int,
    window_samples: int,
    n_samples: int,
) -> int:
    """Compute a bounds-clamped 8s window start sample centered at `center_sec`."""
    half = window_samples // 2
    s = int(round(center_sec * fs)) - half
    return max(0, min(s, n_samples - window_samples))


def _match_predictions_to_events(
    pred_events: Sequence[Mapping[str, Any]],
    sspe_df: pd.DataFrame,
    art_df: pd.DataFrame,
    bg_df: pd.DataFrame,
    tol_sec: float,
    non_sspe_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Strictly 1-to-1 match NMS predictions against [onset - tol, onset + duration + tol]
    and classify unmatched false positives against ARTIFACT / BACKGROUND / NON_SSPE_NEURO intervals.
    """
    n_sspe = len(sspe_df)
    sspe_onsets = sspe_df["onset"].to_numpy(dtype=np.float64) if n_sspe else np.empty(0, dtype=np.float64)
    sspe_ends = sspe_df["end"].to_numpy(dtype=np.float64) if n_sspe else np.empty(0, dtype=np.float64)
    sspe_centers = sspe_df["center"].to_numpy(dtype=np.float64) if n_sspe else np.empty(0, dtype=np.float64)

    art_onsets = art_df["onset"].to_numpy(dtype=np.float64) if len(art_df) else np.empty(0, dtype=np.float64)
    art_ends = art_df["end"].to_numpy(dtype=np.float64) if len(art_df) else np.empty(0, dtype=np.float64)

    bg_onsets = bg_df["onset"].to_numpy(dtype=np.float64) if len(bg_df) else np.empty(0, dtype=np.float64)
    bg_ends = bg_df["end"].to_numpy(dtype=np.float64) if len(bg_df) else np.empty(0, dtype=np.float64)

    ns_len = len(non_sspe_df) if non_sspe_df is not None else 0
    ns_onsets = non_sspe_df["onset"].to_numpy(dtype=np.float64) if ns_len else np.empty(0, dtype=np.float64)
    ns_ends = non_sspe_df["end"].to_numpy(dtype=np.float64) if ns_len else np.empty(0, dtype=np.float64)

    sorted_preds = sorted(pred_events, key=lambda c: float(c.get("conf", 0.0)), reverse=True)

    matched_gt_indices: set[int] = set()
    matched_art_indices: set[int] = set()
    matched_bg_indices: set[int] = set()
    matched_non_sspe_indices: set[int] = set()
    tp = 0
    fp = 0
    fp_in_art = 0
    fp_in_bg = 0
    fp_in_non_sspe = 0
    fp_unlabeled = 0

    for cand in sorted_preds:
        t_pred = float(cand["true_burst_time"])
        if n_sspe > 0:
            in_window = (t_pred >= (sspe_onsets - tol_sec)) & (t_pred <= (sspe_ends + tol_sec))
            candidate_idxs = [int(i) for i in np.where(in_window)[0] if int(i) not in matched_gt_indices]
        else:
            candidate_idxs = []

        if candidate_idxs:
            min_idx = min(candidate_idxs, key=lambda idx: abs(float(sspe_centers[idx]) - t_pred))
            if min_idx not in matched_gt_indices:
                matched_gt_indices.add(min_idx)
                tp += 1
                continue

        fp += 1
        in_art = np.where((t_pred >= (art_onsets - tol_sec)) & (t_pred <= (art_ends + tol_sec)))[0]
        in_bg = np.where((t_pred >= (bg_onsets - tol_sec)) & (t_pred <= (bg_ends + tol_sec)))[0]
        in_ns = np.where((t_pred >= (ns_onsets - tol_sec)) & (t_pred <= (ns_ends + tol_sec)))[0]
        if in_art.size > 0:
            fp_in_art += 1
            for idx in in_art:
                matched_art_indices.add(int(idx))
        elif in_ns.size > 0:
            fp_in_non_sspe += 1
            for idx in in_ns:
                matched_non_sspe_indices.add(int(idx))
        elif in_bg.size > 0:
            fp_in_bg += 1
            for idx in in_bg:
                matched_bg_indices.add(int(idx))
        else:
            fp_unlabeled += 1

    fn = n_sspe - len(matched_gt_indices)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "fp_in_artifact": int(fp_in_art),
        "fp_in_background": int(fp_in_bg),
        "fp_in_non_sspe": int(fp_in_non_sspe),
        "fp_unlabeled": int(fp_unlabeled),
        "matched_gt_indices": matched_gt_indices,
        "matched_art_indices": matched_art_indices,
        "matched_bg_indices": matched_bg_indices,
        "matched_non_sspe_indices": matched_non_sspe_indices,
    }


def _evaluate_recording_windows(
    data_uv: np.ndarray,
    cwt_summaries: Mapping[str, Any],
    sig_cfg: SignalConfig,
    engine: InferenceEngine,
    events_df: pd.DataFrame,
    amp_threshold_uv: float,
    tta: bool,
    cond_dim: int,
    context_summaries: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run `fast_block_max_sieve` over the full recording AND evaluate centered windows
    for all explicit BIDS events (`0..n_classes-1`). Supports both 8D/3-class and 14D/4-class.
    """
    n_samples = int(data_uv.shape[1])
    fs = int(sig_cfg.fs)
    win_len = int(sig_cfg.window_samples)
    batch_chunk = max(int(engine.inf_cfg.batch_size) * 4, 256)
    n_classes = int(engine.model.config.num_clinical_classes)

    def _select_phys(feats_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        if cond_dim > 8 and "physics_14d" in feats_dict:
            arr = feats_dict["physics_14d"][:, :cond_dim]
        else:
            arr = feats_dict["physics_8d"][:, :cond_dim]
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # 1. Full-recording O(N) sieve scan
    sieve_starts = fast_block_max_sieve(
        data_uv,
        window_samples=win_len,
        step_samples=int(sig_cfg.step_samples),
        broken_uv=float(sig_cfg.broken_channel_uv),
        amp_threshold_uv=float(amp_threshold_uv),
        flat_std_uv=float(sig_cfg.flat_channel_std_uv),
    )

    sieve_records: list[dict[str, Any]] = []
    for s in range(0, len(sieve_starts), batch_chunk):
        chunk_starts = sieve_starts[s : s + batch_chunk]
        feats = extract_window_features_batch(
            data_uv,
            chunk_starts,
            cwt_summaries,
            cfg=sig_cfg,
            context_summaries=context_summaries,
        )
        phys_in = _select_phys(feats)
        pred = engine.predict_batch(feats["norm_wins"], phys_in, tta=tta)
        for i in range(len(chunk_starts)):
            sieve_records.append(
                {
                    "start_sample": int(chunk_starts[i]),
                    "true_burst_time": float(feats["true_burst_time_sec"][i]),
                    "conf": float(pred["sspe_prob"][i]),
                    "probs": pred["probs"][i].astype(np.float32),
                    "logits": pred["logits"][i].astype(np.float32),
                }
            )

    # 2. Labeled event centered windows
    valid_lbls = [0, 1, 2, 3] if n_classes >= 4 else [0, 1, 2]
    labeled_df = events_df[events_df["label"].isin(valid_lbls)].reset_index(drop=True)
    if len(labeled_df) > 0:
        evt_starts = np.asarray(
            [
                _centered_window_start(float(c), fs, win_len, n_samples)
                for c in labeled_df["center"].to_numpy(dtype=np.float64)
            ],
            dtype=np.int64,
        )
        evt_y_true = labeled_df["label"].to_numpy(dtype=np.int64)
        evt_probs_parts: list[np.ndarray] = []
        evt_logits_parts: list[np.ndarray] = []
        for s in range(0, len(evt_starts), batch_chunk):
            chunk_starts = evt_starts[s : s + batch_chunk]
            feats = extract_window_features_batch(
                data_uv,
                chunk_starts,
                cwt_summaries,
                cfg=sig_cfg,
                context_summaries=context_summaries,
            )
            phys_in = _select_phys(feats)
            pred = engine.predict_batch(feats["norm_wins"], phys_in, tta=tta)
            evt_probs_parts.append(pred["probs"])
            evt_logits_parts.append(pred["logits"])
        evt_probs = np.concatenate(evt_probs_parts, axis=0)
        evt_logits = np.concatenate(evt_logits_parts, axis=0)
    else:
        evt_y_true = np.empty(0, dtype=np.int64)
        evt_probs = np.empty((0, n_classes), dtype=np.float32)
        evt_logits = np.empty((0, n_classes), dtype=np.float32)

    return {
        "n_sieve_windows": int(len(sieve_starts)),
        "sieve_records": sieve_records,
        "labeled_df": labeled_df,
        "evt_y_true": evt_y_true,
        "evt_probs": evt_probs,
        "evt_logits": evt_logits,
    }


def _safe_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC safely, returning NaN when fewer than 2 classes exist."""
    if y_bin.size == 0 or np.unique(y_bin).size < 2:
        return float("nan")
    return float(roc_auc_score(y_bin, scores))


def _safe_ap(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute PR-AUC (average precision) safely, returning NaN on 1-class inputs."""
    if y_bin.size == 0 or np.unique(y_bin).size < 2:
        return float("nan")
    return float(average_precision_score(y_bin, scores))


def _compute_patient_metrics(
    pat_rec: Mapping[str, Any],
    threshold: float,
    tol_sec: float,
    refractory_sec: float,
    span_mode: str = "full",
) -> dict[str, Any]:
    """
    Compute event-level and window-level metrics for one patient (across visits).
    `span_mode`: `'full'` or `'annotated_active'` (restricts sieve predictions &
    duration denominator to `[min_onset - tol - 1s, max_end + tol + 1s]`).
    """
    evt_probs_pat = pat_rec["evt_probs"]
    n_classes = int(evt_probs_pat.shape[1]) if evt_probs_pat.ndim == 2 and evt_probs_pat.shape[0] > 0 else 3

    tp_total = 0
    fp_total = 0
    fn_total = 0
    fp_art_total = 0
    fp_bg_total = 0
    fp_ns_total = 0
    fp_unl_total = 0
    duration_sec_total = 0.0

    n_gt_sspe = 0
    n_gt_art = 0
    n_gt_bg = 0
    n_gt_ns = 0
    n_art_triggered = 0
    n_bg_triggered = 0
    n_ns_triggered = 0

    event_cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    for rec in pat_rec["recordings"]:
        rec_dur = float(rec["duration_sec"])
        events_df: pd.DataFrame = rec["events_df"]
        sspe_df = events_df[events_df["label"] == 0].reset_index(drop=True)
        art_df = events_df[events_df["label"] == 1].reset_index(drop=True)
        bg_df = events_df[events_df["label"] == 2].reset_index(drop=True)
        ns_df = events_df[events_df["label"] == 3].reset_index(drop=True)

        n_gt_sspe += len(sspe_df)
        n_gt_art += len(art_df)
        n_gt_bg += len(bg_df)
        n_gt_ns += len(ns_df)

        sieve_pool = rec["sieve_records"]
        if span_mode == "annotated_active" and len(events_df) > 0:
            span_lo = max(0.0, float(events_df["onset"].min()) - tol_sec - 1.0)
            span_hi = min(rec_dur, float(events_df["end"].max()) + tol_sec + 1.0)
            eff_dur = max(span_hi - span_lo, 1.0)
            sieve_pool = [
                w for w in sieve_pool if span_lo <= float(w["true_burst_time"]) <= span_hi
            ]
        else:
            eff_dur = rec_dur

        duration_sec_total += eff_dur

        cands = [w for w in sieve_pool if float(w["conf"]) >= threshold]
        nms_events = deduplicate_and_compute_ibi(
            cands, refractory_sec=refractory_sec, stitch_sec=3.0
        )

        match = _match_predictions_to_events(
            nms_events, sspe_df, art_df, bg_df, tol_sec, non_sspe_df=ns_df
        )
        tp_total += match["tp"]
        fp_total += match["fp"]
        fn_total += match["fn"]
        fp_art_total += match["fp_in_artifact"]
        fp_bg_total += match["fp_in_background"]
        fp_ns_total += match["fp_in_non_sspe"]
        fp_unl_total += match["fp_unlabeled"]
        n_art_triggered += len(match["matched_art_indices"])
        n_bg_triggered += len(match["matched_bg_indices"])
        n_ns_triggered += len(match["matched_non_sspe_indices"])

        labeled_df: pd.DataFrame = rec["labeled_df"]
        evt_probs: np.ndarray = rec["evt_probs"]
        if evt_probs.shape[0] == len(labeled_df) and len(labeled_df) > 0:
            sspe_counter = 0
            art_counter = 0
            bg_counter = 0
            ns_counter = 0
            for row_idx in range(len(labeled_df)):
                true_lbl = int(labeled_df.iloc[row_idx]["label"])
                p_vec = evt_probs[row_idx]
                neg_classes = [1, 2, 3] if p_vec.shape[0] >= 4 else [1, 2]
                non_sspe_pred = max(neg_classes, key=lambda c: float(p_vec[c]))

                if true_lbl == 0:
                    pred_lbl = 0 if sspe_counter in match["matched_gt_indices"] else non_sspe_pred
                    sspe_counter += 1
                elif true_lbl == 1:
                    pred_lbl = 0 if art_counter in match["matched_art_indices"] else non_sspe_pred
                    art_counter += 1
                elif true_lbl == 2:
                    pred_lbl = 0 if bg_counter in match["matched_bg_indices"] else non_sspe_pred
                    bg_counter += 1
                else:
                    pred_lbl = 0 if ns_counter in match["matched_non_sspe_indices"] else non_sspe_pred
                    ns_counter += 1
                if true_lbl < n_classes and pred_lbl < n_classes:
                    event_cm[true_lbl, pred_lbl] += 1

    sens = float(tp_total / (tp_total + fn_total)) if (tp_total + fn_total) > 0 else float("nan")
    if (tp_total + fp_total) > 0:
        prec = float(tp_total / (tp_total + fp_total))
    else:
        prec = float("nan") if (tp_total + fn_total) == 0 else 0.0
    f1 = (
        float(2.0 * tp_total / (2.0 * tp_total + fp_total + fn_total))
        if (2 * tp_total + fp_total + fn_total) > 0
        else float("nan")
    )
    hours = duration_sec_total / 3600.0
    fpr_hr = float(fp_total / hours) if hours > 0.0 else float("nan")

    y_true = pat_rec["evt_y_true"]
    probs = pat_rec["evt_probs"]
    y_bin = (y_true == 0).astype(np.int64) if y_true.size > 0 else np.empty(0, dtype=np.int64)
    p_sspe = probs[:, 0] if probs.shape[0] > 0 else np.empty(0, dtype=np.float32)

    return {
        "patient_id": pat_rec["patient_id"],
        "n_recordings": len(pat_rec["recordings"]),
        "duration_sec": float(duration_sec_total),
        "duration_hours": float(hours),
        "n_gt_sspe": int(n_gt_sspe),
        "n_gt_artifact": int(n_gt_art),
        "n_gt_background": int(n_gt_bg),
        "n_gt_non_sspe": int(n_gt_ns),
        "n_art_triggered": int(n_art_triggered),
        "n_bg_triggered": int(n_bg_triggered),
        "n_non_sspe_triggered": int(n_ns_triggered),
        "tp": int(tp_total),
        "fp": int(fp_total),
        "fn": int(fn_total),
        "fp_in_artifact": int(fp_art_total),
        "fp_in_background": int(fp_bg_total),
        "fp_in_non_sspe": int(fp_ns_total),
        "fp_unlabeled": int(fp_unl_total),
        "sensitivity": sens,
        "precision": prec,
        "f1": f1,
        "fpr_per_hr": fpr_hr,
        "pr_auc": _safe_ap(y_bin, p_sspe),
        "roc_auc": _safe_auc(y_bin, p_sspe),
        "event_cm": event_cm,
    }


def compute_ece_adaptive(
    y_bin: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error using equal-mass (quantile) bins."""
    n = int(y_bin.size)
    if n == 0:
        return float("nan"), []
    eff_bins = max(1, min(int(n_bins), n))
    order = np.argsort(probs, kind="mergesort")
    chunks = np.array_split(order, eff_bins)

    ece = 0.0
    bin_rows: list[dict[str, Any]] = []
    for idx_chunk in chunks:
        if idx_chunk.size == 0:
            continue
        p_c = probs[idx_chunk]
        y_c = y_bin[idx_chunk]
        conf = float(np.mean(p_c))
        acc = float(np.mean(y_c))
        weight = float(idx_chunk.size) / float(n)
        ece += weight * abs(acc - conf)
        bin_rows.append(
            {
                "count": int(idx_chunk.size),
                "min_prob": float(np.min(p_c)),
                "max_prob": float(np.max(p_c)),
                "mean_conf": conf,
                "empirical_rate": acc,
                "abs_gap": abs(acc - conf),
            }
        )
    return float(ece), bin_rows


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit positive temperature scalar T* minimizing multiclass NLL on logits."""
    if logits.shape[0] == 0:
        return 1.0
    n_samples = logits.shape[0]
    row_idx = np.arange(n_samples)

    def _nll(temp: float) -> float:
        scaled = logits.astype(np.float64) / max(float(temp), 1e-4)
        lsm = log_softmax(scaled, axis=1)
        return float(-np.mean(lsm[row_idx, y_true]))

    res = minimize_scalar(_nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def compute_calibration_and_paz(
    y_true: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    paz_low: float = 0.40,
    paz_high: float = 0.60,
    n_bins: int = 15,
) -> dict[str, Any]:
    """
    Compute ECE (15 equal-mass bins), Brier Score, NLL, fitted Temperature Scaling T*,
    and PAZ Selective Risk-Coverage (AURC + error rate in [0.40, 0.60) vs >= 0.60).
    """
    n = int(y_true.size)
    if n == 0:
        return {
            "n_samples": 0,
            "ece": float("nan"),
            "ece_bins": [],
            "brier_score": float("nan"),
            "brier_multiclass": float("nan"),
            "nll_multiclass": float("nan"),
            "nll_binary": float("nan"),
            "fitted_temperature": 1.0,
            "ece_calibrated": float("nan"),
            "ece_bins_calibrated": [],
            "brier_calibrated": float("nan"),
            "nll_calibrated": float("nan"),
            "aurc": float("nan"),
            "aurc_binary": float("nan"),
            "risk_coverage_curve": {"coverage": [], "risk": []},
            "paz": {},
        }

    y_bin = (y_true == 0).astype(np.float64)
    p_sspe = probs[:, 0].astype(np.float64)
    row_idx = np.arange(n)

    ece_raw, ece_bins_raw = compute_ece_adaptive(y_bin, p_sspe, n_bins=n_bins)
    brier_sspe = float(np.mean((p_sspe - y_bin) ** 2))
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[row_idx, y_true] = 1.0
    brier_multi = float(np.mean(np.sum((probs.astype(np.float64) - one_hot) ** 2, axis=1)))

    lsm_raw = log_softmax(logits.astype(np.float64), axis=1)
    nll_multi = float(-np.mean(lsm_raw[row_idx, y_true]))
    p_clip = np.clip(p_sspe, 1e-7, 1.0 - 1e-7)
    nll_bin = float(-np.mean(y_bin * np.log(p_clip) + (1.0 - y_bin) * np.log(1.0 - p_clip)))

    t_star = fit_temperature_scaling(logits, y_true)
    probs_cal = softmax_np(logits, temperature=t_star).astype(np.float64)
    p_sspe_cal = probs_cal[:, 0]
    ece_cal, ece_bins_cal = compute_ece_adaptive(y_bin, p_sspe_cal, n_bins=n_bins)
    brier_cal = float(np.mean((p_sspe_cal - y_bin) ** 2))
    lsm_cal = log_softmax(logits.astype(np.float64) / t_star, axis=1)
    nll_cal = float(-np.mean(lsm_cal[row_idx, y_true]))

    max_conf = np.max(probs, axis=1)
    pred_cls = np.argmax(probs, axis=1)
    err_multi = (pred_cls != y_true).astype(np.float64)
    order_m = np.argsort(-max_conf, kind="mergesort")
    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks_m = np.cumsum(err_multi[order_m]) / ranks
    coverages = ranks / float(n)
    aurc_multi = float(np.mean(risks_m))

    bin_conf = np.maximum(p_sspe, 1.0 - p_sspe)
    err_bin = ((p_sspe >= threshold).astype(np.int64) != y_bin.astype(np.int64)).astype(np.float64)
    order_b = np.argsort(-bin_conf, kind="mergesort")
    risks_b = np.cumsum(err_bin[order_b]) / ranks
    aurc_bin = float(np.mean(risks_b))

    paz_mask = (p_sspe >= paz_low) & (p_sspe < paz_high)
    conf_mask = p_sspe >= paz_high
    low_mask = p_sspe < paz_low

    def _zone_stats(mask: np.ndarray, is_positive_call: bool) -> dict[str, Any]:
        cnt = int(np.sum(mask))
        frac = float(cnt / n)
        if cnt == 0:
            return {
                "count": 0,
                "fraction": 0.0,
                "error_rate": float("nan"),
                "multiclass_error_rate": float("nan"),
            }
        det_err = float(np.mean(y_bin[mask] == 0.0)) if is_positive_call else float(np.mean(y_bin[mask] == 1.0))
        mc_err = float(np.mean(err_multi[mask]))
        return {
            "count": cnt,
            "fraction": frac,
            "error_rate": det_err,
            "multiclass_error_rate": mc_err,
        }

    return {
        "n_samples": n,
        "ece": ece_raw,
        "ece_bins": ece_bins_raw,
        "brier_score": brier_sspe,
        "brier_multiclass": brier_multi,
        "nll_multiclass": nll_multi,
        "nll_binary": nll_bin,
        "fitted_temperature": t_star,
        "ece_calibrated": ece_cal,
        "ece_bins_calibrated": ece_bins_cal,
        "brier_calibrated": brier_cal,
        "nll_calibrated": nll_cal,
        "aurc": aurc_multi,
        "aurc_binary": aurc_bin,
        "risk_coverage_curve": {
            "coverage": coverages.tolist(),
            "risk": risks_m.tolist(),
        },
        "paz": {
            "paz_range": [float(paz_low), float(paz_high)],
            "paz_zone": _zone_stats(paz_mask, is_positive_call=True),
            "confident_zone": _zone_stats(conf_mask, is_positive_call=True),
            "below_threshold_zone": _zone_stats(low_mask, is_positive_call=False),
        },
    }


def _bootstrap_patient_cis(
    patient_records: Sequence[Mapping[str, Any]],
    patient_metrics: Sequence[Mapping[str, Any]],
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Compute patient-clustered bootstrap 95% CIs."""
    k_pat = len(patient_metrics)
    keys = (
        "macro_sensitivity",
        "macro_precision",
        "macro_f1",
        "macro_pr_auc",
        "macro_roc_auc",
        "pooled_pr_auc",
        "pooled_roc_auc",
        "fpr_per_hr",
    )
    if k_pat == 0:
        return {k: {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")} for k in keys}

    rng = np.random.default_rng(seed)
    boot_vals: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(max(1, int(n_boot))):
        idxs = rng.integers(0, k_pat, size=k_pat) if k_pat > 1 else np.zeros(1, dtype=np.int64)
        sampled_pm = [patient_metrics[int(i)] for i in idxs]
        sampled_pr = [patient_records[int(i)] for i in idxs]

        def _nanmean(field: str) -> float:
            vals = [m[field] for m in sampled_pm if not math.isnan(float(m[field]))]
            return float(np.mean(vals)) if vals else float("nan")

        boot_vals["macro_sensitivity"].append(_nanmean("sensitivity"))
        boot_vals["macro_precision"].append(_nanmean("precision"))
        boot_vals["macro_f1"].append(_nanmean("f1"))
        boot_vals["macro_pr_auc"].append(_nanmean("pr_auc"))
        boot_vals["macro_roc_auc"].append(_nanmean("roc_auc"))

        total_fp = sum(int(m["fp"]) for m in sampled_pm)
        total_hr = sum(float(m["duration_hours"]) for m in sampled_pm)
        boot_vals["fpr_per_hr"].append(float(total_fp / total_hr) if total_hr > 0.0 else float("nan"))

        y_pool = np.concatenate([r["evt_y_true"] for r in sampled_pr if r["evt_y_true"].size > 0], axis=0)
        p_pool = np.concatenate([r["evt_probs"] for r in sampled_pr if r["evt_probs"].shape[0] > 0], axis=0)
        if y_pool.size > 0:
            yb = (y_pool == 0).astype(np.int64)
            ps = p_pool[:, 0]
            boot_vals["pooled_pr_auc"].append(_safe_ap(yb, ps))
            boot_vals["pooled_roc_auc"].append(_safe_auc(yb, ps))
        else:
            boot_vals["pooled_pr_auc"].append(float("nan"))
            boot_vals["pooled_roc_auc"].append(float("nan"))

    summary: dict[str, dict[str, float]] = {}
    for k, arr_list in boot_vals.items():
        clean = np.asarray([v for v in arr_list if not math.isnan(v)], dtype=np.float64)
        if clean.size == 0:
            summary[k] = {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
        else:
            summary[k] = {
                "mean": float(np.mean(clean)),
                "ci_low": float(np.percentile(clean, 2.5)),
                "ci_high": float(np.percentile(clean, 97.5)),
            }
    return summary


def _compute_threshold_sweep(
    patient_records: Sequence[Mapping[str, Any]],
    tol_sec: float,
    refractory_sec: float,
    thresholds: Sequence[float] = SWEEP_THRESHOLDS,
    span_mode: str = "full",
) -> list[dict[str, Any]]:
    """Sweep confidence thresholds `[0.2..0.9]` for Sensitivity vs FPR/hr operating curve."""
    rows: list[dict[str, Any]] = []
    for tau in thresholds:
        p_metrics = [
            _compute_patient_metrics(
                pr,
                threshold=float(tau),
                tol_sec=tol_sec,
                refractory_sec=refractory_sec,
                span_mode=span_mode,
            )
            for pr in patient_records
        ]
        tp = sum(m["tp"] for m in p_metrics)
        fp = sum(m["fp"] for m in p_metrics)
        fn = sum(m["fn"] for m in p_metrics)
        total_hr = sum(m["duration_hours"] for m in p_metrics)

        sens_vals = [m["sensitivity"] for m in p_metrics if not math.isnan(m["sensitivity"])]
        prec_vals = [m["precision"] for m in p_metrics if not math.isnan(m["precision"])]
        f1_vals = [m["f1"] for m in p_metrics if not math.isnan(m["f1"])]

        micro_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
        micro_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
        micro_f1 = (
            float(2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
        )
        rows.append(
            {
                "threshold": float(tau),
                "macro_sensitivity": float(np.mean(sens_vals)) if sens_vals else float("nan"),
                "macro_precision": float(np.mean(prec_vals)) if prec_vals else float("nan"),
                "macro_f1": float(np.mean(f1_vals)) if f1_vals else float("nan"),
                "micro_sensitivity": micro_sens,
                "micro_precision": micro_prec,
                "micro_f1": micro_f1,
                "fpr_per_hr": float(fp / total_hr) if total_hr > 0.0 else float("nan"),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
            }
        )
    return rows


def _summarize_event_span(
    patient_records: Sequence[Mapping[str, Any]],
    threshold: float,
    tol_sec: float,
    refractory_sec: float,
    span_mode: str,
    n_classes: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute aggregated event-level metrics, CIs, and threshold sweep for one span mode."""
    patient_metrics = [
        _compute_patient_metrics(
            pr,
            threshold=threshold,
            tol_sec=tol_sec,
            refractory_sec=refractory_sec,
            span_mode=span_mode,
        )
        for pr in patient_records
    ]

    def _macro_mean(field: str) -> float:
        vals = [float(m[field]) for m in patient_metrics if not math.isnan(float(m[field]))]
        return float(np.mean(vals)) if vals else float("nan")

    total_tp = sum(m["tp"] for m in patient_metrics)
    total_fp = sum(m["fp"] for m in patient_metrics)
    total_fn = sum(m["fn"] for m in patient_metrics)
    total_fp_art = sum(m["fp_in_artifact"] for m in patient_metrics)
    total_fp_bg = sum(m["fp_in_background"] for m in patient_metrics)
    total_fp_ns = sum(m["fp_in_non_sspe"] for m in patient_metrics)
    total_fp_unl = sum(m["fp_unlabeled"] for m in patient_metrics)
    total_hours = sum(m["duration_hours"] for m in patient_metrics)

    n_gt_art = sum(m["n_gt_artifact"] for m in patient_metrics)
    n_gt_bg = sum(m["n_gt_background"] for m in patient_metrics)
    n_gt_ns = sum(m["n_gt_non_sspe"] for m in patient_metrics)
    n_art_trig = sum(m["n_art_triggered"] for m in patient_metrics)
    n_bg_trig = sum(m["n_bg_triggered"] for m in patient_metrics)
    n_ns_trig = sum(m["n_non_sspe_triggered"] for m in patient_metrics)

    event_cm = sum((m["event_cm"] for m in patient_metrics), np.zeros((n_classes, n_classes), dtype=np.int64))
    ev_art_spec = float(1.0 - (n_art_trig / n_gt_art)) if n_gt_art > 0 else float("nan")
    ev_bg_spec = float(1.0 - (n_bg_trig / n_gt_bg)) if n_gt_bg > 0 else float("nan")
    ev_ns_spec = float(1.0 - (n_ns_trig / n_gt_ns)) if n_gt_ns > 0 else float("nan")
    neg_gt_total = n_gt_art + n_gt_bg + n_gt_ns
    neg_trig_total = n_art_trig + n_bg_trig + n_ns_trig
    ev_neg_spec = float(1.0 - (neg_trig_total / neg_gt_total)) if neg_gt_total > 0 else float("nan")

    bootstrap_cis = _bootstrap_patient_cis(
        patient_records=patient_records,
        patient_metrics=patient_metrics,
        n_boot=n_boot,
        seed=seed,
    )
    sweep_rows = _compute_threshold_sweep(
        patient_records=patient_records,
        tol_sec=tol_sec,
        refractory_sec=refractory_sec,
        span_mode=span_mode,
    )

    return {
        "span_mode": span_mode,
        "total_hours": float(total_hours),
        "patient_metrics": patient_metrics,
        "event_metrics": {
            "macro_sensitivity": _macro_mean("sensitivity"),
            "macro_precision": _macro_mean("precision"),
            "macro_f1": _macro_mean("f1"),
            "micro_sensitivity": float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else float("nan"),
            "micro_precision": float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else float("nan"),
            "micro_f1": (
                float(2.0 * total_tp / (2.0 * total_tp + total_fp + total_fn))
                if (2 * total_tp + total_fp + total_fn) > 0
                else float("nan")
            ),
            "fpr_per_hr": float(total_fp / total_hours) if total_hours > 0.0 else float("nan"),
            "macro_fpr_per_hr": _macro_mean("fpr_per_hr"),
            "tp": int(total_tp),
            "fp": int(total_fp),
            "fn": int(total_fn),
            "fp_in_artifact": int(total_fp_art),
            "fp_in_background": int(total_fp_bg),
            "fp_in_non_sspe": int(total_fp_ns),
            "fp_unlabeled": int(total_fp_unl),
            "artifact_specificity": ev_art_spec,
            "background_specificity": ev_bg_spec,
            "non_sspe_specificity": ev_ns_spec,
            "negative_specificity": ev_neg_spec,
        },
        "event_cm": event_cm,
        "bootstrap_95ci": bootstrap_cis,
        "threshold_sweep": sweep_rows,
    }


def _save_diagnostic_plots(
    out_dir: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    cal_report: Mapping[str, Any],
    sweep_rows: Sequence[Mapping[str, Any]],
) -> str | None:
    """Save 2x2 publication-grade Reliability, PR, Sweep, and PAZ Risk-Coverage PNG."""
    if y_true.size == 0:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)

    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    bins_raw = cal_report.get("ece_bins") or []
    bins_cal = cal_report.get("ece_bins_calibrated") or []
    if bins_raw:
        ax.plot(
            [b["mean_conf"] for b in bins_raw],
            [b["empirical_rate"] for b in bins_raw],
            "o-",
            lw=2,
            label=f"Deployed (ECE={cal_report['ece']:.3f})",
        )
    if bins_cal:
        ax.plot(
            [b["mean_conf"] for b in bins_cal],
            [b["empirical_rate"] for b in bins_cal],
            "s--",
            lw=1.8,
            label=f"Post-T*={cal_report['fitted_temperature']:.2f} (ECE={cal_report['ece_calibrated']:.3f})",
        )
    ax.set_title("Reliability Diagram (SSPE vs Non-SSPE)")
    ax.set_xlabel("Predicted SSPE Probability")
    ax.set_ylabel("Empirical SSPE Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    y_bin = (y_true == 0).astype(np.int64)
    p_sspe = probs[:, 0]
    if np.unique(y_bin).size >= 2:
        prec_c, rec_c, _ = precision_recall_curve(y_bin, p_sspe)
        ap_val = average_precision_score(y_bin, p_sspe)
        ax.plot(rec_c, prec_c, lw=2, color="#1f77b4", label=f"AUPRC = {ap_val:.3f}")
    ax.set_title("Precision-Recall Curve (Labeled Windows)")
    ax.set_xlabel("Recall / Sensitivity")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    if sweep_rows:
        fprs = [r["fpr_per_hr"] for r in sweep_rows]
        sens = [r["micro_sensitivity"] for r in sweep_rows]
        taus = [r["threshold"] for r in sweep_rows]
        ax.plot(fprs, sens, "o-", lw=2, color="#d9534f")
        for x_v, y_v, t_v in zip(fprs, sens, taus):
            if not (math.isnan(x_v) or math.isnan(y_v)):
                ax.annotate(f"{t_v:.1f}", (x_v, y_v), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_title("Event Sensitivity vs. Recording FPR/hr Sweep")
    ax.set_xlabel("False Positives per Hour (FPR/hr)")
    ax.set_ylabel("Event Sensitivity")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    rc = cal_report.get("risk_coverage_curve") or {}
    cov = rc.get("coverage") or []
    rsk = rc.get("risk") or []
    if cov and rsk:
        ax.plot(cov, rsk, lw=2, color="#2ca02c", label=f"AURC = {cal_report['aurc']:.3f}")
    ax.set_title("Selective Risk-Coverage Curve (PAZ Analysis)")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (Error Rate)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "eval_diagnostics.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None or math.isnan(float(val)):
        return "N/A"
    return f"{float(val):.{digits}f}"


def _fmt_ci(ci_dict: Mapping[str, Any], point: float | None = None, digits: int = 4) -> str:
    val = point if point is not None else ci_dict.get("mean")
    lo = ci_dict.get("ci_low")
    hi = ci_dict.get("ci_high")
    if val is None or math.isnan(float(val)):
        return "N/A"
    if lo is None or hi is None or math.isnan(float(lo)) or math.isnan(float(hi)):
        return f"{float(val):.{digits}f}"
    return f"{float(val):.{digits}f} [{float(lo):.{digits}f}, {float(hi):.{digits}f}]"


def _print_clinical_report(report: Mapping[str, Any]) -> None:
    """Print a crisp neurologist-grade clinical & calibration report to stdout."""
    cfg = report["config"]
    cohort = report["cohort_summary"]
    ev = report["event_metrics"]
    win = report["window_metrics"]
    cal = report["calibration"]
    paz = cal.get("paz") or {}
    cis = report["bootstrap_95ci"]
    labels = report["confusion_labels"]
    n_cls = len(labels)

    print("\n" + "=" * 82)
    print(f"  SSPE TRANSFORMER — CLINICAL EVALUATION & CALIBRATION REPORT ({n_cls}-CLASS)")
    print("=" * 82)
    print(
        f"Split: {cfg['split']} (fold={cfg['fold']}) | Span: {cfg['eval_span']} | "
        f"Backend: {cfg['backend']} | Weights: {os.path.basename(cfg['weights'])} ({cfg['checkpoint_schema']})"
    )
    print(
        f"Patients: {cohort['n_patients']} | Recordings: {cohort['n_recordings']} | "
        f"Full EEG: {cohort['total_hours']:.2f} hr | Threshold: {cfg['threshold']:.2f} | "
        f"Tol: +/-{cfg['tol_sec']:.2f}s"
    )
    print(
        f"GT Events (Post-QC): SSPE={cohort['n_gt_sspe']}, ART={cohort['n_gt_artifact']}, "
        f"BG={cohort['n_gt_background']}, NON_SSPE={cohort['n_gt_non_sspe']}"
    )

    print(f"\n--- 1. Event-Level Clinical Detection (Primary Span: {cfg['primary_span']}) ---")
    print(f"  Sensitivity (Macro):   {_fmt_ci(cis['macro_sensitivity'], ev['macro_sensitivity'])}")
    print(f"  Precision   (Macro):   {_fmt_ci(cis['macro_precision'], ev['macro_precision'])}")
    print(f"  F1-Score    (Macro):   {_fmt_ci(cis['macro_f1'], ev['macro_f1'])}")
    print(f"  Sensitivity (Micro):   {_fmt(ev['micro_sensitivity'])} | Precision (Micro): {_fmt(ev['micro_precision'])} | F1 (Micro): {_fmt(ev['micro_f1'])}")
    print(f"  Recording FPR / hr:    {_fmt_ci(cis['fpr_per_hr'], ev['fpr_per_hr'], digits=3)}")
    print(
        f"  Pooled Counts (Micro): TP={ev['tp']} | FP={ev['fp']} "
        f"(Art={ev['fp_in_artifact']}, Bg={ev['fp_in_background']}, NonSSPE={ev['fp_in_non_sspe']}, Unl={ev['fp_unlabeled']}) | "
        f"FN={ev['fn']}"
    )
    print(
        f"  Event Specificity:     Artifact={_fmt(ev['artifact_specificity'])} | "
        f"Background={_fmt(ev['background_specificity'])} | "
        f"NonSSPE={_fmt(ev['non_sspe_specificity'])} | Combined Neg={_fmt(ev['negative_specificity'])}"
    )

    if report.get("active_span_summary"):
        act = report["active_span_summary"]
        a_ev = act["event_metrics"]
        print(f"\n--- 1b. Active Human-Annotated Span Metrics (Span={act['total_hours']*60.0:.2f} min) ---")
        print(
            f"  Active Macro -> Sens={_fmt(a_ev['macro_sensitivity'])} | "
            f"Prec={_fmt(a_ev['macro_precision'])} | F1={_fmt(a_ev['macro_f1'])} | "
            f"FPR/hr={_fmt(a_ev['fpr_per_hr'], 2)}"
        )
        print(
            f"  Active Micro -> Sens={_fmt(a_ev['micro_sensitivity'])} | "
            f"Prec={_fmt(a_ev['micro_precision'])} | F1={_fmt(a_ev['micro_f1'])} | "
            f"TP={a_ev['tp']} FP={a_ev['fp']} FN={a_ev['fn']}"
        )

    print("\n--- 2. Window-Level Discrimination & Calibration ---")
    print(f"  PR-AUC  (Pat-Macro):   {_fmt_ci(cis['macro_pr_auc'], win['macro_pr_auc'])}")
    print(f"  ROC-AUC (Pat-Macro):   {_fmt_ci(cis['macro_roc_auc'], win['macro_roc_auc'])}")
    print(f"  PR-AUC  (Pooled):      {_fmt_ci(cis['pooled_pr_auc'], win['pooled_pr_auc'])}")
    print(f"  ROC-AUC (Pooled):      {_fmt_ci(cis['pooled_roc_auc'], win['pooled_roc_auc'])}")
    print(
        f"  Median TP P(SSPE):     {_fmt(win['median_tp_sspe_prob'])} | "
        f"Mean TP P(SSPE): {_fmt(win['mean_tp_sspe_prob'])}"
    )
    print(
        f"  Win Specificity:       Artifact={_fmt(win['artifact_specificity'])} | "
        f"Background={_fmt(win['background_specificity'])} | "
        f"NonSSPE={_fmt(win['non_sspe_specificity'])} | Combined Neg={_fmt(win['negative_specificity'])}"
    )
    print(
        f"  ECE (15-bin adaptive): {_fmt(cal['ece'])} -> {_fmt(cal['ece_calibrated'])} "
        f"(post-eval T*={_fmt(cal['fitted_temperature'], 3)})"
    )
    print(
        f"  Brier Score (SSPE):    {_fmt(cal['brier_score'])} -> {_fmt(cal['brier_calibrated'])} "
        f"| Multiclass Brier={_fmt(cal['brier_multiclass'])}"
    )
    print(
        f"  NLL (Multiclass):      {_fmt(cal['nll_multiclass'])} -> {_fmt(cal['nll_calibrated'])} "
        f"| Binary NLL={_fmt(cal['nll_binary'])}"
    )

    print("\n--- 3. PAZ Selective Risk-Coverage Diagnostics ---")
    paz_z = paz.get("paz_zone") or {}
    conf_z = paz.get("confident_zone") or {}
    low_z = paz.get("below_threshold_zone") or {}
    print(f"  AURC ({n_cls}-class):        {_fmt(cal['aurc'])} | AURC (Binary): {_fmt(cal['aurc_binary'])}")
    print(
        f"  PAZ [0.40, 0.60):      n={paz_z.get('count', 0)} ({_fmt(paz_z.get('fraction'), 3)}) | "
        f"Det Error={_fmt(paz_z.get('error_rate'))} | {n_cls}-Class Err={_fmt(paz_z.get('multiclass_error_rate'))}"
    )
    print(
        f"  Confident >= 0.60:     n={conf_z.get('count', 0)} ({_fmt(conf_z.get('fraction'), 3)}) | "
        f"Det Error={_fmt(conf_z.get('error_rate'))} | {n_cls}-Class Err={_fmt(conf_z.get('multiclass_error_rate'))}"
    )
    print(
        f"  Below < 0.40:          n={low_z.get('count', 0)} ({_fmt(low_z.get('fraction'), 3)}) | "
        f"Omission ={_fmt(low_z.get('error_rate'))} | {n_cls}-Class Err={_fmt(low_z.get('multiclass_error_rate'))}"
    )

    if report["has_negative_intervals"]:
        cm_keys = [
            (f"Window-Level {n_cls}x{n_cls} Confusion Matrix", "window_confusion_matrix"),
            (f"Event-Level  {n_cls}x{n_cls} Confusion Matrix", "event_confusion_matrix"),
        ]
        for title, cm_key in cm_keys:
            cm = report[cm_key]
            print(f"\n--- 4. {title} ---")
            hdr = "  " + f"{'':>14s} | " + " | ".join(f"{'Pred ' + lbl[:7]:>12s}" for lbl in labels)
            print(hdr)
            print("  " + "-" * (len(hdr) - 2))
            for idx, name in enumerate(labels):
                row = cm[idx]
                cells = " | ".join(f"{row[j]:>12d}" for j in range(n_cls))
                print(f"  {name:>14s} | {cells}")

    print("\n--- 5. Threshold Operating Sweep (Sensitivity vs FPR/hr) ---")
    print(f"  {'Tau':>5s} | {'Sens(Mac)':>9s} | {'Prec(Mac)':>9s} | {'F1(Mac)':>8s} | {'Sens(Mic)':>9s} | {'FPR/hr':>8s} | {'TP/FP/FN':>13s}")
    print("  " + "-" * 74)
    for r in report["threshold_sweep"]:
        tpfpfn = f"{r['tp']}/{r['fp']}/{r['fn']}"
        print(
            f"  {r['threshold']:>5.2f} | {_fmt(r['macro_sensitivity'], 3):>9s} | "
            f"{_fmt(r['macro_precision'], 3):>9s} | {_fmt(r['macro_f1'], 3):>8s} | "
            f"{_fmt(r['micro_sensitivity'], 3):>9s} | {_fmt(r['fpr_per_hr'], 2):>8s} | {tpfpfn:>13s}"
        )
    print("=" * 82 + "\n")


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end clinical evaluation and return the full structured report."""
    set_seed(int(args.seed))
    logger = configure_logging(level=args.log_level, name="sspe_eval")

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Checkpoint file not found: '{args.weights}'")

    load_dev = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    model, ckpt_meta = load_checkpoint(args.weights, device=load_dev, for_inference=True)
    sig_cfg = _build_signal_config_from_meta(ckpt_meta)
    calib_meta = dict(ckpt_meta.get("calibration") or {})
    n_classes = int(model.config.num_clinical_classes)
    cond_dim = int(model.config.cond_dim)
    class_labels = list(CLASS_NAMES_4 if n_classes >= 4 else CLASS_NAMES_3)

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
    logger.info(
        "Loaded checkpoint '%s' (%s, classes=%d, cond_dim=%d, norm=%s, T=%.3f) on backend=%s.",
        args.weights,
        ckpt_meta.get("schema_version"),
        n_classes,
        cond_dim,
        model.config.norm_mode,
        temperature,
        engine.backend_name,
    )

    edf_files, _ = _select_eval_edfs(
        data_dir=args.data_dir,
        manifest_path=args.manifest,
        split=args.split,
        fold=int(args.fold),
        logger=logger,
    )

    t0 = time.perf_counter()
    patient_buckets: dict[str, dict[str, Any]] = {}
    skipped_recordings: list[dict[str, str]] = []
    n_recordings_ok = 0

    for edf_path in edf_files:
        stem = os.path.splitext(edf_path)[0]
        tsv_path = f"{stem}_events.tsv"
        rec_name = os.path.basename(edf_path)

        try:
            events_df = parse_bids_events(tsv_path)
            data_uv, rec_meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
        except Exception as exc:
            logger.warning("Failed to load '%s': %s", rec_name, exc)
            skipped_recordings.append({"recording": rec_name, "reason": str(exc)})
            continue

        if data_uv.shape[1] < sig_cfg.window_samples:
            skipped_recordings.append({"recording": rec_name, "reason": "too_short"})
            del data_uv
            gc.collect()
            continue

        n_recordings_ok += 1
        patient_id = str(rec_meta["patient_id"])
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
            tta=not bool(args.no_tta),
            cond_dim=cond_dim,
            context_summaries=ctx_summaries,
        )

        if patient_id not in patient_buckets:
            patient_buckets[patient_id] = {
                "patient_id": patient_id,
                "recordings": [],
                "evt_y_true_list": [],
                "evt_probs_list": [],
                "evt_logits_list": [],
            }

        bucket = patient_buckets[patient_id]
        bucket["recordings"].append(
            {
                "recording_id": rec_meta["recording_id"],
                "duration_sec": float(rec_meta["duration_sec"]),
                "events_df": events_df,
                "sieve_records": win_eval["sieve_records"],
                "labeled_df": win_eval["labeled_df"],
                "evt_probs": win_eval["evt_probs"],
                "n_sieve_windows": win_eval["n_sieve_windows"],
            }
        )
        if win_eval["evt_y_true"].size > 0:
            bucket["evt_y_true_list"].append(win_eval["evt_y_true"])
            bucket["evt_probs_list"].append(win_eval["evt_probs"])
            bucket["evt_logits_list"].append(win_eval["evt_logits"])

        logger.info(
            "Evaluated %s (pat=%s, dur=%.1fs, SSPE=%d, ART=%d, BG=%d, NonSSPE=%d, sieve=%d)",
            rec_name,
            patient_id,
            float(rec_meta["duration_sec"]),
            int((events_df["label"] == 0).sum()),
            int((events_df["label"] == 1).sum()),
            int((events_df["label"] == 2).sum()),
            int((events_df["label"] == 3).sum()),
            win_eval["n_sieve_windows"],
        )

        del data_uv, cwt_summaries, ctx_summaries, win_eval
        gc.collect()

    if n_recordings_ok == 0:
        raise RuntimeError("No valid recordings passed channel QC for evaluation.")

    patient_records: list[dict[str, Any]] = []
    for pid in sorted(patient_buckets.keys()):
        b = patient_buckets[pid]
        y_t = np.concatenate(b["evt_y_true_list"], axis=0) if b["evt_y_true_list"] else np.empty(0, dtype=np.int64)
        pr_t = np.concatenate(b["evt_probs_list"], axis=0) if b["evt_probs_list"] else np.empty((0, n_classes), dtype=np.float32)
        lg_t = np.concatenate(b["evt_logits_list"], axis=0) if b["evt_logits_list"] else np.empty((0, n_classes), dtype=np.float32)
        patient_records.append(
            {
                "patient_id": pid,
                "recordings": b["recordings"],
                "evt_y_true": y_t,
                "evt_probs": pr_t,
                "evt_logits": lg_t,
            }
        )

    tol_sec = float(args.tol_sec)
    refractory_sec = float(inf_cfg.nms_refractory_sec)

    primary_span = "annotated_active" if args.eval_span == "annotated_active" else "full"
    primary_summary = _summarize_event_span(
        patient_records=patient_records,
        threshold=threshold,
        tol_sec=tol_sec,
        refractory_sec=refractory_sec,
        span_mode=primary_span,
        n_classes=n_classes,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )

    active_summary: dict[str, Any] | None = None
    if args.eval_span == "both":
        active_summary = _summarize_event_span(
            patient_records=patient_records,
            threshold=threshold,
            tol_sec=tol_sec,
            refractory_sec=refractory_sec,
            span_mode="annotated_active",
            n_classes=n_classes,
            n_boot=int(args.n_boot),
            seed=int(args.seed),
        )

    patient_metrics = primary_summary["patient_metrics"]
    n_gt_sspe = sum(m["n_gt_sspe"] for m in patient_metrics)
    n_gt_art = sum(m["n_gt_artifact"] for m in patient_metrics)
    n_gt_bg = sum(m["n_gt_background"] for m in patient_metrics)
    n_gt_ns = sum(m["n_gt_non_sspe"] for m in patient_metrics)

    y_all = (
        np.concatenate([r["evt_y_true"] for r in patient_records if r["evt_y_true"].size > 0], axis=0)
        if any(r["evt_y_true"].size > 0 for r in patient_records)
        else np.empty(0, dtype=np.int64)
    )
    probs_all = (
        np.concatenate([r["evt_probs"] for r in patient_records if r["evt_probs"].shape[0] > 0], axis=0)
        if any(r["evt_probs"].shape[0] > 0 for r in patient_records)
        else np.empty((0, n_classes), dtype=np.float32)
    )
    logits_all = (
        np.concatenate([r["evt_logits"] for r in patient_records if r["evt_logits"].shape[0] > 0], axis=0)
        if any(r["evt_logits"].shape[0] > 0 for r in patient_records)
        else np.empty((0, n_classes), dtype=np.float32)
    )

    has_negative_intervals = bool((n_gt_art + n_gt_bg + n_gt_ns) > 0)
    if y_all.size > 0:
        y_bin_all = (y_all == 0).astype(np.int64)
        p_sspe_all = probs_all[:, 0]
        pooled_pr_auc = _safe_ap(y_bin_all, p_sspe_all)
        pooled_roc_auc = _safe_auc(y_bin_all, p_sspe_all)
        win_cm = confusion_matrix(y_all, np.argmax(probs_all, axis=1), labels=list(range(n_classes)))

        sspe_mask = y_all == 0
        art_mask = y_all == 1
        bg_mask = y_all == 2
        ns_mask = y_all == 3
        neg_mask = y_all != 0
        med_tp_prob = float(np.median(p_sspe_all[sspe_mask])) if np.any(sspe_mask) else float("nan")
        mean_tp_prob = float(np.mean(p_sspe_all[sspe_mask])) if np.any(sspe_mask) else float("nan")
        win_art_spec = float(np.mean(p_sspe_all[art_mask] < threshold)) if np.any(art_mask) else float("nan")
        win_bg_spec = float(np.mean(p_sspe_all[bg_mask] < threshold)) if np.any(bg_mask) else float("nan")
        win_ns_spec = float(np.mean(p_sspe_all[ns_mask] < threshold)) if np.any(ns_mask) else float("nan")
        win_neg_spec = float(np.mean(p_sspe_all[neg_mask] < threshold)) if np.any(neg_mask) else float("nan")
    else:
        pooled_pr_auc = float("nan")
        pooled_roc_auc = float("nan")
        win_cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        med_tp_prob = float("nan")
        mean_tp_prob = float("nan")
        win_art_spec = float("nan")
        win_bg_spec = float("nan")
        win_ns_spec = float("nan")
        win_neg_spec = float("nan")

    calibration = compute_calibration_and_paz(
        y_true=y_all,
        logits=logits_all,
        probs=probs_all,
        threshold=threshold,
        paz_low=float(inf_cfg.paz_low),
        paz_high=float(inf_cfg.paz_high),
        n_bins=15,
    )

    plot_path: str | None = None
    if args.out_dir:
        plot_path = _save_diagnostic_plots(
            out_dir=args.out_dir,
            y_true=y_all,
            probs=probs_all,
            cal_report=calibration,
            sweep_rows=primary_summary["threshold_sweep"],
        )

    elapsed_sec = time.perf_counter() - t0
    per_patient_clean = [{k: v for k, v in m.items() if k != "event_cm"} for m in patient_metrics]

    def _macro_mean(field: str) -> float:
        vals = [float(m[field]) for m in patient_metrics if not math.isnan(float(m[field]))]
        return float(np.mean(vals)) if vals else float("nan")

    report: dict[str, Any] = {
        "config": {
            "data_dir": os.path.abspath(args.data_dir),
            "manifest": os.path.abspath(args.manifest) if args.split != "all" else args.manifest,
            "split": args.split,
            "fold": int(args.fold),
            "eval_span": args.eval_span,
            "primary_span": primary_span,
            "weights": os.path.abspath(args.weights),
            "checkpoint_schema": ckpt_meta.get("schema_version"),
            "num_clinical_classes": n_classes,
            "cond_dim": cond_dim,
            "backend": engine.backend_name,
            "threshold": threshold,
            "checkpoint_temperature": temperature,
            "tol_sec": tol_sec,
            "nms_refractory_sec": refractory_sec,
            "amp_threshold_uv": float(args.amp_threshold_uv),
            "tta": not bool(args.no_tta),
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
            "elapsed_sec": float(elapsed_sec),
        },
        "cohort_summary": {
            "n_patients": len(patient_records),
            "n_recordings": n_recordings_ok,
            "n_skipped_recordings": len(skipped_recordings),
            "skipped_recordings": skipped_recordings,
            "total_hours": float(primary_summary["total_hours"]),
            "n_gt_sspe": int(n_gt_sspe),
            "n_gt_artifact": int(n_gt_art),
            "n_gt_background": int(n_gt_bg),
            "n_gt_non_sspe": int(n_gt_ns),
        },
        "has_negative_intervals": has_negative_intervals,
        "event_metrics": primary_summary["event_metrics"],
        "active_span_summary": (
            {
                "total_hours": active_summary["total_hours"],
                "event_metrics": active_summary["event_metrics"],
                "event_confusion_matrix": active_summary["event_cm"].tolist(),
                "threshold_sweep": active_summary["threshold_sweep"],
            }
            if active_summary is not None
            else None
        ),
        "window_metrics": {
            "n_labeled_windows": int(y_all.size),
            "macro_pr_auc": _macro_mean("pr_auc"),
            "macro_roc_auc": _macro_mean("roc_auc"),
            "pooled_pr_auc": pooled_pr_auc,
            "pooled_roc_auc": pooled_roc_auc,
            "median_tp_sspe_prob": med_tp_prob,
            "mean_tp_sspe_prob": mean_tp_prob,
            "artifact_specificity": win_art_spec,
            "background_specificity": win_bg_spec,
            "non_sspe_specificity": win_ns_spec,
            "negative_specificity": win_neg_spec,
        },
        "bootstrap_95ci": primary_summary["bootstrap_95ci"],
        "calibration": calibration,
        "window_confusion_matrix": win_cm.tolist(),
        "event_confusion_matrix": primary_summary["event_cm"].tolist(),
        "window_confusion_matrix_3x3": win_cm[:3, :3].tolist(),
        "event_confusion_matrix_3x3": primary_summary["event_cm"][:3, :3].tolist(),
        "confusion_labels": class_labels,
        "threshold_sweep": primary_summary["threshold_sweep"],
        "per_patient": per_patient_clean,
        "plot_path": plot_path,
    }

    _print_clinical_report(report)

    out_json_path = args.out_json
    if out_json_path is None and args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        out_json_path = os.path.join(args.out_dir, "eval_report.json")

    if out_json_path:
        parent = os.path.dirname(os.path.abspath(out_json_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(report), f, indent=2)
        logger.info("Saved evaluation JSON report to '%s'.", out_json_path)

    if plot_path:
        logger.info("Saved diagnostic plots to '%s'.", plot_path)

    return report


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for `evalmetric.py`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_evaluation(args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
