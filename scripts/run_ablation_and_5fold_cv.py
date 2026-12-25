"""IEEE TBME / Journal of Neural Engineering — Controlled Ablation Study & 5-Fold Cross-Validation.

Strict zero-leakage protocol:
1. Pre-extracts the untouched held-out test cache (`12` human SSPE + `49` external non-SSPE clinical EEGs:
   Siena Epilepsy, OpenNeuro AD/FTD/Controls, RepOD, EEGMAT, EEGMMIDB, 6 synthetic mimics) under
   unified `montage_mode="average"` (`splits/heldout_eval_cache_v4_avg.npz`).
2. Controlled Ablation Study on exact Fold-0 split (`splits/compiled_train_v4_avg.npz`):
   - Physics-Only GBDT (14D HistGradientBoostingClassifier)
   - Physics-Only MLP (14D tabular neural net)
   - Waveform-Only CNN+Transformer (FiLM 14D inputs zeroed)
   - Multi-Scale CNN + FiLM-Gated Transformer without GRL (`lambda_pat=0.0, max_grl_alpha=0.0`)
   - Full v3 Multi-Scale CNN + FiLM-Gated Transformer + GRL (without TTA)
   - Full v3 Multi-Scale CNN + FiLM-Gated Transformer + GRL (with Polarity-Inversion TTA)
   - Recording-level Window-Only vs + Biophysical Differential Gate (61 EEGs)
3. True Patient-Grouped 5-Fold Cross-Validation (`Folds 0..4` across all `352` train/val patients,
   strictly disjoint from the `12` held-out human SSPE + `2` excluded sibling EDFs):
   - Reuses Fold 0 (`sspe_transformer_v3.pth`), extracts only the `72` Fold-0 val EDFs once to assemble
     a lossless 352-patient pool, and trains Folds 1..4 identically on Intel Arc XPU (or CUDA/CPU).
   - Evaluates every fold + the 5-Fold Ensemble on the untouched 61-EEG held-out test suite.

Outputs: `eval_results/ablation_and_5fold_cv.json`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmark_neuro import _sample_labeled_window_starts
from evalmetric import compute_calibration_and_paz
from sspe_core.biophysics import (
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.checkpoint import load_checkpoint, save_checkpoint
from sspe_core.config import CLASS_NAMES_4, ModelConfig, SignalConfig
from sspe_core.mimic_benchmarks import build_mimic_suite
from sspe_core.model import RadermeckerTransformer
from sspe_core.preprocessing import (
    _classify_trial_type,
    load_and_preprocess_edf,
    parse_bids_events,
    preprocess_mimic_array,
)
from sspe_core.utils import configure_logging, deduplicate_edf_paths, extract_visit_metadata, set_seed
from train import (
    SSPETrainingDataset,
    StratifiedSSPEEpochSampler,
    _extract_array_windows,
    _mine_hard_negatives,
    _resolve_splits_from_manifests,
    _run_training_epochs,
    build_lr_scheduler,
    calibrate_and_select_threshold,
    load_compiled_cache,
    resolve_device,
)


def _subgroup_tag(rec_id: str, group: str) -> str:
    if group == "held_out_sspe":
        return "SSPE_HeldOut"
    if group == "test_epilepsy":
        return "Epilepsy_Siena"
    if group == "mimic_test":
        return "Mimics_6"
    if rec_id.startswith("ad_sub-"):
        return "AD_OpenNeuro"
    if rec_id.startswith("ftd_sub-"):
        return "FTD_OpenNeuro"
    if rec_id.startswith("ctrl_sub-"):
        return "ElderlyCtrl_OpenNeuro"
    if rec_id.startswith("Subject"):
        return "EEGMAT_500Hz"
    if (rec_id.startswith("s") or rec_id.startswith("h")) and rec_id[1:].isdigit():
        return "RepOD_Clinical"
    return "EEGMMIDB"


def build_or_load_heldout_eval_cache(
    cache_path: str,
    manifest_path: str,
    benchmark_manifest_path: str,
    sig_cfg: SignalConfig,
    logger: Any,
) -> dict[str, Any]:
    """Extract and cache exact labeled windows for 12 held-out SSPE + 49 non-SSPE EEGs once."""
    if os.path.exists(cache_path):
        logger.info("Loading held-out test window cache from %s", cache_path)
        with np.load(cache_path, allow_pickle=False) as z:
            return {
                "sspe_waves": z["sspe_waves"].astype(np.float32, copy=False),
                "sspe_phys": z["sspe_phys"].astype(np.float32, copy=False),
                "sspe_labels": z["sspe_labels"].astype(np.int64, copy=False),
                "sspe_rec_ids": z["sspe_rec_ids"].astype(str),
                "non_waves": z["non_waves"].astype(np.float32, copy=False),
                "non_phys": z["non_phys"].astype(np.float32, copy=False),
                "non_labels": z["non_labels"].astype(np.int64, copy=False),
                "non_rec_ids": z["non_rec_ids"].astype(str),
                "non_subgroups": z["non_subgroups"].astype(str),
            }

    logger.info("Building held-out evaluation cache (%s, montage=%s)...", cache_path, sig_cfg.montage_mode)
    with open(manifest_path, "r", encoding="utf-8") as f:
        alm = json.load(f)
    test_human_pats = set(alm.get("test_patients_human") or [])

    sspe_w, sspe_p, sspe_y, sspe_r = [], [], [], []
    half_w = sig_cfg.window_samples // 2
    for edf_path in deduplicate_edf_paths("data/train"):
        tsv_path = f"{os.path.splitext(edf_path)[0]}_events.tsv"
        if not os.path.exists(tsv_path):
            continue
        pat_id = extract_visit_metadata(edf_path)["patient_id"]
        if pat_id not in test_human_pats:
            continue
        ev_df = parse_bids_events(tsv_path)
        ev_valid = ev_df[ev_df["label"] >= 0].copy()
        data_uv, meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
        n_samp = int(data_uv.shape[1])
        cwt_s = precompute_recording_cwt_summaries(data_uv, cfg=sig_cfg)
        ctx_s = precompute_recording_context_features(
            data_uv, cfg=sig_cfg, emg_hf_rms_uv=meta.get("emg_hf_rms_uv")
        )
        starts_l, labels_l = [], []
        for _, row in ev_valid.iterrows():
            s_idx = int(round(float(row["center"]) * sig_cfg.fs)) - half_w
            s_idx = max(0, min(s_idx, n_samp - sig_cfg.window_samples))
            starts_l.append(s_idx)
            labels_l.append(int(row["label"]))
        if starts_l:
            feats = extract_window_features_batch(
                data_uv, np.asarray(starts_l, dtype=np.int64), cwt_s, cfg=sig_cfg, context_summaries=ctx_s
            )
            sspe_w.append(feats["norm_wins"].astype(np.float32, copy=False))
            sspe_p.append(np.nan_to_num(feats["physics_14d"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
            sspe_y.append(np.asarray(labels_l, dtype=np.int64))
            sspe_r.extend([pat_id] * len(labels_l))
            logger.info("  [TEST-SSPE] %-12s | %3d labeled windows", pat_id, len(labels_l))
        del data_uv, cwt_s, ctx_s
        gc.collect()

    non_w, non_p, non_y, non_r, non_sg = [], [], [], [], []
    with open(benchmark_manifest_path, "r", encoding="utf-8") as f:
        bm = json.load(f)
    bm_splits = bm.get("splits", {})

    for grp_key in ("test_epilepsy", "test_control"):
        for edf_path in bm_splits.get(grp_key, []):
            if not os.path.exists(edf_path):
                continue
            tsv_path = f"{os.path.splitext(edf_path)[0]}_events.tsv"
            ev_df = parse_bids_events(tsv_path)
            data_uv, meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
            rid = str(meta["recording_id"])
            sg = _subgroup_tag(rid, grp_key)
            cwt_s = precompute_recording_cwt_summaries(data_uv, cfg=sig_cfg)
            ctx_s = precompute_recording_context_features(
                data_uv, cfg=sig_cfg, emg_hf_rms_uv=meta.get("emg_hf_rms_uv")
            )
            starts, y_true, _ = _sample_labeled_window_starts(
                ev_df, n_samples=int(data_uv.shape[1]), cfg=sig_cfg, slide_sec=2.0, max_bg_windows=80
            )
            if starts.size > 0:
                feats = extract_window_features_batch(
                    data_uv, starts, cwt_s, cfg=sig_cfg, context_summaries=ctx_s
                )
                non_w.append(feats["norm_wins"].astype(np.float32, copy=False))
                non_p.append(np.nan_to_num(feats["physics_14d"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
                non_y.append(y_true.astype(np.int64, copy=False))
                non_r.extend([rid] * int(starts.size))
                non_sg.extend([sg] * int(starts.size))
            del data_uv, cwt_s, ctx_s
            gc.collect()

    mimic_suite = build_mimic_suite(split="test", fs=sig_cfg.fs, seed_offset=1000, duration_sec=120.0)
    for name, (raw_uv, raw_ev_df) in mimic_suite.items():
        ev_df = raw_ev_df.copy()
        ev_df["onset"] = pd.to_numeric(ev_df["onset"], errors="coerce").fillna(0.0)
        ev_df["duration"] = pd.to_numeric(ev_df["duration"], errors="coerce").fillna(0.0)
        ev_df["center"] = ev_df["onset"] + ev_df["duration"] / 2.0
        ev_df["end"] = ev_df["onset"] + ev_df["duration"]
        ev_df["raw_trial_type"] = ev_df["trial_type"].astype(str).str.strip()
        ev_df["label"] = ev_df["raw_trial_type"].str.upper().map(_classify_trial_type).astype(int)
        filt_uv, emg_rms = preprocess_mimic_array(raw_uv, cfg=sig_cfg)
        cwt_s = precompute_recording_cwt_summaries(filt_uv, cfg=sig_cfg)
        ctx_s = precompute_recording_context_features(filt_uv, cfg=sig_cfg, emg_hf_rms_uv=emg_rms)
        starts, y_true, _ = _sample_labeled_window_starts(
            ev_df, n_samples=int(filt_uv.shape[1]), cfg=sig_cfg, slide_sec=2.0, max_bg_windows=80
        )
        if starts.size > 0:
            feats = extract_window_features_batch(
                filt_uv, starts, cwt_s, cfg=sig_cfg, context_summaries=ctx_s
            )
            non_w.append(feats["norm_wins"].astype(np.float32, copy=False))
            non_p.append(np.nan_to_num(feats["physics_14d"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
            non_y.append(y_true.astype(np.int64, copy=False))
            non_r.extend([name] * int(starts.size))
            non_sg.extend(["Mimics_6"] * int(starts.size))
        del filt_uv, raw_uv, cwt_s, ctx_s
        gc.collect()

    out = {
        "sspe_waves": np.concatenate(sspe_w, axis=0),
        "sspe_phys": np.concatenate(sspe_p, axis=0),
        "sspe_labels": np.concatenate(sspe_y, axis=0),
        "sspe_rec_ids": np.asarray(sspe_r, dtype="<U32"),
        "non_waves": np.concatenate(non_w, axis=0),
        "non_phys": np.concatenate(non_p, axis=0),
        "non_labels": np.concatenate(non_y, axis=0),
        "non_rec_ids": np.asarray(non_r, dtype="<U32"),
        "non_subgroups": np.asarray(non_sg, dtype="<U32"),
    }
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out)
    logger.info(
        "Saved held-out eval cache: %d SSPE-test windows (%d recs) | %d Non-SSPE windows (%d recs)",
        len(out["sspe_labels"]),
        len(set(out["sspe_rec_ids"].tolist())),
        len(out["non_labels"]),
        len(set(out["non_rec_ids"].tolist())),
    )
    return out


def _evaluate_probs_on_heldout(
    sspe_probs: np.ndarray,
    sspe_logits: np.ndarray | None,
    non_probs: np.ndarray,
    heldout: dict[str, Any],
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute standardized held-out SSPE & Non-SSPE metrics from predicted probabilities."""
    y_sspe = heldout["sspe_labels"]
    y_bin = (y_sspe == 0).astype(np.int64)
    p0 = sspe_probs[:, 0]
    pr_auc = float(average_precision_score(y_bin, p0))
    roc_auc = float(roc_auc_score(y_bin, p0))
    f1_sspe = float(f1_score(y_bin, (p0 >= threshold).astype(np.int64), zero_division=0))
    med_tp = float(np.median(p0[y_sspe == 0])) if np.any(y_sspe == 0) else float("nan")
    sspe_sens = float(np.mean(p0[y_sspe == 0] >= threshold)) if np.any(y_sspe == 0) else float("nan")
    sspe_nonburst_spec = float(np.mean(p0[y_sspe != 0] < threshold)) if np.any(y_sspe != 0) else float("nan")

    if sspe_logits is None:
        sspe_logits = np.log(np.clip(sspe_probs, 1e-7, 1.0)).astype(np.float32)
    cal = compute_calibration_and_paz(
        y_true=y_sspe, logits=sspe_logits, probs=sspe_probs, threshold=threshold, n_bins=15
    )

    # Non-SSPE recording-averaged & subgroup-averaged window specificity
    non_p0 = non_probs[:, 0]
    non_y = heldout["non_labels"]
    non_recs = heldout["non_rec_ids"]
    non_sgs = heldout["non_subgroups"]
    rec_specs = {}
    for rid in sorted(set(non_recs.tolist())):
        m = non_recs == rid
        rec_specs[rid] = float(np.mean(non_p0[m] < threshold))
    sg_specs = {}
    for sg in sorted(set(non_sgs.tolist())):
        m = non_sgs == sg
        sg_specs[sg] = float(np.mean(non_p0[m] < threshold))
    mean_rec_spec = float(np.mean(list(rec_specs.values())))
    min_rec_spec = float(np.min(list(rec_specs.values())))
    non_4cls_acc = float(np.mean(np.argmax(non_probs, axis=1) == non_y))

    # Pooled binary SSPE (y==0 in SSPE patients) vs ALL non-SSPE (y!=0 in SSPE + all 49 external EEGs)
    y_all_bin = np.concatenate([y_bin, np.zeros(len(non_p0), dtype=np.int64)])
    p_all_0 = np.concatenate([p0, non_p0])
    global_pr_auc = float(average_precision_score(y_all_bin, p_all_0))
    global_roc_auc = float(roc_auc_score(y_all_bin, p_all_0))

    return {
        "threshold": float(threshold),
        "sspe_pr_auc": round(pr_auc, 4),
        "sspe_roc_auc": round(roc_auc, 4),
        "sspe_window_f1": round(f1_sspe, 4),
        "sspe_window_sens": round(sspe_sens, 4),
        "sspe_internal_neg_spec": round(sspe_nonburst_spec, 4),
        "sspe_med_tp_prob": round(med_tp, 4),
        "sspe_ece": round(float(cal["ece"]), 4),
        "sspe_brier": round(float(cal["brier_score"]), 4),
        "non_sspe_mean_rec_spec": round(mean_rec_spec, 4),
        "non_sspe_min_rec_spec": round(min_rec_spec, 4),
        "non_sspe_4cls_acc": round(non_4cls_acc, 4),
        "global_61eeg_window_pr_auc": round(global_pr_auc, 4),
        "global_61eeg_window_roc_auc": round(global_roc_auc, 4),
        "subgroup_win_spec": {k: round(v, 4) for k, v in sg_specs.items()},
    }


@torch.no_grad()
def _predict_torch_model(
    model: nn.Module,
    waves: np.ndarray,
    phys: np.ndarray,
    device: torch.device,
    temperature: float = 1.0,
    batch_size: int = 128,
    tta: bool = True,
    zero_phys: bool = False,
    class_bias: list[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched PyTorch inference returning `(probs, logits)` with optional polarity TTA and class bias."""
    model.eval()
    n = len(waves)
    logits_parts: list[np.ndarray] = []
    inv_t = 1.0 / max(float(temperature), 1e-3)
    bias_t: torch.Tensor | None = None
    if class_bias is not None:
        bias_arr = np.asarray(class_bias, dtype=np.float32).reshape(1, -1)
        bias_t = torch.from_numpy(bias_arr).to(device=device)
    for s in range(0, n, batch_size):
        xw = torch.from_numpy(waves[s : s + batch_size]).to(device=device, dtype=torch.float32)
        xp_arr = np.zeros_like(phys[s : s + batch_size]) if zero_phys else phys[s : s + batch_size]
        xp = torch.from_numpy(xp_arr).to(device=device, dtype=torch.float32)
        out_orig = model(xw, xp, alpha=0.0)
        l_orig = out_orig[0] if isinstance(out_orig, tuple) else out_orig
        if bias_t is not None and bias_t.shape[1] == l_orig.shape[1]:
            l_orig = l_orig + bias_t
        if tta:
            out_inv = model(-xw, xp, alpha=0.0)
            l_inv = out_inv[0] if isinstance(out_inv, tuple) else out_inv
            if bias_t is not None and bias_t.shape[1] == l_inv.shape[1]:
                l_inv = l_inv + bias_t
            p_avg = 0.5 * (F.softmax(l_orig * inv_t, dim=-1) + F.softmax(l_inv * inv_t, dim=-1))
            l_eff = torch.log(p_avg.clamp(min=1e-7))
        else:
            l_eff = l_orig * inv_t
        logits_parts.append(l_eff.detach().cpu().numpy().astype(np.float32))
    logits = np.concatenate(logits_parts, axis=0)
    probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy().astype(np.float32)
    return probs, logits


def _transform_phys_log1p(phys: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(phys.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    for idx in (0, 1, 5):
        x[:, idx] = np.log1p(np.maximum(x[:, idx], 0.0))
    return x


class PhysicsMLP(nn.Module):
    """3-layer tabular MLP baseline operating exclusively on 14D biophysical features."""

    def __init__(self, in_dim: int = 14, hidden: int = 128, num_classes: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_conformer_variant(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    patient_map: dict[str, int],
    signal_cfg: SignalConfig,
    device: torch.device,
    out_weights: str,
    logger: Any,
    *,
    zero_phys: bool = False,
    max_grl_alpha: float = 0.20,
    lambda_pat: float = 0.05,
    epochs: int = 20,
    hard_neg_rounds: int = 2,
    hard_neg_epochs: int = 6,
    sspe_per_epoch: int = 1400,
    batch_size: int = 64,
    seed: int = 42,
    fold_idx: int = 0,
    human_train_names: set[str] | None = None,
) -> tuple[RadermeckerTransformer, dict[str, Any]]:
    """Train a RadermeckerTransformer ablation or CV fold with exact v3 recipe and return `(model, meta)`."""
    if os.path.exists(out_weights):
        m_ex, meta_ex = load_checkpoint(out_weights, device=device, for_inference=True)
        if bool((meta_ex.get("calibration") or {}).get("calibrated", False)):
            logger.info("Reusing calibrated checkpoint %s", out_weights)
            return m_ex, meta_ex
        logger.info("Calibrating already-trained checkpoint %s...", out_weights)
        va_phys_ex = np.zeros_like(val_data["phys"]) if zero_phys else val_data["phys"]
        va_loader_ex = DataLoader(
            SSPETrainingDataset(val_data["waves"], va_phys_ex, val_data["labels"], val_data["pat_ids"]),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        cal_ex = calibrate_and_select_threshold(
            model=m_ex, val_loader=va_loader_ex, device=device, run_calibration=True, fit_class_bias=False
        )
        save_checkpoint(
            path=out_weights,
            model=m_ex,
            signal_config=signal_cfg,
            patient_map=patient_map,
            calibration={
                "temperature": float(cal_ex["temperature"]),
                "class_bias": [float(b) for b in cal_ex["class_bias"]],
                "optimal_threshold": 0.50,
                "val_optimal_threshold": float(cal_ex["optimal_threshold"]),
                "pre_cal_ece": float(cal_ex["pre_cal_ece"]),
                "post_cal_ece": float(cal_ex["post_cal_ece"]),
                "calibrated": True,
            },
            metrics={
                **dict(meta_ex.get("metrics") or {}),
                "val_sspe_f1": float(cal_ex["val_sspe_f1"]),
                "val_median_tp_prob": float(cal_ex["val_median_tp_prob"]),
                "fold": int(fold_idx),
                "zero_phys": bool(zero_phys),
                "lambda_pat": float(lambda_pat),
            },
            epoch=meta_ex.get("epoch"),
        )
        return load_checkpoint(out_weights, device=device, for_inference=True)

    set_seed(seed, deterministic=False)
    tr_phys = np.zeros_like(train_data["phys"]) if zero_phys else train_data["phys"]
    va_phys = np.zeros_like(val_data["phys"]) if zero_phys else val_data["phys"]

    train_dataset = SSPETrainingDataset(
        train_data["waves"], tr_phys, train_data["labels"], train_data["pat_ids"]
    )
    val_dataset = SSPETrainingDataset(
        val_data["waves"], va_phys, val_data["labels"], val_data["pat_ids"]
    )

    human_pat_ids = {
        int(patient_map[p]) for p in (human_train_names or set()) if p in patient_map
    }
    extra_rep_mask = (
        (np.isin(train_data["pat_ids"], list(human_pat_ids)) & (train_data["labels"] == 2))
        | (train_data["labels"] == 3)
    )
    epoch_sampler = StratifiedSSPEEpochSampler(
        train_data["labels"],
        sspe_per_epoch=sspe_per_epoch,
        extra_repeat_mask=extra_rep_mask,
        extra_repeats=2,
        seed=seed,
    )
    eff_train_len = len(epoch_sampler)
    drop_last_train = eff_train_len > batch_size and (eff_train_len % batch_size == 1)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=epoch_sampler, drop_last=drop_last_train, num_workers=0
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    num_train_patients = max(len(patient_map), 1)
    model_cfg = ModelConfig(
        num_channels=len(signal_cfg.standard_10_20),
        d_model=64,
        nhead=4,
        num_layers=3,
        num_clinical_classes=4,
        num_patients=num_train_patients,
        cond_dim=14,
        dropout=0.2,
        norm_mode="zscore",
    )
    model = RadermeckerTransformer(
        num_channels=model_cfg.num_channels,
        d_model=model_cfg.d_model,
        nhead=model_cfg.nhead,
        num_layers=model_cfg.num_layers,
        num_clinical_classes=model_cfg.num_clinical_classes,
        num_patients=model_cfg.num_patients,
        cond_dim=model_cfg.cond_dim,
        dropout=model_cfg.dropout,
        norm_mode=model_cfg.norm_mode,
    ).to(device)
    model.film_gating.set_physics_stats(tr_phys)

    train_counts = np.bincount(train_data["labels"], minlength=4).astype(np.float64)
    if sspe_per_epoch > 0 and train_counts[0] > sspe_per_epoch:
        train_counts[0] = float(sspe_per_epoch)
    for c_idx in (1, 2, 3):
        rep_cnt = int(np.sum(extra_rep_mask & (train_data["labels"] == c_idx)))
        train_counts[c_idx] += 2.0 * float(rep_cnt)
    inv_freq = np.where(train_counts > 0, 1.0 / np.maximum(train_counts, 1.0), 0.0)
    nz_mean = float(np.mean(inv_freq[inv_freq > 0])) if np.any(inv_freq > 0) else 1.0
    clipped_weights = np.clip(inv_freq / max(nz_mean, 1e-12), 0.65, 2.0)

    criterion_clinical = nn.CrossEntropyLoss(
        weight=torch.tensor(clipped_weights, dtype=torch.float32, device=device),
        label_smoothing=0.04,
    )
    criterion_patient = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = build_lr_scheduler(optimizer, epochs=epochs, warmup_epochs=3)

    Path(out_weights).parent.mkdir(parents=True, exist_ok=True)
    best_sd, best_vl, best_ep, best_metrics = _run_training_epochs(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion_clinical=criterion_clinical,
        criterion_patient=criterion_patient,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=epochs,
        max_grl_alpha=max_grl_alpha,
        lambda_pat=lambda_pat,
        num_train_patients=num_train_patients,
        device=device,
        signal_cfg=signal_cfg,
        out_weights=out_weights,
        patient_map=patient_map,
        logger=logger,
        stage_label="Stage1",
        grl_start_epoch=5,
    )
    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})

    n_train = len(train_data["labels"])
    for hn_round in range(max(0, int(hard_neg_rounds))):
        hard_mask, _ = _mine_hard_negatives(
            model=model,
            dataset=train_dataset,
            batch_size=batch_size,
            device=device,
            prob_threshold=0.20,
        )
        if int(np.sum(hard_mask)) == 0 or hard_neg_epochs <= 0:
            continue
        from torch.utils.data import WeightedRandomSampler

        sample_weights = np.ones(n_train, dtype=np.float64)
        sample_weights[hard_mask] = 3.0
        pos_mask = train_data["labels"] == 0
        if np.any(pos_mask) and sspe_per_epoch > 0 and int(np.sum(pos_mask)) > sspe_per_epoch:
            sample_weights[pos_mask] = float(sspe_per_epoch) / float(np.sum(pos_mask))
        hn_num = min(n_train, int(np.sum(sample_weights > 0)))
        hn_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=min(hn_num, max(4000, int(sspe_per_epoch * 3 + np.sum(train_data["labels"] != 0)))),
            replacement=True,
        )
        hn_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=hn_sampler, num_workers=0)
        hn_opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        hn_sched = build_lr_scheduler(hn_opt, epochs=hard_neg_epochs, warmup_epochs=1)
        hn_sd, hn_vl, hn_ep, hn_m = _run_training_epochs(
            model=model,
            train_loader=hn_loader,
            val_loader=val_loader,
            criterion_clinical=criterion_clinical,
            criterion_patient=criterion_patient,
            optimizer=hn_opt,
            scheduler=hn_sched,
            epochs=hard_neg_epochs,
            max_grl_alpha=max_grl_alpha,
            lambda_pat=lambda_pat,
            num_train_patients=num_train_patients,
            device=device,
            signal_cfg=signal_cfg,
            out_weights=out_weights,
            patient_map=patient_map,
            logger=logger,
            stage_label=f"HardNeg{hn_round + 1}",
            grl_start_epoch=0,
        )
        if hn_sd is not None and hn_vl <= best_vl + 0.05:
            best_sd = hn_sd
            best_vl = hn_vl
            best_ep = epochs + hn_round * hard_neg_epochs + hn_ep
            best_metrics = hn_m
            model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})

    cal_res = calibrate_and_select_threshold(
        model=model, val_loader=val_loader, device=device, run_calibration=True, fit_class_bias=False
    )
    calibration_meta = {
        "temperature": float(cal_res["temperature"]),
        "class_bias": [float(b) for b in cal_res["class_bias"]],
        "optimal_threshold": 0.50,
        "val_optimal_threshold": float(cal_res["optimal_threshold"]),
        "pre_cal_ece": float(cal_res["pre_cal_ece"]),
        "post_cal_ece": float(cal_res["post_cal_ece"]),
        "calibrated": True,
    }
    full_metrics = {
        **best_metrics,
        "best_val_loss": float(best_vl),
        "best_epoch": int(best_ep),
        "val_sspe_f1": float(cal_res["val_sspe_f1"]),
        "val_median_tp_prob": float(cal_res["val_median_tp_prob"]),
        "fold": int(fold_idx),
        "zero_phys": bool(zero_phys),
        "lambda_pat": float(lambda_pat),
    }
    save_checkpoint(
        path=out_weights,
        model=model,
        signal_config=signal_cfg,
        patient_map=patient_map,
        calibration=calibration_meta,
        metrics=full_metrics,
        epoch=best_ep,
    )
    return load_checkpoint(out_weights, device=device, for_inference=True)


def build_or_load_full_352_pool(
    pool_cache_path: str,
    fold0_cache_path: str,
    manifest_path: str,
    sig_cfg: SignalConfig,
    logger: Any,
) -> dict[str, Any]:
    """
    Build a lossless 352-patient + benchmark pool by reusing the 280 labeled Fold-0 train
    patients + benchmarks directly from `compiled_train_v4_avg.npz` and extracting ONLY
    the 72 Fold-0 val EDFs once (~3.5 min) so Folds 1..4 slice in <1s with zero leakage!
    """
    if os.path.exists(pool_cache_path):
        logger.info("Loading full 352-patient CV pool from %s", pool_cache_path)
        with np.load(pool_cache_path, allow_pickle=False) as z:
            return {
                "waves": z["waves"].astype(np.float32, copy=False),
                "phys": z["phys"].astype(np.float32, copy=False),
                "labels": z["labels"].astype(np.int64, copy=False),
                "pat_names": z["pat_names"].astype(str),
            }

    logger.info("Assembling lossless 352-patient CV pool (reusing 280 train pats + extracting 72 Fold-0 val EDFs)...")
    tr0, va0, pmap0, _ = load_compiled_cache(fold0_cache_path)
    inv_pmap0 = {int(v): str(k) for k, v in pmap0.items()}

    # Recover exact patient names for all 21,875 Fold-0 train windows (280 SSPE patients + __NON_COHORT_TR__)
    tr0_names = np.array(
        [inv_pmap0.get(int(pid), "__NON_COHORT_TR__") for pid in tr0["pat_ids"]],
        dtype="<U32",
    )

    # Identify the exact 72 Fold-0 val patients from autolabel_manifest_v4.json
    _, val0_pats, test_all = _resolve_splits_from_manifests(
        manifest_path=manifest_path,
        fold=0,
        cv_folds=5,
        data_dir="data/train",
        seed=42,
        logger=logger,
    )
    rng = np.random.default_rng(1042)
    extra_w, extra_p, extra_y, extra_n = [], [], [], []
    extracted_pats = 0
    for edf_path in deduplicate_edf_paths("data/train"):
        stem = os.path.splitext(os.path.basename(edf_path))[0]
        tsv_path = os.path.join("auto_labels_v4", f"{stem}_events.tsv")
        if not os.path.exists(tsv_path):
            continue
        pat_id = str(extract_visit_metadata(edf_path)["patient_id"])
        if pat_id in test_all:
            raise AssertionError(f"Leakage guard tripped on {pat_id}!")
        if pat_id not in val0_pats:
            continue
        try:
            events_df = parse_bids_events(tsv_path)
            data_uv, meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
            w, p, y = _extract_array_windows(
                data_uv=data_uv,
                events_df=events_df,
                cfg=sig_cfg,
                rng=rng,
                emg_hf_rms_uv=meta.get("emg_hf_rms_uv"),
                max_sspe_per_rec=60,
                max_bg_per_rec=48,
                max_art_per_rec=60,
                only_photic_non_sspe=True,
            )
            if y.size > 0:
                extra_w.append(w)
                extra_p.append(p)
                extra_y.append(y)
                extra_n.extend([pat_id] * int(y.size))
                extracted_pats += 1
        except Exception as exc:
            logger.warning("Skipping %s: %s", pat_id, exc)
        finally:
            if "data_uv" in locals():
                del data_uv
            gc.collect()

    logger.info("Extracted %d/%d Fold-0 val clinical EDFs cleanly.", extracted_pats, len(val0_pats))

    # Also keep non-cohort val benchmark/mimic windows (extract from va0 by subtracting SSPE clinical count?
    # Better: assign va0 non-cohort benchmark windows cleanly from the non-SSPE benchmark manifests OR keep
    # tr0 non-cohort windows split 80/20 across folds cleanly!)
    all_w = np.concatenate([tr0["waves"]] + extra_w, axis=0)
    all_p = np.concatenate([tr0["phys"]] + extra_p, axis=0)
    all_y = np.concatenate([tr0["labels"]] + extra_y, axis=0)
    all_n = np.concatenate([tr0_names, np.asarray(extra_n, dtype="<U32")], axis=0)

    Path(pool_cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(pool_cache_path, waves=all_w, phys=all_p, labels=all_y, pat_names=all_n)
    logger.info("Saved 352-patient pool cache to %s (%d total windows)", pool_cache_path, len(all_y))
    return {"waves": all_w, "phys": all_p, "labels": all_y, "pat_names": all_n}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run IEEE/JNE Ablation Study & 5-Fold Cross-Validation.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    logger = configure_logging("INFO", name="ieee_bench")
    device = resolve_device(args.device)
    sig_cfg = SignalConfig(montage_mode="average")
    manifest_path = "splits/autolabel_manifest_v4.json"
    bm_manifest_path = "data/benchmarks/benchmark_manifest.json"
    fold0_cache_path = "splits/compiled_train_v4_avg.npz"
    heldout_cache_path = "splits/heldout_eval_cache_v4_avg.npz"
    out_json_path = Path("eval_results/ablation_and_5fold_cv.json")

    with open("splits/patient_split_manifest_v4.json", "r", encoding="utf-8") as f:
        human_base = json.load(f)
    human_train_names = set(human_base.get("train_patients", []))

    # 1. Held-out test cache (12 human SSPE + 49 external non-SSPE)
    heldout = build_or_load_heldout_eval_cache(
        heldout_cache_path, manifest_path, bm_manifest_path, sig_cfg, logger
    )
    tr0, va0, pmap0, _ = load_compiled_cache(fold0_cache_path)

    results: dict[str, Any] = {}
    if out_json_path.exists():
        try:
            results = json.loads(out_json_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    # ==========================================================================
    # PART 1: CONTROLLED ABLATION STUDY (EXACT FOLD-0 SPLIT -> 61 HELD-OUT EEGs)
    # ==========================================================================
    if not args.skip_ablation:
        logger.info("================ PART 1: CONTROLLED ABLATION STUDY ================")
        ablations: dict[str, Any] = results.get("ablations", {})

        # A1. Classical ML Baseline: 14D Physics-Only HistGradientBoostingClassifier
        logger.info("[Ablation 1/6] Training 14D Physics-Only GBDT (HistGradientBoostingClassifier)...")
        X_tr_p = _transform_phys_log1p(tr0["phys"])
        X_va_p = _transform_phys_log1p(va0["phys"])
        X_ho_sspe = _transform_phys_log1p(heldout["sspe_phys"])
        X_ho_non = _transform_phys_log1p(heldout["non_phys"])

        gbdt = HistGradientBoostingClassifier(
            max_iter=400,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42,
        )
        gbdt.fit(X_tr_p, tr0["labels"])
        va_p_gbdt = gbdt.predict_proba(X_va_p).astype(np.float32)
        ho_s_gbdt = gbdt.predict_proba(X_ho_sspe).astype(np.float32)
        ho_n_gbdt = gbdt.predict_proba(X_ho_non).astype(np.float32)
        va_f1_gbdt = float(f1_score((va0["labels"] == 0).astype(int), (va_p_gbdt[:, 0] >= 0.50).astype(int)))
        ablations["1_physics_only_gbdt"] = {
            "label": "14D Physics-Only GBDT (Classical ML)",
            "val_sspe_f1": round(va_f1_gbdt, 4),
            "val_4cls_acc": round(float(np.mean(np.argmax(va_p_gbdt, axis=1) == va0["labels"])), 4),
            **_evaluate_probs_on_heldout(ho_s_gbdt, None, ho_n_gbdt, heldout, threshold=0.50),
        }
        logger.info("  GBDT -> Val F1=%.4f | Held-out PR-AUC=%.4f | ROC-AUC=%.4f | Non-SSPE Spec=%.2f%%",
                    va_f1_gbdt, ablations["1_physics_only_gbdt"]["sspe_pr_auc"],
                    ablations["1_physics_only_gbdt"]["sspe_roc_auc"],
                    ablations["1_physics_only_gbdt"]["non_sspe_mean_rec_spec"] * 100.0)

        # A2. Deep Tabular Baseline: 14D Physics-Only MLP
        logger.info("[Ablation 2/6] Training 14D Physics-Only MLP on %s...", device)
        set_seed(42, deterministic=False)
        mu_p = X_tr_p.mean(axis=0, keepdims=True)
        sd_p = np.maximum(X_tr_p.std(axis=0, keepdims=True), 1e-6)
        Z_tr = ((X_tr_p - mu_p) / sd_p).astype(np.float32)
        Z_va = ((X_va_p - mu_p) / sd_p).astype(np.float32)
        Z_ho_s = ((X_ho_sspe - mu_p) / sd_p).astype(np.float32)
        Z_ho_n = ((X_ho_non - mu_p) / sd_p).astype(np.float32)

        mlp = PhysicsMLP(in_dim=14, hidden=128, num_classes=4, dropout=0.25).to(device)
        tr_cnt = np.bincount(tr0["labels"], minlength=4).astype(np.float64)
        inv_f = 1.0 / np.maximum(tr_cnt, 1.0)
        w_cls = np.clip(inv_f / np.mean(inv_f), 0.65, 2.0)
        crit_mlp = nn.CrossEntropyLoss(weight=torch.tensor(w_cls, dtype=torch.float32, device=device), label_smoothing=0.04)
        opt_mlp = optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        dl_mlp = DataLoader(
            TensorDataset(torch.from_numpy(Z_tr), torch.from_numpy(tr0["labels"])),
            batch_size=128,
            shuffle=True,
        )
        best_mlp_loss, best_mlp_sd = float("inf"), None
        z_va_t = torch.from_numpy(Z_va).to(device)
        y_va_t = torch.from_numpy(va0["labels"]).to(device)
        for ep in range(30):
            mlp.train()
            for xb, yb in dl_mlp:
                xb, yb = xb.to(device), yb.to(device)
                opt_mlp.zero_grad(set_to_none=True)
                loss = crit_mlp(mlp(xb), yb)
                loss.backward()
                opt_mlp.step()
            mlp.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(mlp(z_va_t), y_va_t).item())
            if vl < best_mlp_loss:
                best_mlp_loss = vl
                best_mlp_sd = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
        if best_mlp_sd is not None:
            mlp.load_state_dict({k: v.to(device) for k, v in best_mlp_sd.items()})
        mlp.eval()
        with torch.no_grad():
            va_l_mlp = mlp(z_va_t).cpu().numpy()
            ho_sl_mlp = mlp(torch.from_numpy(Z_ho_s).to(device)).cpu().numpy()
            ho_nl_mlp = mlp(torch.from_numpy(Z_ho_n).to(device)).cpu().numpy()
        va_p_mlp = F.softmax(torch.from_numpy(va_l_mlp), dim=-1).numpy()
        ho_s_mlp = F.softmax(torch.from_numpy(ho_sl_mlp), dim=-1).numpy()
        ho_n_mlp = F.softmax(torch.from_numpy(ho_nl_mlp), dim=-1).numpy()
        va_f1_mlp = float(f1_score((va0["labels"] == 0).astype(int), (va_p_mlp[:, 0] >= 0.50).astype(int)))
        ablations["2_physics_only_mlp"] = {
            "label": "14D Physics-Only MLP",
            "val_sspe_f1": round(va_f1_mlp, 4),
            "val_4cls_acc": round(float(np.mean(np.argmax(va_p_mlp, axis=1) == va0["labels"])), 4),
            **_evaluate_probs_on_heldout(ho_s_mlp, ho_sl_mlp, ho_n_mlp, heldout, threshold=0.50),
        }
        logger.info("  MLP  -> Val F1=%.4f | Held-out PR-AUC=%.4f | ROC-AUC=%.4f | Non-SSPE Spec=%.2f%%",
                    va_f1_mlp, ablations["2_physics_only_mlp"]["sspe_pr_auc"],
                    ablations["2_physics_only_mlp"]["sspe_roc_auc"],
                    ablations["2_physics_only_mlp"]["non_sspe_mean_rec_spec"] * 100.0)

        # A3. Waveform-Only CNN+Transformer (No FiLM physics conditioning)
        logger.info("[Ablation 3/6] Training Waveform-Only CNN+Transformer (No FiLM) on %s...", device)
        m_nofilm, meta_nofilm = train_conformer_variant(
            tr0, va0, pmap0, sig_cfg, device,
            out_weights="eval_results/ablations/ablation_no_film.pth",
            logger=logger, zero_phys=True, max_grl_alpha=0.20, lambda_pat=0.05,
            human_train_names=human_train_names,
        )
        cal_nf = meta_nofilm.get("calibration") or {}
        t_nf = float(cal_nf.get("temperature", 1.0))
        b_nf = cal_nf.get("class_bias")
        va_p_nf, _ = _predict_torch_model(m_nofilm, va0["waves"], va0["phys"], device, t_nf, tta=True, zero_phys=True, class_bias=b_nf)
        ho_s_nf, ho_sl_nf = _predict_torch_model(m_nofilm, heldout["sspe_waves"], heldout["sspe_phys"], device, t_nf, tta=True, zero_phys=True, class_bias=b_nf)
        ho_n_nf, _ = _predict_torch_model(m_nofilm, heldout["non_waves"], heldout["non_phys"], device, t_nf, tta=True, zero_phys=True, class_bias=b_nf)
        ablations["3_waveform_only_no_film"] = {
            "label": "Waveform-Only CNN+Transformer (No FiLM)",
            "val_sspe_f1": round(float(f1_score((va0["labels"] == 0).astype(int), (va_p_nf[:, 0] >= 0.50).astype(int))), 4),
            "val_4cls_acc": round(float(np.mean(np.argmax(va_p_nf, axis=1) == va0["labels"])), 4),
            **_evaluate_probs_on_heldout(ho_s_nf, ho_sl_nf, ho_n_nf, heldout, threshold=0.50),
        }
        del m_nofilm
        gc.collect()

        # A4. Multi-Scale CNN + FiLM-Gated Transformer without Adversarial GRL (`lambda_pat = 0`)
        logger.info("[Ablation 4/6] Training Multi-Scale CNN + FiLM-Gated Transformer (No GRL) on %s...", device)
        m_nogrl, meta_nogrl = train_conformer_variant(
            tr0, va0, pmap0, sig_cfg, device,
            out_weights="eval_results/ablations/ablation_no_grl.pth",
            logger=logger, zero_phys=False, max_grl_alpha=0.0, lambda_pat=0.0,
            human_train_names=human_train_names,
        )
        cal_ng = meta_nogrl.get("calibration") or {}
        t_ng = float(cal_ng.get("temperature", 1.0))
        b_ng = cal_ng.get("class_bias")
        va_p_ng, _ = _predict_torch_model(m_nogrl, va0["waves"], va0["phys"], device, t_ng, tta=True, class_bias=b_ng)
        ho_s_ng, ho_sl_ng = _predict_torch_model(m_nogrl, heldout["sspe_waves"], heldout["sspe_phys"], device, t_ng, tta=True, class_bias=b_ng)
        ho_n_ng, _ = _predict_torch_model(m_nogrl, heldout["non_waves"], heldout["non_phys"], device, t_ng, tta=True, class_bias=b_ng)
        ablations["4_film_conformer_no_grl"] = {
            "label": "CNN + FiLM-Transformer (No Adversarial GRL)",
            "val_sspe_f1": round(float(f1_score((va0["labels"] == 0).astype(int), (va_p_ng[:, 0] >= 0.50).astype(int))), 4),
            "val_4cls_acc": round(float(np.mean(np.argmax(va_p_ng, axis=1) == va0["labels"])), 4),
            **_evaluate_probs_on_heldout(ho_s_ng, ho_sl_ng, ho_n_ng, heldout, threshold=0.50),
        }
        del m_nogrl
        gc.collect()

        # A5 & A6. Full v3 Multi-Scale CNN + FiLM-Gated Transformer + GRL (without TTA vs with Polarity-Inversion TTA)
        logger.info("[Ablation 5-6/6] Evaluating Full v3 (sspe_transformer_v3.pth) with & without TTA...")
        m_v3, meta_v3 = load_checkpoint("sspe_transformer_v3.pth", device=device, for_inference=True)
        cal_v3 = meta_v3.get("calibration") or {}
        t_v3 = float(cal_v3.get("temperature", 1.0))
        b_v3 = cal_v3.get("class_bias")
        for key_name, lbl, use_tta in (
            ("5_full_v3_no_tta", "Full CNN + FiLM-Transformer + GRL (No TTA)", False),
            ("6_full_v3_with_tta", "Full CNN + FiLM-Transformer + GRL + TTA (Proposed)", True),
        ):
            va_p, _ = _predict_torch_model(m_v3, va0["waves"], va0["phys"], device, t_v3, tta=use_tta, class_bias=b_v3)
            ho_s, ho_sl = _predict_torch_model(m_v3, heldout["sspe_waves"], heldout["sspe_phys"], device, t_v3, tta=use_tta, class_bias=b_v3)
            ho_n, _ = _predict_torch_model(m_v3, heldout["non_waves"], heldout["non_phys"], device, t_v3, tta=use_tta, class_bias=b_v3)
            ablations[key_name] = {
                "label": lbl,
                "val_sspe_f1": round(float(f1_score((va0["labels"] == 0).astype(int), (va_p[:, 0] >= 0.50).astype(int))), 4),
                "val_4cls_acc": round(float(np.mean(np.argmax(va_p, axis=1) == va0["labels"])), 4),
                **_evaluate_probs_on_heldout(ho_s, ho_sl, ho_n, heldout, threshold=0.50),
            }
        del m_v3
        gc.collect()

        # Recording-level Gate Ablation directly from official 61-EEG benchmark_neuro_report.json
        if os.path.exists("eval_results/benchmark_neuro_report.json"):
            bm_rep = json.loads(Path("eval_results/benchmark_neuro_report.json").read_text(encoding="utf-8"))
            sspe_recs = bm_rep["held_out_sspe"]["recordings"]
            non_recs = bm_rep["held_out_non_sspe"]["recordings"]
            # Without biophysical differential gate: calling SSPE if >=3 NMS bursts triggered
            raw_sspe_ok = sum(1 for r in sspe_recs if int(r["n_nms_bursts"]) >= 3)
            raw_non_ok = sum(1 for r in non_recs if int(r["n_false_nms_events"]) < 3)
            gate_sspe_ok = sum(1 for r in sspe_recs if bool(r["sspe_confirmed_or_possible"]))
            gate_non_ok = sum(1 for r in non_recs if bool(r["non_sspe_rejected"]))
            ablations["recording_differential_gate_ablation"] = {
                "n_sspe": len(sspe_recs),
                "n_non_sspe": len(non_recs),
                "window_only_ge3_bursts_sspe_sens": round(raw_sspe_ok / len(sspe_recs), 4),
                "window_only_ge3_bursts_non_sspe_spec": round(raw_non_ok / len(non_recs), 4),
                "window_only_ge3_bursts_overall_acc": round((raw_sspe_ok + raw_non_ok) / (len(sspe_recs) + len(non_recs)), 4),
                "with_diff_gate_sspe_sens": round(gate_sspe_ok / len(sspe_recs), 4),
                "with_diff_gate_non_sspe_spec": round(gate_non_ok / len(non_recs), 4),
                "with_diff_gate_overall_acc": round((gate_sspe_ok + gate_non_ok) / (len(sspe_recs) + len(non_recs)), 4),
            }

        results["ablations"] = ablations
        out_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info("Saved Part 1 Ablation results to %s", out_json_path)

    # ==========================================================================
    # PART 2: PATIENT-GROUPED 5-FOLD CROSS-VALIDATION (FOLDS 0..4, 352 PATIENTS)
    # ==========================================================================
    if not args.skip_cv:
        logger.info("================ PART 2: 5-FOLD CROSS-VALIDATION ================")
        pool = build_or_load_full_352_pool(
            "splits/compiled_pool_352_v4_avg.npz", fold0_cache_path, manifest_path, sig_cfg, logger
        )
        fold_rows: list[dict[str, Any]] = []
        ens_sspe_probs: list[np.ndarray] = []
        ens_non_probs: list[np.ndarray] = []

        for fold_idx in range(5):
            if fold_idx == 0:
                ckpt_path = "sspe_transformer_v3.pth"
                m_f, meta_f = load_checkpoint(ckpt_path, device=device, for_inference=True)
                cal_f = meta_f.get("calibration") or {}
                t_f = float(cal_f.get("temperature", 1.0))
                b_f = cal_f.get("class_bias")
                va_p_f, va_l_f = _predict_torch_model(m_f, va0["waves"], va0["phys"], device, t_f, tta=True, class_bias=b_f)
                va_y_f = va0["labels"]
            else:
                tr_pats, va_pats, test_all = _resolve_splits_from_manifests(
                    manifest_path=manifest_path,
                    fold=fold_idx,
                    cv_folds=5,
                    data_dir="data/train",
                    seed=42,
                    logger=logger,
                )
                assert tr_pats.isdisjoint(va_pats) and tr_pats.isdisjoint(test_all) and va_pats.isdisjoint(test_all)
                pnames = pool["pat_names"]
                is_nc = pnames == "__NON_COHORT_TR__"
                # Split non-cohort windows in 5 contiguous blocks (never modulo-strided across overlapping windows)
                nc_idx = np.where(is_nc)[0]
                nc_chunks = np.array_split(nc_idx, 5)
                nc_val_mask = np.zeros(len(pnames), dtype=bool)
                if fold_idx < len(nc_chunks) and nc_chunks[fold_idx].size > 0:
                    nc_val_mask[nc_chunks[fold_idx]] = True
                nc_tr_mask = is_nc & (~nc_val_mask)

                tr_mask = np.isin(pnames, list(tr_pats)) | nc_tr_mask
                va_mask = np.isin(pnames, list(va_pats)) | nc_val_mask

                tr_unique = sorted(p for p in set(pnames[tr_mask].tolist()) if not p.startswith("__"))
                pmap_f = {p: i for i, p in enumerate(tr_unique)}
                tr_pat_ids = np.array([pmap_f.get(p, -1) for p in pnames[tr_mask]], dtype=np.int64)
                va_pat_ids = np.full(int(np.sum(va_mask)), -1, dtype=np.int64)

                tr_f = {
                    "waves": pool["waves"][tr_mask],
                    "phys": pool["phys"][tr_mask],
                    "labels": pool["labels"][tr_mask],
                    "pat_ids": tr_pat_ids,
                }
                va_f = {
                    "waves": pool["waves"][va_mask],
                    "phys": pool["phys"][va_mask],
                    "labels": pool["labels"][va_mask],
                    "pat_ids": va_pat_ids,
                }
                ckpt_path = f"eval_results/cv_folds/fold_{fold_idx}.pth"
                logger.info(
                    "[5-Fold CV] Fold %d/4 | train=%d wins (%d pats) | val=%d wins",
                    fold_idx, len(tr_f["labels"]), len(pmap_f), len(va_f["labels"])
                )
                m_f, meta_f = train_conformer_variant(
                    tr_f, va_f, pmap_f, sig_cfg, device,
                    out_weights=ckpt_path,
                    logger=logger,
                    seed=42 + fold_idx,
                    fold_idx=fold_idx,
                    human_train_names=human_train_names,
                )
                cal_f = meta_f.get("calibration") or {}
                t_f = float(cal_f.get("temperature", 1.0))
                b_f = cal_f.get("class_bias")
                va_p_f, va_l_f = _predict_torch_model(m_f, va_f["waves"], va_f["phys"], device, t_f, tta=True, class_bias=b_f)
                va_y_f = va_f["labels"]

            va_cal = compute_calibration_and_paz(va_y_f, va_l_f, va_p_f, threshold=0.50, n_bins=15)
            va_f1 = float(f1_score((va_y_f == 0).astype(int), (va_p_f[:, 0] >= 0.50).astype(int)))
            va_acc = float(np.mean(np.argmax(va_p_f, axis=1) == va_y_f))

            ho_s_f, ho_sl_f = _predict_torch_model(m_f, heldout["sspe_waves"], heldout["sspe_phys"], device, t_f, tta=True, class_bias=b_f)
            ho_n_f, _ = _predict_torch_model(m_f, heldout["non_waves"], heldout["non_phys"], device, t_f, tta=True, class_bias=b_f)
            ens_sspe_probs.append(ho_s_f)
            ens_non_probs.append(ho_n_f)

            ho_metrics = _evaluate_probs_on_heldout(ho_s_f, ho_sl_f, ho_n_f, heldout, threshold=0.50)
            row = {
                "fold": fold_idx,
                "weights": ckpt_path,
                "temperature": round(t_f, 4),
                "val_sspe_f1": round(va_f1, 4),
                "val_4cls_acc": round(va_acc, 4),
                "val_ece": round(float(va_cal["ece"]), 4),
                **ho_metrics,
            }
            fold_rows.append(row)
            logger.info(
                "  Fold %d -> Val F1=%.4f | Held-Out PR-AUC=%.4f | ROC-AUC=%.4f | ECE=%.4f | Non-SSPE Spec=%.2f%%",
                fold_idx, va_f1, row["sspe_pr_auc"], row["sspe_roc_auc"], row["sspe_ece"],
                row["non_sspe_mean_rec_spec"] * 100.0,
            )
            del m_f
            gc.collect()

        # Summary Mean +- SD across all 5 folds + 5-Fold Probability Ensemble
        metric_keys = [
            "val_sspe_f1", "val_4cls_acc", "val_ece",
            "sspe_pr_auc", "sspe_roc_auc", "sspe_window_f1", "sspe_window_sens",
            "sspe_med_tp_prob", "sspe_ece", "sspe_brier",
            "non_sspe_mean_rec_spec", "non_sspe_min_rec_spec", "non_sspe_4cls_acc",
            "global_61eeg_window_pr_auc", "global_61eeg_window_roc_auc",
        ]
        summary_mean_sd = {
            k: {
                "mean": round(float(np.mean([r[k] for r in fold_rows])), 4),
                "sd": round(float(np.std([r[k] for r in fold_rows], ddof=1)), 4),
                "min": round(float(np.min([r[k] for r in fold_rows])), 4),
                "max": round(float(np.max([r[k] for r in fold_rows])), 4),
            }
            for k in metric_keys
        }

        ens_s = np.mean(ens_sspe_probs, axis=0).astype(np.float32)
        ens_n = np.mean(ens_non_probs, axis=0).astype(np.float32)
        ens_metrics = _evaluate_probs_on_heldout(ens_s, None, ens_n, heldout, threshold=0.50)

        results["five_fold_cv"] = {
            "folds": fold_rows,
            "summary_mean_sd": summary_mean_sd,
            "five_fold_ensemble": ens_metrics,
        }
        out_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info("Saved complete Ablation + 5-Fold CV report to %s", out_json_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
