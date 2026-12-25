"""Training pipeline for 4-Class 14D Multimodal FiLM-Gated RadermeckerTransformer (v3.0)."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import multiprocessing
import os
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import butter, sosfiltfilt
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler
from tqdm import tqdm

from sspe_core.biophysics import (
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.checkpoint import build_signal_config_from_meta, load_checkpoint, save_checkpoint
from sspe_core.config import CLASS_MAP, CLASS_NAMES_4, ModelConfig, SignalConfig
from sspe_core.mimic_benchmarks import build_mimic_suite, generate_artifact_battery_eeg
from sspe_core.model import FocalLoss, RadermeckerTransformer
from sspe_core.preprocessing import (
    build_patient_split_manifest,
    fast_block_max_sieve,
    load_and_preprocess_edf,
    parse_bids_events,
    preprocess_mimic_array,
)
from sspe_core.utils import (
    configure_logging,
    deduplicate_edf_paths,
    extract_visit_metadata,
    set_seed,
)


class SSPETrainingDataset(Dataset):
    """In-memory float32 EEG window + 14D FiLM physics dataset."""

    def __init__(
        self,
        waveforms: np.ndarray,
        physics: np.ndarray,
        labels: np.ndarray,
        patient_ids: np.ndarray,
    ) -> None:
        self.waveforms = torch.from_numpy(np.ascontiguousarray(waveforms, dtype=np.float32))
        self.physics = torch.from_numpy(np.ascontiguousarray(physics, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
        self.patient_ids = torch.from_numpy(np.ascontiguousarray(patient_ids, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.waveforms[idx], self.physics[idx], self.labels[idx], self.patient_ids[idx]


class StratifiedSSPEEpochSampler(Sampler[int]):
    """
    Yields all minority-class indices (classes 1, 2, 3 — optionally repeating rare
    gold-human Artifact/Background indices up to 3x) plus a fresh random subset of
    up to `sspe_per_epoch` Class 0 (SSPE) indices every epoch.
    """

    def __init__(
        self,
        labels: np.ndarray,
        sspe_per_epoch: int,
        extra_repeat_mask: np.ndarray | None = None,
        extra_repeats: int = 2,
        max_samples: int = 0,
        seed: int = 42,
    ) -> None:
        self.labels = np.asarray(labels, dtype=np.int64)
        self.sspe_idx = np.where(self.labels == 0)[0]
        self.other_idx = np.where(self.labels != 0)[0]
        if extra_repeat_mask is not None and extra_repeats > 0:
            rep_idx = np.where((self.labels != 0) & np.asarray(extra_repeat_mask, dtype=bool))[0]
            if rep_idx.size > 0:
                self.other_idx = np.concatenate([self.other_idx] + [rep_idx] * int(extra_repeats))
        self.sspe_per_epoch = int(sspe_per_epoch)
        self.max_samples = max(0, int(max_samples))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        n_sspe = (
            min(self.sspe_per_epoch, len(self.sspe_idx))
            if self.sspe_per_epoch > 0
            else len(self.sspe_idx)
        )
        raw_len = int(n_sspe + len(self.other_idx))
        if self.max_samples > 0:
            return min(raw_len, self.max_samples)
        return raw_len

    def __iter__(self):
        if self.sspe_per_epoch > 0 and len(self.sspe_idx) > self.sspe_per_epoch:
            chosen_sspe = self.rng.choice(self.sspe_idx, size=self.sspe_per_epoch, replace=False)
        else:
            chosen_sspe = self.sspe_idx
        combined = np.concatenate([chosen_sspe, self.other_idx])
        self.rng.shuffle(combined)
        if self.max_samples > 0 and len(combined) > self.max_samples:
            combined = combined[: self.max_samples]
        return iter(combined.tolist())


def augment_batch(
    x_batch: torch.Tensor,
    phys_batch: torch.Tensor,
    model: RadermeckerTransformer,
    p_polarity: float = 0.5,
    p_scale: float = 0.5,
    p_drop: float = 0.25,
    p_noise: float = 0.5,
    fs: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply FiLM-synchronized, vectorized EEG augmentations strictly on device for 14D physics:

    1. Polarity inversion (`p_polarity`): invariant across all 14 FiLM features.
    2. Mild amplitude jitter (`p_scale`, [0.85, 1.15]): rescales `x` and updates
       `f0` (`scaled_absolute_v`) and `f1` (`relative_amplitude`) identically before
       FiLM log1p + z-score standardization.
    3. Safe channel dropout (`p_drop`, 1-3 channels):
       - Skips channel dropout on focal electrode-pop samples (`f9 > log1p(3.0)`) so
         `ELECT_POP` artifacts retain their exact focal peak/ratio signature.
       - Zeros dropped channels and resets Cz-dependent (`f2, f3, f7`), C3/C4-dependent
         (`f6`), and EOG-dependent (`f10`, when BOTH Fp1 & Fp2 or all posterior channels
         are dropped) physics to `phys_mean` (outside `_LOG1P_INDICES=(0, 1, 5)`, raw
         `phys_mean` maps directly to standardized 0.0).
    4. Band-limited additive noise (`p_noise`, 0.5-30 Hz FFT bandpass, sigma=0.03),
       keeping dropped channels at 0.0.
    """
    x = x_batch.clone()
    phys = phys_batch.clone()
    bsz, n_ch, n_samp = x.shape
    dev = x.device
    dtype = x.dtype

    # 1. Polarity inversion
    if p_polarity > 0.0:
        inv_mask = torch.rand(bsz, 1, 1, device=dev) < p_polarity
        x = torch.where(inv_mask, -x, x)

    # 2. Mild gain jitter matched in f0 and f1
    if p_scale > 0.0:
        apply_s = torch.rand(bsz, device=dev) < p_scale
        rand_s = 0.85 + 0.30 * torch.rand(bsz, device=dev, dtype=dtype)
        scale = torch.where(apply_s, rand_s, torch.ones(bsz, device=dev, dtype=dtype))
        x = x * scale.view(bsz, 1, 1)
        phys[:, 0] = phys[:, 0] * scale
        phys[:, 1] = phys[:, 1] * scale

    # 3. Vectorized per-sample channel dropout (zero CPU-GPU sync)
    drop_mask: torch.Tensor | None = None
    if p_drop > 0.0 and n_ch >= 6:
        drop_sample = torch.rand(bsz, device=dev) < p_drop
        if phys.shape[1] > 9:
            # Skip channel dropout on focal electrode-pop samples so f9 remains truthful
            is_pop = phys[:, 9] > math.log1p(3.0)
            drop_sample = drop_sample & (~is_pop)
        n_drop = torch.where(
            drop_sample,
            torch.randint(1, min(4, n_ch), (bsz,), device=dev),
            torch.zeros(bsz, dtype=torch.long, device=dev),
        )
        scores = torch.rand(bsz, n_ch, device=dev)
        perm = scores.argsort(dim=1)
        drop_mask = perm < n_drop.unsqueeze(1)
        x = x.masked_fill(drop_mask.unsqueeze(-1), 0.0)

        if hasattr(model, "film_gating") and hasattr(model.film_gating, "phys_mean"):
            phys_mean = model.film_gating.phys_mean.to(device=dev, dtype=dtype)
            cz_dropped = drop_mask[:, 9]
            c3_c4_dropped = drop_mask[:, 8] | drop_mask[:, 10]
            # Indices 2, 3, 6, 7, 10 are outside FiLMLayer._LOG1P_INDICES=(0, 1, 5),
            # so raw phys_mean[idx] maps directly to standardized z-score 0.0.
            for feat_idx in (2, 3, 7):
                phys[:, feat_idx] = torch.where(cz_dropped, phys_mean[feat_idx], phys[:, feat_idx])
            phys[:, 6] = torch.where(c3_c4_dropped, phys_mean[6], phys[:, 6])

            if phys.shape[1] >= 14:
                # Frontal EOG ratio uses max(|Fp1|, |Fp2|), so it is only invalidated when both are dropped
                fp_dropped = drop_mask[:, 0] & drop_mask[:, 1]
                post_all_dropped = drop_mask[:, [13, 14, 15, 17, 18]].all(dim=1)
                eog_invalid = fp_dropped | post_all_dropped
                phys[:, 10] = torch.where(eog_invalid, phys_mean[10], phys[:, 10])

    # 4. Band-limited additive noise (0.5 - 30 Hz via on-device FFT mask, sigma=0.03)
    if p_noise > 0.0:
        white = torch.randn(bsz, n_ch, n_samp, device=dev, dtype=torch.float32)
        freqs = torch.fft.rfftfreq(n_samp, d=1.0 / float(fs), device=dev)
        bp_mask = (freqs >= 0.5) & (freqs <= 30.0)
        keep_frac = bp_mask.float().mean().clamp(min=1e-6)
        spec = torch.fft.rfft(white, dim=-1) * bp_mask.view(1, 1, -1)
        bp_noise = torch.fft.irfft(spec, n=n_samp, dim=-1).to(dtype=dtype)
        bp_noise = bp_noise * (0.03 / torch.sqrt(keep_frac).to(dtype=dtype))
        apply_n = (torch.rand(bsz, 1, 1, device=dev) < p_noise).to(dtype=dtype)
        x = x + bp_noise * apply_n
        if drop_mask is not None:
            x = x.masked_fill(drop_mask.unsqueeze(-1), 0.0)

    return x, phys


def _intervals_overlap(
    start_sec: float,
    end_sec: float,
    intervals: list[tuple[float, float]],
) -> bool:
    """Return True if [start_sec, end_sec] overlaps any [a, b] interval."""
    return any(start_sec < b and end_sec > a for a, b in intervals)


def _clamp_centered_start(center_sec: float, fs: int, win_len: int, n_samples: int) -> int:
    s = int(round((center_sec - 0.5 * (win_len / float(fs))) * fs))
    return max(0, min(s, n_samples - win_len))


def _select_recording_windows(
    events_df: pd.DataFrame,
    data_uv: np.ndarray,
    cfg: SignalConfig,
    rng: np.random.Generator,
    max_sspe_per_rec: int = 60,
    max_bg_per_rec: int = 48,
    max_art_per_rec: int = 60,
    seizure_slide_sec: float = 1.5,
    mimic_burst_min_stride_sec: float = 2.0,
    only_photic_non_sspe: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zero-contamination 4-class window mining from verified BIDS TSV intervals:
    - Skip `label == -1` (`AMBIGUOUS_SKIP` / `JERK` / unknown).
    - Class 0 (`SSPE`): centered on verified SSPE bursts (capped at `max_sspe_per_rec`).
    - Class 3 (`NON_SSPE_NEURO`): when `only_photic_non_sspe=True` (for `auto_labels/`),
      ingest ONLY `PHOTIC` rows as Class 3 and treat other `NON_SSPE_NEURO` heuristic rows
      as exclusion zones; otherwise ingest all Class 3 rows (seizures + mimics).
    - Class 1 (`ARTIFACT`): balanced across artifact subtypes; short artifacts check core
      center overlap so human-labeled artifacts between bursts are preserved.
    - Class 2 (`BACKGROUND`): STRICTLY from verified `label == 2` intervals only (never random
      unlabeled); for short inter-burst human `Background` rows (< 8s), checks core interval
      around `center` so inter-burst clinical background is preserved!
    """
    fs = int(cfg.fs)
    win_len = int(cfg.window_samples)
    win_sec = float(cfg.window_sec)
    n_samples = int(data_uv.shape[1])

    if n_samples < win_len:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    sspe_df = events_df[events_df["label"] == 0]
    art_df = events_df[events_df["label"] == 1]
    bg_df = events_df[events_df["label"] == 2]
    all_ns_df = events_df[events_df["label"] == 3]
    if only_photic_non_sspe:
        photic_mask = all_ns_df["raw_trial_type"].astype(str).str.upper().str.contains("PHOTIC", na=False)
        non_sspe_df = all_ns_df[photic_mask]
        vetoed_ns_df = all_ns_df[~photic_mask]
    else:
        non_sspe_df = all_ns_df
        vetoed_ns_df = all_ns_df.iloc[0:0]
    skip_df = events_df[events_df["label"] == -1]

    # Exact event intervals (for core-center overlap checks on short inter-burst rows)
    sspe_core = [
        (float(r["onset"]), max(float(r["end"]), float(r["onset"]) + 0.1))
        for _, r in sspe_df.iterrows()
    ]
    ns_core = [
        (float(r["onset"]), max(float(r["end"]), float(r["onset"]) + 0.1))
        for _, r in all_ns_df.iterrows()
    ]
    ambig_core = [
        (float(r["onset"]), max(float(r["end"]), float(r["onset"]) + 0.1))
        for _, r in skip_df.iterrows()
        if any(tok in str(r["raw_trial_type"]).upper() for tok in ("AMBIGUOUS", "JERK", "BAD_ACQ", "SKIP"))
    ] + [
        (float(r["onset"]), max(float(r["end"]), float(r["onset"]) + 0.1))
        for _, r in vetoed_ns_df.iterrows()
    ]
    art_core = [
        (float(r["onset"]), max(float(r["end"]), float(r["onset"]) + 0.1))
        for _, r in art_df.iterrows()
    ]

    sspe_strict = [(a - 1.5, b + 1.5) for a, b in sspe_core]
    non_sspe_strict = [(a - 1.0, b + 1.0) for a, b in ns_core]
    ambig_strict = [(a - 1.0, b + 1.0) for a, b in ambig_core]
    art_strict = [(a - 0.5, b + 0.5) for a, b in art_core]
    bg_excl = sspe_strict + non_sspe_strict + ambig_strict + art_strict
    bg_core_excl = sspe_core + ns_core + ambig_core + art_core

    selected_by_start: dict[int, int] = {}

    # 1. Class 0: Verified SSPE bursts (evenly subsampled if > max_sspe_per_rec)
    sspe_starts: list[int] = []
    for _, row in sspe_df.iterrows():
        s = _clamp_centered_start(float(row["center"]), fs, win_len, n_samples)
        w_start, w_end = s / float(fs), (s + win_len) / float(fs)
        if not _intervals_overlap(w_start, w_end, non_sspe_strict):
            sspe_starts.append(s)
    if sspe_starts:
        uniq_sspe = sorted(set(sspe_starts))
        if max_sspe_per_rec > 0 and len(uniq_sspe) > max_sspe_per_rec:
            pick_idx = np.linspace(0, len(uniq_sspe) - 1, max_sspe_per_rec, dtype=int)
            uniq_sspe = [uniq_sspe[i] for i in pick_idx]
        for s in uniq_sspe:
            selected_by_start[s] = 0

    # 2. Class 3: NON_SSPE_NEURO (seizures, PHOTIC, CJD GPDs, 3Hz Absence, Focal LPDs, Triphasic, Burst-Supp)
    min_stride_samps = max(1, int(round(mimic_burst_min_stride_sec * fs)))
    last_start_by_type: dict[str, int] = {}
    slide_step_samps = max(1, int(round(seizure_slide_sec * fs)))

    for _, row in non_sspe_df.iterrows():
        onset_s = float(row["onset"])
        dur_s = max(float(row["duration"]), 0.0)
        end_s = onset_s + dur_s
        raw_tt = str(row["raw_trial_type"]).upper()

        if dur_s > 3.0:
            # Active window sliding over seizure / multi-second mimic trains
            s_lo = max(0, int(round((onset_s - 1.0) * fs)))
            s_hi = min(n_samples - win_len, int(round((end_s + 1.0) * fs)) - win_len)
            if dur_s < win_sec:
                c_s = _clamp_centered_start(float(row["center"]), fs, win_len, n_samples)
                candidates_s = [c_s]
                for delta in (-slide_step_samps, slide_step_samps):
                    cand = max(0, min(c_s + delta, n_samples - win_len))
                    if cand not in candidates_s:
                        candidates_s.append(cand)
            else:
                s_lo = max(0, min(int(round((onset_s - 1.0) * fs)), n_samples - win_len))
                s_hi = max(s_lo, min(n_samples - win_len, int(round((end_s + 1.0) * fs)) - win_len))
                candidates_s = list(range(s_lo, s_hi + 1, slide_step_samps))
                if s_hi > s_lo and (not candidates_s or candidates_s[-1] != s_hi):
                    candidates_s.append(s_hi)

            for s in candidates_s:
                w_start, w_end = s / float(fs), (s + win_len) / float(fs)
                if not _intervals_overlap(w_start, w_end, sspe_strict):
                    selected_by_start[s] = 3
        else:
            s = _clamp_centered_start(float(row["center"]), fs, win_len, n_samples)
            prev_s = last_start_by_type.get(raw_tt, -10**9)
            if s - prev_s < min_stride_samps:
                continue
            w_start, w_end = s / float(fs), (s + win_len) / float(fs)
            if not _intervals_overlap(w_start, w_end, sspe_strict):
                selected_by_start[s] = 3
                last_start_by_type[raw_tt] = s

    # 3. Class 1: Artifacts (stratified across subtypes if > max_art_per_rec)
    art_candidates: dict[str, list[int]] = {}
    for _, row in art_df.iterrows():
        onset_s = float(row["onset"])
        dur_s = max(float(row["duration"]), 0.0)
        raw_tt = str(row["raw_trial_type"]).upper()
        if dur_s <= win_sec:
            s = _clamp_centered_start(float(row["center"]), fs, win_len, n_samples)
            starts_here = [s]
        else:
            start_samp = max(0, int(round(onset_s * fs)))
            end_samp = min(n_samples, int(round((onset_s + dur_s) * fs)))
            starts_here = list(range(start_samp, max(start_samp + 1, end_samp - win_len + 1), win_len // 2))
            if not starts_here and start_samp + win_len <= n_samples:
                starts_here = [start_samp]

        for s in starts_here:
            w_start, w_end = s / float(fs), (s + win_len) / float(fs)
            w_mid = 0.5 * (w_start + w_end)
            core_lo, core_hi = w_mid - 0.75, w_mid + 0.75
            if (
                s not in selected_by_start
                and not _intervals_overlap(core_lo, core_hi, sspe_core)
                and not _intervals_overlap(core_lo, core_hi, ns_core)
                and not _intervals_overlap(core_lo, core_hi, ambig_core)
            ):
                art_candidates.setdefault(raw_tt, []).append(s)

    if art_candidates:
        all_art_flat: list[tuple[str, int]] = []
        per_type_cap = max(4, max_art_per_rec // max(len(art_candidates), 1))
        for raw_tt, s_list in sorted(art_candidates.items()):
            uniq = sorted(set(s_list))
            if len(uniq) > per_type_cap:
                pick_idx = np.linspace(0, len(uniq) - 1, per_type_cap, dtype=int)
                uniq = [uniq[i] for i in pick_idx]
            for s in uniq:
                all_art_flat.append((raw_tt, s))
        if len(all_art_flat) > max_art_per_rec:
            rng.shuffle(all_art_flat)
            all_art_flat = all_art_flat[:max_art_per_rec]
        for _, s in all_art_flat:
            if s not in selected_by_start:
                selected_by_start[s] = 1

    # 4. Class 2: Verified BACKGROUND intervals ONLY (zero random unlabeled mining)
    bg_candidates: list[int] = []
    for _, row in bg_df.iterrows():
        onset_s = float(row["onset"])
        dur_s = max(float(row["duration"]), 0.0)
        if dur_s < win_sec:
            # Preserve verified short inter-burst human Background rows (<8s) if their core center
            # is clear of SSPE / Non-SSPE / Artifact / Ambiguous events.
            c_sec = float(row["center"])
            s = _clamp_centered_start(c_sec, fs, win_len, n_samples)
            core_lo = max(onset_s, c_sec - 0.75)
            core_hi = min(onset_s + max(dur_s, 0.2), c_sec + 0.75)
            if core_hi <= core_lo:
                core_lo, core_hi = c_sec - 0.25, c_sec + 0.25
            if s not in selected_by_start and not _intervals_overlap(core_lo, core_hi, bg_core_excl):
                bg_candidates.append(s)
        else:
            start_samp = max(0, int(round(onset_s * fs)))
            end_samp = min(n_samples, int(round((onset_s + dur_s) * fs)))
            step_bg = max(win_len // 2, 1)
            for s in range(start_samp, end_samp - win_len + 1, step_bg):
                w_start, w_end = s / float(fs), (s + win_len) / float(fs)
                if s not in selected_by_start and not _intervals_overlap(w_start, w_end, bg_excl):
                    bg_candidates.append(s)

    if bg_candidates:
        uniq_bg = sorted(set(bg_candidates))
        if len(uniq_bg) > max_bg_per_rec:
            pick_idx = np.linspace(0, len(uniq_bg) - 1, max_bg_per_rec, dtype=int)
            uniq_bg = [uniq_bg[i] for i in pick_idx]
        for s in uniq_bg:
            if s not in selected_by_start:
                win = data_uv[:, s : s + win_len]
                max_ch = np.max(np.abs(win), axis=1)
                ptp_ch = np.ptp(win, axis=1)
                good = (max_ch <= cfg.broken_channel_uv) & (ptp_ch > cfg.flat_channel_std_uv)
                if int(np.sum(~good)) < 8 and np.any(good):
                    selected_by_start[s] = 2

    if not selected_by_start:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    ordered_starts = sorted(selected_by_start.keys())
    ordered_labels = [selected_by_start[s] for s in ordered_starts]
    return np.asarray(ordered_starts, dtype=np.int64), np.asarray(ordered_labels, dtype=np.int64)


def _extract_array_windows(
    data_uv: np.ndarray,
    events_df: pd.DataFrame,
    cfg: SignalConfig,
    rng: np.random.Generator,
    emg_hf_rms_uv: np.ndarray | None = None,
    max_sspe_per_rec: int = 100,
    max_bg_per_rec: int = 32,
    max_art_per_rec: int = 60,
    seizure_slide_sec: float = 1.5,
    mimic_burst_min_stride_sec: float = 2.0,
    only_photic_non_sspe: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 14D FiLM features and return `(waves_f32, phys_14d_f32, labels_i64)`."""
    n_channels = int(data_uv.shape[0])
    cwt_summaries = precompute_recording_cwt_summaries(data_uv, cfg=cfg)
    ctx_summaries = precompute_recording_context_features(
        data_uv, cfg=cfg, emg_hf_rms_uv=emg_hf_rms_uv
    )
    starts, win_labels = _select_recording_windows(
        events_df=events_df,
        data_uv=data_uv,
        cfg=cfg,
        rng=rng,
        max_sspe_per_rec=max_sspe_per_rec,
        max_bg_per_rec=max_bg_per_rec,
        max_art_per_rec=max_art_per_rec,
        seizure_slide_sec=seizure_slide_sec,
        mimic_burst_min_stride_sec=mimic_burst_min_stride_sec,
        only_photic_non_sspe=only_photic_non_sspe,
    )
    if starts.size == 0:
        return (
            np.empty((0, n_channels, int(cfg.window_samples)), dtype=np.float32),
            np.empty((0, 14), dtype=np.float32),
            np.empty(0, dtype=np.int64),
        )

    feats = extract_window_features_batch(
        data_uv=data_uv,
        start_indices=starts,
        cwt_summaries=cwt_summaries,
        cfg=cfg,
        context_summaries=ctx_summaries,
    )
    good_mask = feats["good_mask"]
    good_counts = np.sum(good_mask, axis=1)
    broken_counts = n_channels - good_counts
    valid_win = (good_counts > 0) & (broken_counts < 8)
    if not np.any(valid_win):
        return (
            np.empty((0, n_channels, int(cfg.window_samples)), dtype=np.float32),
            np.empty((0, 14), dtype=np.float32),
            np.empty(0, dtype=np.int64),
        )

    waves = feats["norm_wins"][valid_win].astype(np.float32, copy=False)
    phys = np.nan_to_num(
        feats["physics_14d"][valid_win], nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32, copy=False)
    labels = win_labels[valid_win].astype(np.int64, copy=False)
    return waves, phys, labels


def _resolve_splits_from_manifests(
    manifest_path: str,
    fold: int,
    cv_folds: int,
    data_dir: str,
    seed: int,
    logger: Any,
) -> tuple[set[str], set[str], set[str]]:
    """
    Resolve zero-leakage `(train_patients, val_patients, test_patients_all)` from either
    `splits/autolabel_manifest.json` (plus its `base_split_manifest`) or
    `splits/patient_split_manifest.json`.
    """
    if not os.path.exists(manifest_path):
        fallback_path = os.path.join("splits", "patient_split_manifest.json")
        if manifest_path != fallback_path and os.path.exists(fallback_path):
            logger.warning("Manifest '%s' not found; falling back to '%s'.", manifest_path, fallback_path)
            manifest_path = fallback_path
        else:
            logger.info("Generating patient split manifest at %s ...", fallback_path)
            build_patient_split_manifest(
                train_dir=data_dir,
                output_path=fallback_path,
                n_splits=cv_folds,
                seed=seed,
            )
            manifest_path = fallback_path

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    logger.info("Loaded split manifest: %s", manifest_path)

    if "autolabel_train_patients" in manifest:
        base_path = manifest.get("base_split_manifest") or os.path.join(
            "splits", "patient_split_manifest.json"
        )
        if not os.path.exists(base_path):
            base_path = os.path.join("splits", "patient_split_manifest.json")
        with open(base_path, "r", encoding="utf-8") as f:
            base_manifest = json.load(f)

        folds = base_manifest.get("folds", [])
        fold_entry = next((fd for fd in folds if int(fd["fold"]) == fold), None)
        if fold_entry is None:
            raise ValueError(
                f"Fold {fold} not found in base manifest '{base_path}' "
                f"(available: {[fd.get('fold') for fd in folds]})."
            )

        human_tr = {str(p) for p in fold_entry["train_patients"]}
        human_va = {str(p) for p in fold_entry["val_patients"]}
        test_all = (
            {str(p) for p in manifest.get("test_patients_all", [])}
            | {str(p) for p in manifest.get("test_patients_human", [])}
            | {str(p) for p in manifest.get("test_patients_unlabeled_extra", [])}
            | {str(p) for p in base_manifest.get("test_patients", [])}
        )
        extra_auto = sorted(
            {str(p) for p in manifest.get("autolabel_train_patients", [])}
            - human_tr
            - human_va
            - test_all
        )
        eff_folds = max(2, int(cv_folds))
        extra_va = {p for i, p in enumerate(extra_auto) if (i % eff_folds) == (fold % eff_folds)}
        extra_tr = set(extra_auto) - extra_va

        train_patients = (human_tr | extra_tr) - test_all
        val_patients = (human_va | extra_va) - test_all
    else:
        folds = manifest.get("folds", [])
        fold_entry = next((fd for fd in folds if int(fd["fold"]) == fold), None)
        if fold_entry is None:
            raise ValueError(
                f"Fold {fold} not found in manifest '{manifest_path}' "
                f"(available: {[fd.get('fold') for fd in folds]})."
            )
        test_all = {str(p) for p in manifest.get("test_patients", [])}
        train_patients = {str(p) for p in fold_entry["train_patients"]} - test_all
        val_patients = {str(p) for p in fold_entry["val_patients"]} - test_all

    if not train_patients.isdisjoint(val_patients):
        raise AssertionError("Data leakage detected: train_patients and val_patients overlap!")
    if not train_patients.isdisjoint(test_all) or not val_patients.isdisjoint(test_all):
        raise AssertionError("Data leakage detected: test_patients_all overlap train/val!")

    return train_patients, val_patients, test_all


def compile_split_datasets(
    data_dir: str,
    labels_dir: str,
    benchmark_manifest_path: str,
    train_patients: set[str],
    val_patients: set[str],
    test_patients_all: set[str],
    cfg: SignalConfig,
    seed: int,
    logger: Any,
    include_benchmarks: bool = True,
    include_mimics: bool = True,
    human_train_patients: set[str] | None = None,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, int],
]:
    """
    Extract 14D FiLM features and float32 waveforms across:
    1) `data/train` EDFs + BIDS TSVs from `labels_dir` (strictly excluding `test_patients_all`)
    2) `train_epilepsy` & `train_control` from `benchmark_manifest.json`
    3) `build_mimic_suite(split="train")` (disjoint train vs val seeds).
    """
    rng = np.random.default_rng(seed)
    n_channels = len(cfg.standard_10_20)
    win_len = int(cfg.window_samples)

    buckets: dict[str, dict[str, list[Any]]] = {
        "train": {"waves": [], "phys": [], "labels": [], "pat_names": []},
        "val": {"waves": [], "phys": [], "labels": [], "pat_names": []},
    }

    def _append_bucket(
        split_name: str,
        waves: np.ndarray,
        phys: np.ndarray,
        labels: np.ndarray,
        pat_tag: str,
    ) -> None:
        if labels.size == 0:
            return
        buckets[split_name]["waves"].append(waves)
        buckets[split_name]["phys"].append(phys)
        buckets[split_name]["labels"].append(labels)
        buckets[split_name]["pat_names"].extend([pat_tag] * int(labels.shape[0]))

    human_train_patients = human_train_patients or set()
    # 1. Human & Auto-Labeled Clinical Recordings
    edf_paths = deduplicate_edf_paths(data_dir)
    if not edf_paths:
        raise FileNotFoundError(f"No EDF files found in '{data_dir}'.")

    eff_labels_dir = labels_dir if (labels_dir and os.path.isdir(labels_dir)) else data_dir
    if eff_labels_dir != labels_dir:
        logger.warning("Labels dir '%s' missing; using '%s'.", labels_dir, eff_labels_dir)

    for edf_path in edf_paths:
        stem_base = os.path.splitext(os.path.basename(edf_path))[0]
        tsv_path = os.path.join(eff_labels_dir, f"{stem_base}_events.tsv")
        if not os.path.exists(tsv_path):
            continue

        visit_meta = extract_visit_metadata(edf_path)
        pat_id = str(visit_meta["patient_id"])
        if pat_id in test_patients_all:
            raise AssertionError(f"Leakage guard tripped: test patient '{pat_id}' had TSV in '{eff_labels_dir}'!")
        if pat_id in train_patients:
            split_name = "train"
        elif pat_id in val_patients:
            split_name = "val"
        else:
            continue

        try:
            events_df = parse_bids_events(tsv_path)
            data_uv, meta = load_and_preprocess_edf(edf_path, cfg=cfg)
        except Exception as exc:
            logger.warning("Skipping %s (%s): %s", os.path.basename(edf_path), pat_id, exc)
            continue

        try:
            waves, phys, labels = _extract_array_windows(
                data_uv=data_uv,
                events_df=events_df,
                cfg=cfg,
                rng=rng,
                emg_hf_rms_uv=meta.get("emg_hf_rms_uv"),
                max_sspe_per_rec=60,
                max_bg_per_rec=48,
                max_art_per_rec=60,
                only_photic_non_sspe=True,
            )
            _append_bucket(split_name, waves, phys, labels, pat_tag=pat_id)
            if labels.size > 0:
                c = [int(np.sum(labels == k)) for k in range(4)]
                logger.info(
                    "[%s] %-18s (%-10s) | SSPE=%3d Art=%3d BG=%3d NonSSPE=%2d",
                    split_name.upper(),
                    os.path.basename(edf_path),
                    pat_id,
                    c[0],
                    c[1],
                    c[2],
                    c[3],
                )
        finally:
            del data_uv
            gc.collect()

    # 2. Real Epilepsy & Healthy Control Benchmarks (train_epilepsy & train_control ONLY)
    if include_benchmarks and os.path.exists(benchmark_manifest_path):
        with open(benchmark_manifest_path, "r", encoding="utf-8") as f:
            bm = json.load(f)
        bm_splits = bm.get("splits", {})

        for edf_path in bm_splits.get("train_epilepsy", []):
            if not os.path.exists(edf_path):
                continue
            tsv_path = f"{os.path.splitext(edf_path)[0]}_events.tsv"
            if not os.path.exists(tsv_path):
                continue
            try:
                events_df = parse_bids_events(tsv_path)
                data_uv, meta = load_and_preprocess_edf(edf_path, cfg=cfg)
                waves, phys, labels = _extract_array_windows(
                    data_uv=data_uv,
                    events_df=events_df,
                    cfg=cfg,
                    rng=rng,
                    emg_hf_rms_uv=meta.get("emg_hf_rms_uv"),
                    max_bg_per_rec=40,
                    max_art_per_rec=40,
                    seizure_slide_sec=1.5,
                )
                # Also mine high-amplitude interictal sieve windows (>=120 uV, clear of seizure) as Class 2 BACKGROUND
                # so PN06-5 / PN12-3 style benign interictal transients never trigger false SSPE alerts.
                seizure_excl = [
                    (float(r["onset"]) - 8.0, max(float(r["end"]), float(r["onset"]) + 0.1) + 8.0)
                    for _, r in events_df[events_df["label"] == 3].iterrows()
                ]
                sieve_idx = fast_block_max_sieve(
                    data_uv,
                    window_samples=cfg.window_samples,
                    step_samples=cfg.fs * 2,
                    broken_uv=float(cfg.broken_channel_uv),
                    amp_threshold_uv=120.0,
                    flat_std_uv=float(cfg.flat_channel_std_uv),
                )
                interictal_starts = [
                    int(s)
                    for s in sieve_idx
                    if not _intervals_overlap(
                        s / float(cfg.fs),
                        (s + cfg.window_samples) / float(cfg.fs),
                        seizure_excl,
                    )
                ]
                if len(interictal_starts) > 60:
                    pick_i = np.linspace(0, len(interictal_starts) - 1, 60, dtype=int)
                    interictal_starts = [interictal_starts[i] for i in pick_i]
                if interictal_starts:
                    cwt_s = precompute_recording_cwt_summaries(data_uv, cfg=cfg)
                    ctx_s = precompute_recording_context_features(
                        data_uv, cfg=cfg, emg_hf_rms_uv=meta.get("emg_hf_rms_uv")
                    )
                    feats_i = extract_window_features_batch(
                        data_uv,
                        np.asarray(interictal_starts, dtype=np.int64),
                        cwt_s,
                        cfg=cfg,
                        context_summaries=ctx_s,
                    )
                    g_cnt = np.sum(feats_i["good_mask"], axis=1)
                    valid_i = (g_cnt > 0) & ((data_uv.shape[0] - g_cnt) < 8)
                    if np.any(valid_i):
                        w_i = feats_i["norm_wins"][valid_i].astype(np.float32, copy=False)
                        p_i = np.nan_to_num(
                            feats_i["physics_14d"][valid_i], nan=0.0, posinf=0.0, neginf=0.0
                        ).astype(np.float32, copy=False)
                        l_i = np.full(w_i.shape[0], 2, dtype=np.int64)
                        waves = np.concatenate([waves, w_i], axis=0)
                        phys = np.concatenate([phys, p_i], axis=0)
                        labels = np.concatenate([labels, l_i], axis=0)
                    del cwt_s, ctx_s, feats_i

                # pat_tag="__NON_COHORT__" so GRL does not erase Epilepsy vs SSPE boundary
                ep_bname = os.path.basename(edf_path).upper()
                ep_split = "val" if ep_bname.startswith("PN09") else "train"
                _append_bucket(ep_split, waves, phys, labels, pat_tag="__NON_COHORT__")
                c = [int(np.sum(labels == k)) for k in range(4)]
                logger.info(
                    "[%s-EPIL] %-16s | BG=%3d NonSSPE=%3d",
                    ep_split.upper(),
                    os.path.basename(edf_path),
                    c[2],
                    c[3],
                )
            finally:
                if "data_uv" in locals():
                    del data_uv
                gc.collect()

        for edf_path in bm_splits.get("train_control", []):
            if not os.path.exists(edf_path):
                continue
            tsv_path = f"{os.path.splitext(edf_path)[0]}_events.tsv"
            if not os.path.exists(tsv_path):
                continue
            bname = os.path.basename(edf_path).upper()
            # Hold out representative control/clinical subjects into val for realistic OOF calibration
            split_name = (
                "val"
                if (
                    bname.startswith("S005")
                    or bname.startswith("SUBJECT07")
                    or bname.startswith("H06")
                    or bname.startswith("S06")
                    or bname.startswith("AD_SUB-008")
                    or bname.startswith("FTD_SUB-071")
                    or bname.startswith("CTRL_SUB-040")
                )
                else "train"
            )
            try:
                events_df = parse_bids_events(tsv_path)
                data_uv, meta = load_and_preprocess_edf(edf_path, cfg=cfg)
                is_long_rec = data_uv.shape[1] > int(180 * cfg.fs)
                waves, phys, labels = _extract_array_windows(
                    data_uv=data_uv,
                    events_df=events_df,
                    cfg=cfg,
                    rng=rng,
                    emg_hf_rms_uv=meta.get("emg_hf_rms_uv"),
                    max_bg_per_rec=24 if is_long_rec else 12,
                    max_art_per_rec=24,
                )
                # Also mine high-amplitude (>=100 uV) control/neuropsychiatric sieve windows as Class 2 BACKGROUND
                # so prominent eye-blinks, posterior alpha bursts, and diffuse slowing never mimic SSPE.
                ctrl_sieve = fast_block_max_sieve(
                    data_uv,
                    window_samples=cfg.window_samples,
                    step_samples=cfg.fs * 2,
                    broken_uv=float(cfg.broken_channel_uv),
                    amp_threshold_uv=100.0,
                    flat_std_uv=float(cfg.flat_channel_std_uv),
                )
                if len(ctrl_sieve) > 25:
                    pick_c = np.linspace(0, len(ctrl_sieve) - 1, 25, dtype=int)
                    ctrl_sieve = ctrl_sieve[pick_c]
                if len(ctrl_sieve) > 0:
                    cwt_c = precompute_recording_cwt_summaries(data_uv, cfg=cfg)
                    ctx_c = precompute_recording_context_features(
                        data_uv, cfg=cfg, emg_hf_rms_uv=meta.get("emg_hf_rms_uv")
                    )
                    feats_c = extract_window_features_batch(
                        data_uv,
                        np.asarray(ctrl_sieve, dtype=np.int64),
                        cwt_c,
                        cfg=cfg,
                        context_summaries=ctx_c,
                    )
                    g_cnt = np.sum(feats_c["good_mask"], axis=1)
                    valid_c = (g_cnt > 0) & ((data_uv.shape[0] - g_cnt) < 8)
                    if np.any(valid_c):
                        w_c = feats_c["norm_wins"][valid_c].astype(np.float32, copy=False)
                        p_c = np.nan_to_num(
                            feats_c["physics_14d"][valid_c], nan=0.0, posinf=0.0, neginf=0.0
                        ).astype(np.float32, copy=False)
                        l_c = np.full(w_c.shape[0], 2, dtype=np.int64)
                        waves = np.concatenate([waves, w_c], axis=0)
                        phys = np.concatenate([phys, p_c], axis=0)
                        labels = np.concatenate([labels, l_c], axis=0)
                    del cwt_c, ctx_c, feats_c

                _append_bucket(split_name, waves, phys, labels, pat_tag="__NON_COHORT__")
                c = [int(np.sum(labels == k)) for k in range(4)]
                logger.info(
                    "[%s-CTRL] %-16s | Art=%2d BG=%2d",
                    split_name.upper(),
                    os.path.basename(edf_path),
                    c[1],
                    c[2],
                )
            finally:
                if "data_uv" in locals():
                    del data_uv
                gc.collect()

    # 3. Synthetic Biophysical Mimic Suite (strictly split="train", disjoint seeds for train vs val)
    if include_mimics:
        mimic_splits = (
            ("train", 1000, 180.0),
            ("val", 5000, 90.0),
        )
        for split_name, seed_off, dur_sec in mimic_splits:
            suite = build_mimic_suite(split="train", fs=cfg.fs, seed_offset=seed_off, duration_sec=dur_sec)
            for name, (raw_mimic_uv, raw_events_df) in suite.items():
                tmp_tsv_df = raw_events_df.copy()
                tmp_tsv_df["onset"] = pd.to_numeric(tmp_tsv_df["onset"], errors="coerce").fillna(0.0)
                tmp_tsv_df["duration"] = pd.to_numeric(tmp_tsv_df["duration"], errors="coerce").fillna(0.0)
                tmp_tsv_df["center"] = tmp_tsv_df["onset"] + tmp_tsv_df["duration"] / 2.0
                tmp_tsv_df["end"] = tmp_tsv_df["onset"] + tmp_tsv_df["duration"]
                from sspe_core.preprocessing import _classify_trial_type

                tmp_tsv_df["raw_trial_type"] = tmp_tsv_df["trial_type"].astype(str).str.strip()
                tmp_tsv_df["label"] = tmp_tsv_df["raw_trial_type"].str.upper().map(_classify_trial_type).astype(int)

                filt_uv, emg_rms = preprocess_mimic_array(raw_mimic_uv, cfg=cfg)
                waves, phys, labels = _extract_array_windows(
                    data_uv=filt_uv,
                    events_df=tmp_tsv_df,
                    cfg=cfg,
                    rng=rng,
                    emg_hf_rms_uv=emg_rms,
                    max_bg_per_rec=16,
                    max_art_per_rec=32,
                    seizure_slide_sec=2.0,
                    mimic_burst_min_stride_sec=2.0,
                )
                _append_bucket(split_name, waves, phys, labels, pat_tag="__NON_COHORT__")
                c = [int(np.sum(labels == k)) for k in range(4)]
                logger.info(
                    "[%s-MIMIC] %-24s | Art=%2d BG=%2d NonSSPE=%2d",
                    split_name.upper(),
                    name,
                    c[1],
                    c[2],
                    c[3],
                )
                del filt_uv, raw_mimic_uv
                gc.collect()

            # Extra artifact battery diversity in train (2 extra disjoint train seeds) so
            # blink/EMG/pop/movement artifacts are never confused with NON_SSPE_NEURO
            if split_name == "train":
                for extra_seed in (2097, 3097, 4097, 5097):
                    raw_ab_uv, ev_ab_list = generate_artifact_battery_eeg(
                        duration_sec=dur_sec, fs=cfg.fs, seed=extra_seed
                    )
                    tmp_ab_df = pd.DataFrame(ev_ab_list, columns=["onset", "duration", "trial_type"])
                    tmp_ab_df["onset"] = pd.to_numeric(tmp_ab_df["onset"], errors="coerce").fillna(0.0)
                    tmp_ab_df["duration"] = pd.to_numeric(tmp_ab_df["duration"], errors="coerce").fillna(0.0)
                    tmp_ab_df["center"] = tmp_ab_df["onset"] + tmp_ab_df["duration"] / 2.0
                    tmp_ab_df["end"] = tmp_ab_df["onset"] + tmp_ab_df["duration"]
                    tmp_ab_df["raw_trial_type"] = tmp_ab_df["trial_type"].astype(str).str.strip()
                    tmp_ab_df["label"] = tmp_ab_df["raw_trial_type"].str.upper().map(_classify_trial_type).astype(int)
                    filt_ab, emg_ab = preprocess_mimic_array(raw_ab_uv, cfg=cfg)
                    w_ab, p_ab, l_ab = _extract_array_windows(
                        data_uv=filt_ab,
                        events_df=tmp_ab_df,
                        cfg=cfg,
                        rng=rng,
                        emg_hf_rms_uv=emg_ab,
                        max_bg_per_rec=12,
                        max_art_per_rec=40,
                    )
                    _append_bucket("train", w_ab, p_ab, l_ab, pat_tag="__NON_COHORT__")
                    del filt_ab, raw_ab_uv
                    gc.collect()

    active_train_patients = sorted(
        {p for p in buckets["train"]["pat_names"] if p != "__NON_COHORT__"}
    )
    patient_map = {pat_id: idx for idx, pat_id in enumerate(active_train_patients)}

    def _pack(split_key: str, use_pat_map: bool) -> dict[str, np.ndarray]:
        b = buckets[split_key]
        if not b["waves"]:
            return {
                "waves": np.empty((0, n_channels, win_len), dtype=np.float32),
                "phys": np.empty((0, 14), dtype=np.float32),
                "labels": np.empty(0, dtype=np.int64),
                "pat_ids": np.empty(0, dtype=np.int64),
            }
        waves = np.concatenate(b["waves"], axis=0).astype(np.float32, copy=False)
        phys = np.concatenate(b["phys"], axis=0).astype(np.float32, copy=False)
        labels = np.concatenate(b["labels"], axis=0).astype(np.int64, copy=False)
        if use_pat_map:
            pat_ids = np.asarray(
                [patient_map.get(p, -1) for p in b["pat_names"]],
                dtype=np.int64,
            )
        else:
            pat_ids = np.full(labels.shape[0], -1, dtype=np.int64)
        return {"waves": waves, "phys": phys, "labels": labels, "pat_ids": pat_ids}

    train_data = _pack("train", use_pat_map=True)
    val_data = _pack("val", use_pat_map=False)
    return train_data, val_data, patient_map


def save_compiled_cache(
    cache_path: str,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    patient_map: dict[str, int],
    meta: dict[str, Any],
) -> None:
    """Save precompiled 14D training/validation tensors to a fast NPZ cache."""
    parent = os.path.dirname(os.path.abspath(cache_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez(
        cache_path,
        train_waves=train_data["waves"],
        train_phys=train_data["phys"],
        train_labels=train_data["labels"],
        train_pat_ids=train_data["pat_ids"],
        val_waves=val_data["waves"],
        val_phys=val_data["phys"],
        val_labels=val_data["labels"],
        val_pat_ids=val_data["pat_ids"],
        patient_map_json=np.array(json.dumps(patient_map)),
        meta_json=np.array(json.dumps(meta)),
    )


def load_compiled_cache(
    cache_path: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int], dict[str, Any]]:
    """Load precompiled 14D training/validation tensors from NPZ cache."""
    with np.load(cache_path, allow_pickle=False) as z:
        train_data = {
            "waves": z["train_waves"].astype(np.float32, copy=False),
            "phys": z["train_phys"].astype(np.float32, copy=False),
            "labels": z["train_labels"].astype(np.int64, copy=False),
            "pat_ids": z["train_pat_ids"].astype(np.int64, copy=False),
        }
        val_data = {
            "waves": z["val_waves"].astype(np.float32, copy=False),
            "phys": z["val_phys"].astype(np.float32, copy=False),
            "labels": z["val_labels"].astype(np.int64, copy=False),
            "pat_ids": z["val_pat_ids"].astype(np.int64, copy=False),
        }
        patient_map = json.loads(str(z["patient_map_json"].item()))
        meta = json.loads(str(z["meta_json"].item()))
    return train_data, val_data, {str(k): int(v) for k, v in patient_map.items()}, meta


def compute_grl_alpha(epoch: int, total_epochs: int, max_grl_alpha: float) -> float:
    """Smooth GRL warm-up starting after epoch 5 (0-indexed epoch >= 5)."""
    if epoch < 5 or max_grl_alpha <= 0.0:
        return 0.0
    ramp_epochs = max(total_epochs - 5, 1)
    p = min(1.0, float(epoch - 4) / float(ramp_epochs))
    raw = 2.0 / (1.0 + math.exp(-5.0 * p)) - 1.0
    norm = 2.0 / (1.0 + math.exp(-5.0)) - 1.0
    return float(max_grl_alpha * (raw / norm))


def build_lr_scheduler(
    optimizer: optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
) -> optim.lr_scheduler.LambdaLR:
    """Linear LR warmup followed by CosineAnnealingLR-equivalent decay down to 1% of peak LR."""
    eff_warmup = min(max(warmup_epochs, 1), max(epochs, 1))

    def lr_lambda(epoch: int) -> float:
        if epoch < eff_warmup:
            return float(epoch + 1) / float(eff_warmup)
        denom = max(1, epochs - eff_warmup)
        progress = min(1.0, float(epoch - eff_warmup) / float(denom))
        return max(1e-2, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _compute_multiclass_nll(
    logits: np.ndarray,
    targets: np.ndarray,
    temperature: float,
    class_bias: np.ndarray | None = None,
) -> float:
    temp = max(float(temperature), 1e-4)
    adj = logits.astype(np.float64, copy=False)
    if class_bias is not None:
        adj = adj + class_bias[None, :]
    scaled = adj / temp
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(len(targets)), targets]))


def _softmax_np(
    logits: np.ndarray,
    temperature: float = 1.0,
    class_bias: np.ndarray | None = None,
) -> np.ndarray:
    temp = max(float(temperature), 1e-4)
    adj = logits.astype(np.float64, copy=False)
    if class_bias is not None:
        adj = adj + class_bias[None, :]
    scaled = adj / temp
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_v = np.exp(shifted)
    return (exp_v / np.sum(exp_v, axis=1, keepdims=True)).astype(np.float32)


def _compute_ece_adaptive(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    n = int(y_bin.size)
    if n == 0:
        return float("nan")
    eff_bins = max(1, min(int(n_bins), n))
    order = np.argsort(probs, kind="mergesort")
    chunks = np.array_split(order, eff_bins)
    ece = 0.0
    for idx_chunk in chunks:
        if idx_chunk.size == 0:
            continue
        ece += (float(idx_chunk.size) / float(n)) * abs(
            float(np.mean(y_bin[idx_chunk])) - float(np.mean(probs[idx_chunk]))
        )
    return float(ece)


def calibrate_and_select_threshold(
    model: RadermeckerTransformer,
    val_loader: DataLoader,
    device: torch.device,
    run_calibration: bool = True,
    fit_class_bias: bool = True,
) -> dict[str, Any]:
    """
    Collect OOF validation logits, fit Temperature Scaling T* and L2-regularized
    zero-mean class logit bias minimizing NLL & ECE, and pick optimal SSPE threshold.
    """
    n_cls = int(model.config.num_clinical_classes)
    if len(val_loader.dataset) == 0:  # type: ignore[arg-type]
        return {
            "temperature": 1.0,
            "class_bias": [0.0] * n_cls,
            "optimal_threshold": 0.40,
            "pre_cal_nll": 0.0,
            "post_cal_nll": 0.0,
            "pre_cal_ece": 0.0,
            "post_cal_ece": 0.0,
            "val_sspe_f1": 0.0,
            "val_median_tp_prob": 0.0,
        }

    model.eval()
    logits_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []

    with torch.inference_mode():
        for x_v, phys_v, y_v, _ in val_loader:
            x_v = x_v.to(device, non_blocking=(device.type == "cuda"))
            phys_v = phys_v.to(device, non_blocking=(device.type == "cuda"))
            clin_preds, _, _, _ = model(x_v, phys_v, alpha=0.0)
            logits_list.append(clin_preds.detach().cpu().numpy())
            targets_list.append(y_v.numpy())

    logits_np = np.concatenate(logits_list, axis=0)
    targets_np = np.concatenate(targets_list, axis=0)
    y_bin = (targets_np == 0).astype(np.int64)

    pre_nll = _compute_multiclass_nll(logits_np, targets_np, temperature=1.0)
    pre_probs = _softmax_np(logits_np, temperature=1.0)
    pre_ece = _compute_ece_adaptive(y_bin, pre_probs[:, 0], n_bins=15)

    optimal_temp = 1.0
    optimal_bias = np.zeros(n_cls, dtype=np.float64)
    post_nll = pre_nll
    post_ece = pre_ece

    if run_calibration and logits_np.shape[0] >= 10:
        # Inverse-class-frequency sample weights for T* fitting so majority SSPE val does not over-sharpen T* < 1
        cls_cnt = np.bincount(targets_np, minlength=n_cls).astype(np.float64)
        cls_w = np.where(cls_cnt > 0, 1.0 / np.maximum(cls_cnt, 1.0), 0.0)
        sample_w = cls_w[targets_np]
        sample_w /= max(float(np.mean(sample_w)), 1e-12)

        def _weighted_cal_obj(temp: float) -> float:
            t_eff = max(float(temp), 1e-4)
            scaled = logits_np.astype(np.float64, copy=False) / t_eff
            scaled = scaled - np.max(scaled, axis=1, keepdims=True)
            lp = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
            nll_w = float(-np.mean(sample_w * lp[np.arange(len(targets_np)), targets_np]))
            probs_t = np.exp(lp)[:, 0]
            ece_t = _compute_ece_adaptive(y_bin, probs_t, n_bins=15)
            return nll_w + 0.5 * ece_t

        res_t = minimize_scalar(
            _weighted_cal_obj,
            bounds=(0.55, 2.5),
            method="bounded",
        )
        if res_t.success and np.isfinite(res_t.x):
            cand_t = float(res_t.x)
            cand_nll = _compute_multiclass_nll(logits_np, targets_np, cand_t)
            if cand_nll <= pre_nll + 0.02:
                optimal_temp = cand_t
                post_nll = cand_nll

        if fit_class_bias:
            def _bias_obj(b_vec: np.ndarray) -> float:
                b_zero = b_vec - np.mean(b_vec)
                nll = _compute_multiclass_nll(logits_np, targets_np, optimal_temp, class_bias=b_zero)
                probs_b = _softmax_np(logits_np, temperature=optimal_temp, class_bias=b_zero)
                ece_b = _compute_ece_adaptive(y_bin, probs_b[:, 0], n_bins=15)
                reg = 0.02 * float(np.sum(b_zero ** 2))
                return nll + 0.5 * ece_b + reg

            res_b = minimize(
                _bias_obj,
                x0=np.zeros(n_cls, dtype=np.float64),
                method="BFGS",
                options={"maxiter": 60},
            )
            if res_b.success and np.all(np.isfinite(res_b.x)):
                cand_b = np.clip(res_b.x - np.mean(res_b.x), -1.0, 1.0)
                cand_nll = _compute_multiclass_nll(logits_np, targets_np, optimal_temp, class_bias=cand_b)
                cand_probs = _softmax_np(logits_np, temperature=optimal_temp, class_bias=cand_b)
                cand_ece = _compute_ece_adaptive(y_bin, cand_probs[:, 0], n_bins=15)
                if cand_nll <= post_nll + 0.01 and cand_ece <= post_ece + 0.005:
                    optimal_bias = cand_b
                    post_nll = cand_nll

    probs_cal = _softmax_np(logits_np, temperature=optimal_temp, class_bias=optimal_bias)
    p_sspe = probs_cal[:, 0]
    post_ece = _compute_ece_adaptive(y_bin, p_sspe, n_bins=15)
    tp_mask = targets_np == 0
    val_med_tp_prob = float(np.median(p_sspe[tp_mask])) if np.any(tp_mask) else 0.0

    optimal_threshold = 0.40
    best_score = -1.0
    best_f1 = 0.0
    if int(y_bin.sum()) > 0 and int((1 - y_bin).sum()) > 0:
        best_dist = float("inf")
        for thr in np.linspace(0.32, 0.65, 34):
            pred_bin = (p_sspe >= thr).astype(np.int64)
            tp = int(np.sum((pred_bin == 1) & (y_bin == 1)))
            fp = int(np.sum((pred_bin == 1) & (y_bin == 0)))
            fn = int(np.sum((pred_bin == 0) & (y_bin == 1)))
            tn = int(np.sum((pred_bin == 0) & (y_bin == 0)))
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / float(denom)) if denom > 0 else 0.0
            spec = float(tn / max(tn + fp, 1))
            # Prefer high F1 with >=92% Val specificity (avoiding noisy autolabel artifact cliff)
            score = f1 + (0.05 * spec if spec >= 0.92 else -0.25 * (0.92 - spec))
            dist = abs(float(thr) - 0.45)
            if score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9 and dist < best_dist):
                best_score = score
                best_f1 = f1
                optimal_threshold = float(round(float(thr), 4))
                best_dist = dist

    return {
        "temperature": float(optimal_temp),
        "class_bias": [float(x) for x in optimal_bias.tolist()],
        "optimal_threshold": float(optimal_threshold),
        "pre_cal_nll": float(pre_nll),
        "post_cal_nll": float(post_nll),
        "pre_cal_ece": float(pre_ece),
        "post_cal_ece": float(post_ece),
        "val_sspe_f1": float(best_f1),
        "val_median_tp_prob": float(val_med_tp_prob),
    }


def _physical_cpu_count() -> int:
    """Return physical CPU core count when detectable, else half logical count."""
    try:
        import psutil  # type: ignore[import-not-found]

        cnt = psutil.cpu_count(logical=False)
        if cnt and cnt > 0:
            return int(cnt)
    except Exception:
        pass
    logical = os.cpu_count() or 8
    return max(1, logical // 2 if logical >= 4 else logical)


def resolve_device(device_arg: str) -> torch.device:
    """Resolve training torch.device from CLI `--device` flag (`auto|cuda|xpu|cpu`)."""
    choice = device_arg.strip().lower()
    xpu_avail = hasattr(torch, "xpu") and bool(torch.xpu.is_available())
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if xpu_avail:
            return torch.device("xpu")
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via `--device cuda`, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if choice == "xpu":
        if not xpu_avail:
            raise RuntimeError("XPU requested via `--device xpu`, but torch.xpu.is_available() is False.")
        return torch.device("xpu")
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{device_arg}'. Choose from auto, cuda, xpu, cpu.")


def _run_training_epochs(
    model: RadermeckerTransformer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion_clinical: nn.Module,
    criterion_patient: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    epochs: int,
    max_grl_alpha: float,
    lambda_pat: float,
    num_train_patients: int,
    device: torch.device,
    signal_cfg: SignalConfig,
    out_weights: str,
    patient_map: dict[str, int],
    logger: Any,
    stage_label: str = "Train",
    grl_start_epoch: int = 5,
    init_best_val_loss: float = float("inf"),
) -> tuple[dict[str, torch.Tensor] | None, float, int, dict[str, float]]:
    """Run an epoch loop with validation tracking, grad clipping, and best-checkpoint saving."""
    pin_memory = device.type == "cuda"
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_loss = float(init_best_val_loss)
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] = {}
    n_val = len(val_loader.dataset)  # type: ignore[arg-type]

    for epoch in range(epochs):
        model.train()
        eff_epoch = epoch if grl_start_epoch > 0 else (epoch + 5)
        alpha = compute_grl_alpha(eff_epoch, epochs + (5 if grl_start_epoch == 0 else 0), max_grl_alpha)

        run_clin_loss = 0.0
        run_pat_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"{stage_label} {epoch + 1:02d}/{epochs}", leave=False)
        for x, phys, y_clin, y_pat in pbar:
            x = x.to(device, non_blocking=pin_memory)
            phys = phys.to(device, non_blocking=pin_memory)
            y_clin = y_clin.to(device, non_blocking=pin_memory)
            y_pat = y_pat.to(device, non_blocking=pin_memory)

            x, phys = augment_batch(x, phys, model, fs=signal_cfg.fs)
            optimizer.zero_grad(set_to_none=True)

            valid_pat = y_pat >= 0
            if use_amp:
                assert scaler is not None
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    clin_preds, pat_preds, _, _ = model(x, phys, alpha=alpha)
                    loss_clin = criterion_clinical(clin_preds, y_clin)
                    if pat_preds is not None and num_train_patients > 1 and bool(valid_pat.any()):
                        loss_pat = criterion_patient(pat_preds[valid_pat], y_pat[valid_pat])
                    else:
                        loss_pat = torch.zeros((), device=device, dtype=loss_clin.dtype)
                    total_loss = loss_clin + lambda_pat * loss_pat
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                clin_preds, pat_preds, _, _ = model(x, phys, alpha=alpha)
                loss_clin = criterion_clinical(clin_preds, y_clin)
                if pat_preds is not None and num_train_patients > 1 and bool(valid_pat.any()):
                    loss_pat = criterion_patient(pat_preds[valid_pat], y_pat[valid_pat])
                else:
                    loss_pat = torch.zeros((), device=device, dtype=loss_clin.dtype)
                total_loss = loss_clin + lambda_pat * loss_pat
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            run_clin_loss += float(loss_clin.item())
            run_pat_loss += float(loss_pat.item())
            preds = torch.argmax(clin_preds, dim=1)
            total += int(y_clin.size(0))
            correct += int((preds == y_clin).sum().item())
            pbar.set_postfix(
                Clin=f"{loss_clin.item():.3f}",
                Acc=f"{100.0 * correct / max(total, 1):.1f}%",
            )

        scheduler.step()
        avg_train_clin = run_clin_loss / max(len(train_loader), 1)
        avg_train_pat = run_pat_loss / max(len(train_loader), 1)

        # Validation
        model.eval()
        val_loss = 0.0
        val_class_correct = np.zeros(4, dtype=np.int64)
        val_class_total = np.zeros(4, dtype=np.int64)

        if n_val > 0:
            with torch.inference_mode():
                for x_v, phys_v, y_v, _ in val_loader:
                    x_v = x_v.to(device, non_blocking=pin_memory)
                    phys_v = phys_v.to(device, non_blocking=pin_memory)
                    y_v = y_v.to(device, non_blocking=pin_memory)
                    clin_preds, _, _, _ = model(x_v, phys_v, alpha=0.0)
                    val_loss += float(criterion_clinical(clin_preds, y_v).item())
                    preds = torch.argmax(clin_preds, dim=1)
                    for c in range(4):
                        mask = y_v == c
                        val_class_correct[c] += int((preds[mask] == c).sum().item())
                        val_class_total[c] += int(mask.sum().item())
            avg_val_loss = val_loss / max(len(val_loader), 1)
        else:
            avg_val_loss = avg_train_clin

        accs = [
            100.0 * float(val_class_correct[c]) / float(max(val_class_total[c], 1))
            for c in range(4)
        ]
        cur_lr = float(scheduler.get_last_lr()[0])

        logger.info(
            "[%s] Ep %02d/%02d | LR %.2e | a %.3f | TrClin %.4f | TrPat %.4f | "
            "ValLoss %.4f | SSPE %.1f%% | Art %.1f%% | BG %.1f%% | NonSSPE %.1f%%",
            stage_label,
            epoch + 1,
            epochs,
            cur_lr,
            alpha,
            avg_train_clin,
            avg_train_pat,
            avg_val_loss,
            accs[0],
            accs[1],
            accs[2],
            accs[3],
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            best_state_dict = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_metrics = {
                "burst_sensitivity": accs[0],
                "artifact_acc": accs[1],
                "bg_acc": accs[2],
                "non_sspe_acc": accs[3],
            }
            save_checkpoint(
                path=out_weights,
                model=model,
                model_config=model.config,
                signal_config=signal_cfg,
                class_map=CLASS_MAP,
                patient_map=patient_map,
                calibration={"temperature": 1.0, "optimal_threshold": 0.40, "calibrated": False},
                metrics={"best_val_loss": float(best_val_loss), **best_metrics},
                epoch=best_epoch,
            )

    return best_state_dict, best_val_loss, best_epoch, best_metrics


def _mine_hard_negatives(
    model: RadermeckerTransformer,
    dataset: SSPETrainingDataset,
    batch_size: int,
    device: torch.device,
    prob_threshold: float = 0.25,
) -> tuple[np.ndarray, dict[int, int]]:
    """Score training non-SSPE windows and return boolean mask of P(SSPE) > threshold."""
    model.eval()
    loader = DataLoader(dataset, batch_size=max(batch_size * 2, 64), shuffle=False, num_workers=0)
    probs_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for x, phys, _, _ in loader:
            clin, _, _, _ = model(x.to(device), phys.to(device), alpha=0.0)
            probs = torch.softmax(clin, dim=1)[:, 0].detach().cpu().numpy()
            probs_parts.append(probs)
    p_sspe = np.concatenate(probs_parts, axis=0)
    labels = dataset.labels.numpy()
    hard_mask = (labels != 0) & (p_sspe > float(prob_threshold))
    counts = {cls_i: int(np.sum(hard_mask & (labels == cls_i))) for cls_i in (1, 2, 3)}
    return hard_mask, counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for 4-class 14D RadermeckerTransformer training."""
    parser = argparse.ArgumentParser(
        description="Train 4-Class 14D FiLM-Gated RadermeckerTransformer with zero-leakage splits & hard-negative mining."
    )
    parser.add_argument("--data-dir", type=str, default=os.path.join("data", "train"))
    parser.add_argument("--labels-dir", type=str, default="auto_labels_v4")
    parser.add_argument(
        "--manifest",
        type=str,
        default=os.path.join("splits", "autolabel_manifest_v4.json"),
        help="Path to autolabel_manifest_v4.json (or fallback patient_split_manifest_v4.json).",
    )
    parser.add_argument(
        "--benchmark-manifest",
        type=str,
        default=os.path.join("data", "benchmarks", "benchmark_manifest.json"),
    )
    parser.add_argument(
        "--cache-dataset",
        type=str,
        default=os.path.join("splits", "compiled_train_v4_avg.npz"),
        help="Path to cached compiled 14D dataset (.npz).",
    )
    parser.add_argument("--rebuild-cache", action="store_true", help="Force recomputing compiled dataset cache.")
    parser.add_argument(
        "--out-weights",
        type=str,
        default="sspe_transformer_v3.pth",
        help="Output path for trained 4-class 14D checkpoint (default sspe_transformer_v3.pth).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Initial convergence epochs.")
    parser.add_argument("--sspe-per-epoch", type=int, default=1600, help="Max Class 0 SSPE samples per epoch (0 = all).")
    parser.add_argument("--max-samples-per-epoch", type=int, default=0, help="Hard cap on total training samples per epoch (0 = unlimited).")
    parser.add_argument("--warm-start", type=str, default=None, help="Optional checkpoint path to initialize/fine-tune weights (e.g. 3-5 epochs).")
    parser.add_argument("--calibrate-only", type=str, default=None, help="Optional checkpoint path to re-fit T*, class_bias, and threshold on val logits without retraining.")
    parser.add_argument("--hard-neg-rounds", type=int, default=1, help="Hard-negative mining fine-tune rounds.")
    parser.add_argument("--hard-neg-epochs", type=int, default=8, help="Epochs per hard-negative round.")
    parser.add_argument("--hard-neg-thresh", type=float, default=0.25, help="P(SSPE) threshold for hard negatives.")
    parser.add_argument("--hard-neg-weight", type=float, default=2.5, help="Oversampling weight for hard negatives.")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak AdamW learning rate.")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Linear LR warmup epochs.")
    parser.add_argument("--loss", type=str, choices=["ce", "focal"], default="ce", help="Clinical loss function.")
    parser.add_argument("--label-smoothing", type=float, default=0.04, help="CrossEntropy label smoothing.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--fold", type=int, default=0, help="Cross-validation fold index.")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of StratifiedGroupKFold folds.")
    parser.add_argument("--max-grl-alpha", type=float, default=0.20, help="Target GRL alpha after epoch 5.")
    parser.add_argument("--lambda-pat", type=float, default=0.05, help="Adversarial patient loss weight.")
    parser.add_argument("--device", type=str, choices=["auto", "cuda", "xpu", "cpu"], default="auto")
    parser.add_argument(
        "--montage",
        type=str,
        choices=["original", "average", "laplacian"],
        default="average",
        help="Spatial EEG re-referencing montage (default: average reference for montage invariance).",
    )
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fit-class-bias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--no-benchmarks", action="store_true", help="Exclude Siena/EEGMMIDB train splits.")
    parser.add_argument("--no-mimics", action="store_true", help="Exclude synthetic mimic train suite.")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logger = configure_logging(level=args.log_level, name="sspe_train")
    set_seed(args.seed, deterministic=False)

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, _physical_cpu_count()))
    logger.info("Training device: %s | seed=%d | fold=%d/%d | loss=%s", device, args.seed, args.fold, args.cv_folds, args.loss)

    out_base = os.path.basename(os.path.abspath(args.out_weights))
    if out_base in ("sspe_transformer_weights.pth", "sspe_transformer_v2.pth"):
        raise ValueError(f"Refusing to overwrite protected checkpoint '{out_base}'! Use sspe_transformer_v3.pth.")

    cal_pre_model: RadermeckerTransformer | None = None
    cal_pre_meta: dict[str, Any] | None = None
    if args.calibrate_only:
        cal_pre_model, cal_pre_meta = load_checkpoint(
            args.calibrate_only, device=device, for_inference=False
        )
        signal_cfg = build_signal_config_from_meta(cal_pre_meta)
        logger.info(
            "Calibrate-Only mode: inherited SignalConfig from %s (montage_mode=%s, fs=%d, band=%.1f-%.1f Hz)",
            args.calibrate_only,
            signal_cfg.montage_mode,
            signal_cfg.fs,
            signal_cfg.l_freq_hz,
            signal_cfg.h_freq_hz,
        )
    else:
        signal_cfg = SignalConfig(montage_mode=args.montage)
        logger.info("SignalConfig montage_mode=%s", signal_cfg.montage_mode)
    train_patients, val_patients, test_patients_all = _resolve_splits_from_manifests(
        manifest_path=args.manifest,
        fold=args.fold,
        cv_folds=args.cv_folds,
        data_dir=args.data_dir,
        seed=args.seed,
        logger=logger,
    )
    logger.info(
        "Split summary: %d train patients | %d val patients | %d isolated test patients",
        len(train_patients),
        len(val_patients),
        len(test_patients_all),
    )

    # 1. Load or compile 14D dataset
    cache_path = args.cache_dataset
    use_cache = bool(cache_path) and os.path.exists(cache_path) and not args.rebuild_cache
    if use_cache:
        train_data, val_data, patient_map, cache_meta = load_compiled_cache(cache_path)
        manifest_mismatch = (
            "manifest" in cache_meta
            and os.path.normcase(os.path.abspath(str(cache_meta["manifest"])))
            != os.path.normcase(os.path.abspath(args.manifest))
        )
        labels_mismatch = (
            "labels_dir" in cache_meta
            and os.path.normcase(os.path.abspath(str(cache_meta["labels_dir"])))
            != os.path.normcase(os.path.abspath(args.labels_dir))
        )
        seed_mismatch = "seed" in cache_meta and int(cache_meta["seed"]) != int(args.seed)
        if (
            int(cache_meta.get("fold", -1)) != int(args.fold)
            or int(cache_meta.get("cond_dim", 0)) != 14
            or str(cache_meta.get("montage_mode", "original")) != str(signal_cfg.montage_mode)
            or manifest_mismatch
            or labels_mismatch
            or seed_mismatch
        ):
            logger.info(
                "Cache metadata mismatch (fold/cond_dim/montage_mode/manifest/labels_dir/seed); rebuilding %s ...",
                cache_path,
            )
            use_cache = False
        else:
            logger.info("Loaded precompiled 14D cache from %s", cache_path)

    if not use_cache:
        train_data, val_data, patient_map = compile_split_datasets(
            data_dir=args.data_dir,
            labels_dir=args.labels_dir,
            benchmark_manifest_path=args.benchmark_manifest,
            train_patients=train_patients,
            val_patients=val_patients,
            test_patients_all=test_patients_all,
            cfg=signal_cfg,
            seed=args.seed,
            logger=logger,
            include_benchmarks=not args.no_benchmarks,
            include_mimics=not args.no_mimics,
        )
        if cache_path:
            save_compiled_cache(
                cache_path=cache_path,
                train_data=train_data,
                val_data=val_data,
                patient_map=patient_map,
                meta={
                    "fold": int(args.fold),
                    "cond_dim": 14,
                    "num_clinical_classes": 4,
                    "montage_mode": str(signal_cfg.montage_mode),
                    "manifest": os.path.abspath(args.manifest),
                    "labels_dir": os.path.abspath(args.labels_dir),
                    "seed": int(args.seed),
                },
            )
            logger.info("Saved precompiled 14D cache to %s", cache_path)

    n_train = int(train_data["labels"].shape[0])
    n_val = int(val_data["labels"].shape[0])
    if n_train == 0:
        raise ValueError("Training dataset is empty after extraction.")

    logger.info("Dataset windows -> Train: %d | Val: %d | Active cohort patients: %d", n_train, n_val, len(patient_map))
    for cls_idx, cls_name in enumerate(CLASS_NAMES_4):
        tr_c = int(np.sum(train_data["labels"] == cls_idx))
        va_c = int(np.sum(val_data["labels"] == cls_idx))
        logger.info("  Class %d (%-14s): train=%4d | val=%4d", cls_idx, cls_name, tr_c, va_c)

    train_dataset = SSPETrainingDataset(
        train_data["waves"], train_data["phys"], train_data["labels"], train_data["pat_ids"]
    )
    val_dataset = SSPETrainingDataset(
        val_data["waves"], val_data["phys"], val_data["labels"], val_data["pat_ids"]
    )

    pin_memory = device.type == "cuda"
    human_pat_ids: set[int] = set()
    base_manifest_path = os.path.join("splits", "patient_split_manifest.json")
    if os.path.exists(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as mf:
            m_hdr = json.load(mf)
        cand_base = m_hdr.get("base_split_manifest")
        if cand_base and os.path.exists(cand_base):
            base_manifest_path = cand_base
    if os.path.exists(base_manifest_path):
        with open(base_manifest_path, "r", encoding="utf-8") as bf:
            bm_json = json.load(bf)
        human_pat_names = {str(p) for p in bm_json.get("train_patients", [])}
        human_pat_ids = {int(patient_map[p]) for p in human_pat_names if p in patient_map}
    extra_rep_mask = (
        (np.isin(train_data["pat_ids"], list(human_pat_ids)) & (train_data["labels"] == 2))
        | (train_data["labels"] == 3)
    )
    epoch_sampler = StratifiedSSPEEpochSampler(
        train_data["labels"],
        sspe_per_epoch=args.sspe_per_epoch,
        extra_repeat_mask=extra_rep_mask,
        extra_repeats=2,
        max_samples=args.max_samples_per_epoch,
        seed=args.seed,
    )
    eff_train_len = len(epoch_sampler)
    drop_last_train = eff_train_len > args.batch_size and (eff_train_len % args.batch_size == 1)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=epoch_sampler,
        drop_last=drop_last_train,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    if args.calibrate_only:
        assert cal_pre_model is not None and cal_pre_meta is not None
        cal_model, cal_meta = cal_pre_model, cal_pre_meta
        cal_res = calibrate_and_select_threshold(
            model=cal_model,
            val_loader=val_loader,
            device=device,
            run_calibration=True,
            fit_class_bias=args.fit_class_bias,
        )
        logger.info(
            "Calibrate-Only | T*=%.4f | bias=%s | thr=%.3f | NLL %.4f->%.4f | ECE %.4f->%.4f | Val F1=%.4f | Med TP P(SSPE)=%.4f",
            cal_res["temperature"],
            [round(x, 3) for x in cal_res["class_bias"]],
            cal_res["optimal_threshold"],
            cal_res["pre_cal_nll"],
            cal_res["post_cal_nll"],
            cal_res["pre_cal_ece"],
            cal_res["post_cal_ece"],
            cal_res["val_sspe_f1"],
            cal_res["val_median_tp_prob"],
        )
        saved_path = save_checkpoint(
            path=args.out_weights,
            model=cal_model,
            model_config=cal_model.config,
            signal_config=signal_cfg,
            class_map=cal_meta.get("class_map", CLASS_MAP),
            patient_map=cal_meta.get("patient_map", patient_map),
            calibration={
                "temperature": float(cal_res["temperature"]),
                "class_bias": cal_res["class_bias"],
                "optimal_threshold": float(cal_res["optimal_threshold"]),
                "pre_cal_nll": float(cal_res["pre_cal_nll"]),
                "post_cal_nll": float(cal_res["post_cal_nll"]),
                "pre_cal_ece": float(cal_res["pre_cal_ece"]),
                "post_cal_ece": float(cal_res["post_cal_ece"]),
                "calibrated": True,
            },
            metrics={
                **dict(cal_meta.get("metrics") or {}),
                "val_sspe_f1": float(cal_res["val_sspe_f1"]),
                "val_median_tp_prob": float(cal_res["val_median_tp_prob"]),
            },
            epoch=cal_meta.get("epoch"),
        )
        logger.info("Saved recalibrated checkpoint to %s", saved_path)
        return

    # 2. Initialize 4-class 14D model & fit FiLM z-score stats strictly on training fold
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
    model.film_gating.set_physics_stats(train_data["phys"])

    if args.warm_start:
        ws_model, _ = load_checkpoint(args.warm_start, device=device, for_inference=False, strict=False)
        ws_sd = ws_model.state_dict()
        tgt_sd = model.state_dict()
        # Preserve current training fold's freshly fitted FiLM standardization buffers
        skip_film_stats = {"film_gating.phys_mean", "film_gating.phys_std"}
        compat = {
            k: v
            for k, v in ws_sd.items()
            if k in tgt_sd and k not in skip_film_stats and tgt_sd[k].shape == v.shape
        }
        model.load_state_dict(compat, strict=False)
        logger.info("Warm-started %d/%d parameter tensors from %s (kept current fold FiLM stats)", len(compat), len(tgt_sd), args.warm_start)

    # 3. Capped balanced class weights based on effective per-epoch sampler counts + CrossEntropyLoss
    train_counts = np.bincount(train_data["labels"], minlength=4).astype(np.float64)
    if args.sspe_per_epoch > 0 and train_counts[0] > args.sspe_per_epoch:
        train_counts[0] = float(args.sspe_per_epoch)
    for c_idx in (1, 2, 3):
        rep_cnt = int(np.sum(extra_rep_mask & (train_data["labels"] == c_idx)))
        train_counts[c_idx] += 2.0 * float(rep_cnt)
    inv_freq = np.where(train_counts > 0, 1.0 / np.maximum(train_counts, 1.0), 0.0)
    nonzero_mean = float(np.mean(inv_freq[inv_freq > 0])) if np.any(inv_freq > 0) else 1.0
    inv_freq_norm = inv_freq / max(nonzero_mean, 1e-12)
    clipped_weights = np.clip(inv_freq_norm, 0.65, 2.0)
    logger.info("Clinical class weights (effective, clipped [0.65, 2.0]): %s", [round(float(w), 3) for w in clipped_weights])

    if args.loss == "ce":
        weight_t = torch.tensor(clipped_weights, dtype=torch.float32, device=device)
        criterion_clinical: nn.Module = nn.CrossEntropyLoss(
            weight=weight_t,
            label_smoothing=float(args.label_smoothing),
        )
    else:
        criterion_clinical = FocalLoss(
            alpha=clipped_weights.tolist(),
            gamma=2.0,
            normalize_alpha=False,
        ).to(device)
    criterion_patient = nn.CrossEntropyLoss(ignore_index=-1)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = build_lr_scheduler(optimizer, epochs=args.epochs, warmup_epochs=args.warmup_epochs)

    # 4. Stage 1 Training
    best_state_dict, best_val_loss, best_epoch, best_metrics = _run_training_epochs(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion_clinical=criterion_clinical,
        criterion_patient=criterion_patient,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        max_grl_alpha=args.max_grl_alpha,
        lambda_pat=args.lambda_pat,
        num_train_patients=num_train_patients,
        device=device,
        signal_cfg=signal_cfg,
        out_weights=args.out_weights,
        patient_map=patient_map,
        logger=logger,
        stage_label="Stage1",
        grl_start_epoch=5,
    )
    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    # 5. Hard-Negative Mining Fine-Tuning Pass
    for hn_round in range(max(0, int(args.hard_neg_rounds))):
        hard_mask, hard_counts = _mine_hard_negatives(
            model=model,
            dataset=train_dataset,
            batch_size=args.batch_size,
            device=device,
            prob_threshold=args.hard_neg_thresh,
        )
        n_hard = int(np.sum(hard_mask))
        logger.info(
            "Hard-Negative Round %d: found %d false-positive candidates (P(SSPE)>%.2f): Art=%d BG=%d NonSSPE=%d",
            hn_round + 1,
            n_hard,
            args.hard_neg_thresh,
            hard_counts[1],
            hard_counts[2],
            hard_counts[3],
        )
        if n_hard == 0 or args.hard_neg_epochs <= 0:
            continue

        sample_weights = np.ones(n_train, dtype=np.float64)
        sample_weights[hard_mask] = float(args.hard_neg_weight)
        # Keep positive SSPE balanced cleanly (downsampling positives when n_pos > sspe_per_epoch
        # rather than inflating positive mass with an unbounded floor)
        pos_mask = train_data["labels"] == 0
        n_pos = int(np.sum(pos_mask))
        if n_pos > 0:
            if args.sspe_per_epoch > 0 and n_pos > int(args.sspe_per_epoch):
                sample_weights[pos_mask] = float(args.sspe_per_epoch) / float(n_pos)
            neg_mass = float(np.sum(sample_weights[~pos_mask]))
            pos_mass = float(np.sum(sample_weights[pos_mask]))
            if pos_mass > 0.0 and neg_mass > 0.0:
                target_pos_mass = 0.55 * neg_mass
                sample_weights[pos_mask] *= float(np.clip(target_pos_mass / pos_mass, 0.25, 4.0))

        hn_samples = min(n_train, max(eff_train_len, 2400))
        if args.max_samples_per_epoch > 0:
            hn_samples = min(hn_samples, int(args.max_samples_per_epoch))
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=hn_samples,
            replacement=True,
        )
        hn_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            drop_last=drop_last_train,
            num_workers=0,
            pin_memory=pin_memory,
        )
        hn_opt = optim.AdamW(model.parameters(), lr=args.lr * 0.25, weight_decay=1e-4)
        hn_sched = build_lr_scheduler(hn_opt, epochs=args.hard_neg_epochs, warmup_epochs=2)

        hn_state, hn_val_loss, hn_ep, hn_metrics = _run_training_epochs(
            model=model,
            train_loader=hn_loader,
            val_loader=val_loader,
            criterion_clinical=criterion_clinical,
            criterion_patient=criterion_patient,
            optimizer=hn_opt,
            scheduler=hn_sched,
            epochs=args.hard_neg_epochs,
            max_grl_alpha=args.max_grl_alpha,
            lambda_pat=args.lambda_pat,
            num_train_patients=num_train_patients,
            device=device,
            signal_cfg=signal_cfg,
            out_weights=args.out_weights,
            patient_map=patient_map,
            logger=logger,
            stage_label=f"HardNeg{hn_round + 1}",
            grl_start_epoch=0,
            init_best_val_loss=float(best_val_loss),
        )
        if hn_state is not None and hn_val_loss < best_val_loss:
            best_state_dict = hn_state
            best_val_loss = hn_val_loss
            best_epoch = args.epochs + hn_ep
            best_metrics = hn_metrics
            model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    # 6. Post-Training OOF Calibration
    cal_res = calibrate_and_select_threshold(
        model=model,
        val_loader=val_loader,
        device=device,
        run_calibration=args.calibrate,
        fit_class_bias=args.fit_class_bias,
    )
    logger.info(
        "Calibration | T*=%.4f | bias=%s | thr=%.3f | NLL %.4f->%.4f | ECE %.4f->%.4f | Val F1=%.4f | Med TP P(SSPE)=%.4f",
        cal_res["temperature"],
        [round(x, 3) for x in cal_res["class_bias"]],
        cal_res["optimal_threshold"],
        cal_res["pre_cal_nll"],
        cal_res["post_cal_nll"],
        cal_res["pre_cal_ece"],
        cal_res["post_cal_ece"],
        cal_res["val_sspe_f1"],
        cal_res["val_median_tp_prob"],
    )

    saved_path = save_checkpoint(
        path=args.out_weights,
        model=model,
        model_config=model.config,
        signal_config=signal_cfg,
        class_map=CLASS_MAP,
        patient_map=patient_map,
        calibration={
            "temperature": float(cal_res["temperature"]),
            "class_bias": cal_res["class_bias"],
            "optimal_threshold": float(cal_res["optimal_threshold"]),
            "pre_cal_nll": float(cal_res["pre_cal_nll"]),
            "post_cal_nll": float(cal_res["post_cal_nll"]),
            "pre_cal_ece": float(cal_res["pre_cal_ece"]),
            "post_cal_ece": float(cal_res["post_cal_ece"]),
            "calibrated": bool(args.calibrate),
        },
        metrics={
            "best_val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "val_burst_sensitivity": float(best_metrics.get("burst_sensitivity", 0.0)),
            "val_artifact_acc": float(best_metrics.get("artifact_acc", 0.0)),
            "val_bg_acc": float(best_metrics.get("bg_acc", 0.0)),
            "val_non_sspe_acc": float(best_metrics.get("non_sspe_acc", 0.0)),
            "val_sspe_f1": float(cal_res["val_sspe_f1"]),
            "val_median_tp_prob": float(cal_res["val_median_tp_prob"]),
            "fold": int(args.fold),
            "n_train_windows": n_train,
            "n_val_windows": n_val,
            "n_train_patients": len(patient_map),
        },
        epoch=best_epoch,
    )
    logger.info("Saved calibrated v3.0 4-class 14D checkpoint to %s", saved_path)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
