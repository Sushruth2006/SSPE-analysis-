"""Neurophysiology-first 4-stage Auto-Labeller for SSPE Radermecker complexes and EEG artifacts.

Pipeline:
1. Stage 1 — Embedded Clinician EDF+ Annotation Harvester
   Harvests artifact anchors, PHOTIC stimuli, quiet state anchors, and myoclonic JERK anchors
   from raw EDF+ annotations.
2. Stage 2 — Pre-LPF Multi-Domain Artifact & Noise Detector
   Scans at 0.5s steps for ELECT_POP, EMG_MUSCLE, EYE_BLINK, MOVEMENT_DRIFT, and FLATLINE_SKIP.
3. Stage 3 — Patient-Adaptive 2-Pass Radermecker Complex Detector
   Pass 1 locates patient-adaptive envelope peaks with valley-depth separation, flank contrast,
   spatial generality, delta dominance, bilateral synchrony, and artifact vetoes.
   Pass 2 aligns centered 8s windows (`align_burst_polarities`), builds the recording's
   19-channel canonical template, vetoes fast/rhythmic mimics (GPD/CJD, 3 Hz absence, ictal
   seizures, polymorphic burst-suppression), and outputs tiered SSPE / AMBIGUOUS_SKIP labels.
4. Stage 4 — Zero-Contamination BACKGROUND Labelling
   Emits verified clean quiet intervals >= 3.0s clear of ALL SSPE, AMBIGUOUS_SKIP, JERK,
   NON_SSPE_NEURO, and ARTIFACT events.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import mne
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

from sspe_core.biophysics import (
    align_burst_polarities,
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.config import SignalConfig
from sspe_core.preprocessing import (
    _classify_trial_type,
    load_and_preprocess_edf,
    parse_bids_events,
)
from sspe_core.utils import extract_visit_metadata


logger = logging.getLogger("sspe_core.autolabel")


def resolve_autolabel_torch_device(device: str = "auto") -> torch.device:
    """Resolve PyTorch compute device (`cuda` -> `xpu` -> `cpu`) for batched autolabelling."""
    req = (device or "auto").strip().lower()
    if req in ("cuda", "gpu", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
    elif req == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


@dataclass(frozen=True)
class AutoLabelConfig:
    """Configuration thresholds for the 4-stage neurophysiology auto-labeller."""

    # Stage 2: Pre-LPF & 0.5-30 Hz multi-domain artifact scanner
    stage2_step_sec: float = 0.5
    stage2_win_sec: float = 1.0
    min_good_channels: int = 10
    flatline_max_mean_abs_uv: float = 0.5
    hard_broken_uv: float = 8000.0
    elect_pop_ratio: float = 3.5
    elect_pop_min_p2p_uv: float = 90.0
    emg_hf_baseline_mult: float = 3.5
    emg_hf_min_rms_uv: float = 10.0
    emg_hf_ratio_thresh: float = 0.25
    emg_hf_rms_min_ratio: float = 0.14
    eye_blink_eog_ratio: float = 2.8
    eye_blink_min_fp_uv: float = 65.0
    eye_blink_min_corr: float = 0.65
    movement_min_p2p_uv: float = 120.0
    movement_max_delta_ratio: float = 0.45
    movement_min_gen_p2p_uv: float = 140.0
    movement_max_generality: float = 0.40

    # Stage 3 Pass 1: Patient-adaptive envelope peak screening
    sspe_prominence_mult: float = 2.0
    sspe_flank_contrast: float = 1.45
    sspe_min_peak_uv: float = 65.0
    sspe_min_med_p2p_uv: float = 85.0
    sspe_min_dur_sec: float = 0.25
    sspe_max_dur_sec: float = 6.0
    sspe_max_sustained_w50_sec: float = 5.2
    sspe_max_sustained_1s_sec: float = 6.5
    sspe_min_peak_distance_sec: float = 0.45
    sspe_min_generality: float = 0.50
    sspe_max_pop_ratio: float = float(np.log1p(4.0))
    sspe_max_eog_ratio: float = float(np.log1p(2.05))
    sspe_max_emg_ratio: float = 0.25
    sspe_min_delta_ratio: float = 0.65
    sspe_min_bsi: float = 0.12

    # Stage 3 Pass 2: Canonical template, mimic veto & confidence tiers
    sspe_min_template_r: float = 0.45
    sspe_fast_veto_abs: float = 0.38
    sspe_fast_veto_rel: float = 0.33
    sspe_fast_veto_margin: float = 0.08
    absence_3hz_power_thresh: float = 0.58
    absence_slow_delta_ceil: float = 0.14
    sspe_conf_accept: float = 0.735
    sspe_conf_ambiguous: float = 0.40

    # Stage 1 JERK anchor search
    jerk_search_back_sec: float = 3.5
    jerk_search_fwd_sec: float = 1.5
    jerk_max_emg_ratio: float = 0.28
    jerk_max_pop_ratio: float = float(np.log1p(3.5))
    jerk_min_delta_ratio: float = 0.45
    jerk_min_generality: float = 0.45

    # Stage 4 BACKGROUND & Human Merge
    bg_clear_margin_sec: float = 3.0
    bg_min_dur_sec: float = 3.0
    bg_max_chunk_sec: float = 12.0
    bg_max_quiet_mult: float = 2.4
    human_merge_tol_sec: float = 2.0


def _merge_intervals(
    intervals: Sequence[tuple[float, float]],
    max_gap_sec: float = 0.0,
) -> list[tuple[float, float]]:
    """Sort and merge overlapping or close [start, end] intervals."""
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb + max_gap_sec:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _intervals_overlap(
    start_sec: float,
    end_sec: float,
    intervals: Sequence[tuple[float, float]],
) -> bool:
    """Return True if [start_sec, end_sec] overlaps any [a, b] interval."""
    return any(start_sec < b and end_sec > a for a, b in intervals)


def _subtract_intervals(
    base_start: float,
    base_end: float,
    forbidden: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract sorted/unsorted forbidden intervals from [base_start, base_end]."""
    if base_end <= base_start:
        return []
    merged_forb = _merge_intervals(forbidden, max_gap_sec=0.0)
    cur = base_start
    out: list[tuple[float, float]] = []
    for fa, fb in merged_forb:
        if fb <= cur:
            continue
        if fa >= base_end:
            break
        if fa > cur:
            out.append((cur, min(fa, base_end)))
        cur = max(cur, fb)
        if cur >= base_end:
            break
    if cur < base_end:
        out.append((cur, base_end))
    return out


def _map_edf_annotation(desc: str) -> tuple[str, str] | None:
    """
    Map a raw EDF+ annotation string to `(category, canonical_trial_type)`.

    Categories: `'artifact'`, `'non_sspe'`, `'jerk'`, `'background'`.
    Returns None for uninformative system/clinical notes.
    """
    raw = desc.strip()
    if not raw:
        return None
    up = re.sub(r"\s+", " ", raw.upper()).strip()

    # Ignore .NET serialization noise or generic uninformative markers
    if "SYSTEM.COLLECTIONS" in up or up in ("EVENT", "UNNAMED", ""):
        return None

    # 1. Explicit non-artifact photic vs photic artifact
    if "PHOTIC" in up or "PHOTO" in up:
        if "ARTIFACT" in up:
            return ("artifact", "ELECT. ARTIFACT")
        return ("non_sspe", "PHOTIC")

    # 2. Myoclonic JERK markers (check before head/jaw movement)
    if "JERK" in up:
        return ("jerk", "JERK")

    # 3. Acquisition skips & discontinuities
    if any(k in up for k in ("BAD_ACQ_SKIP", "DISCONTINUITY", "FLATLINE")):
        return ("artifact", "FLATLINE_SKIP")

    # 4. Specific artifact subtypes
    if any(k in up for k in ("OHMETER", "ELECT. ARTIFACT", "ELECTRODE ARTIFACT", "CHECKED", "IMPEDANCE")):
        return ("artifact", "ELECT. ARTIFACT")
    if any(k in up for k in ("BLINK", "EYEBALL", "EYES ARE OPEN AND CLOSED")):
        return ("artifact", "EYE_BLINK")
    if any(k in up for k in ("SWALLOW", "COUGH", "YAWN", "CRYING", "LAUGH")):
        return ("artifact", "SWALLOWING")
    if any(k in up for k in ("BITING", "JAW MVT")):
        return ("artifact", "BITING")
    if any(k in up for k in ("HEAD MOVEMENT", "HEAD MOVT", "HEAD MVT")):
        return ("artifact", "HEAD_MOVEMENT")
    if any(k in up for k in ("BODY MOVEMENT", "ATTENDERS MOVE", "SHAKING", "SHAKE", "HAND MOVT", "PT TALKING")):
        return ("artifact", "BODY_MOVEMENT")
    if "MOVEMENT" in up or "MOVT" in up or "ARTIFACT" in up:
        return ("artifact", "MOVEMENT_DRIFT")

    # 5. Quiet / behavioral state anchors (subject to burst-free verification in Stage 4)
    if any(k in up for k in ("NOT CO-OPERATIVE", "TERMINATED", "POOR")):
        return None
    if any(
        k in up
        for k in (
            "POST H V",
            "POST HV",
            "H V",
            "H  V",
            "HV",
            "SLEEPING",
            "SPONTANEOUS SLEEP",
            "SEDATED SLEEP",
            "DROWSY",
            "AWAKE",
            "EYES OPEN",
            "EYES CLOSE",
        )
    ):
        return ("background", "BACKGROUND")

    return None


def harvest_edf_annotations(
    edf_path: str,
    duration_sec: float,
    cfg: AutoLabelConfig | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Stage 1: Read embedded EDF+ annotations (`raw.annotations`) and categorize into
    artifact anchors, non-SSPE neuro stimuli, JERK anchors, and quiet state candidates.
    """
    cfg = cfg or AutoLabelConfig()
    out: dict[str, list[dict[str, Any]]] = {
        "artifacts": [],
        "non_sspe": [],
        "jerks": [],
        "background_candidates": [],
    }

    if not os.path.exists(edf_path):
        return out

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    try:
        anns = raw.annotations
        if anns is None or len(anns) == 0:
            return out
        for onset_raw, dur_raw, desc in zip(anns.onset, anns.duration, anns.description):
            onset = float(onset_raw)
            dur = max(float(dur_raw), 0.0)
            if not np.isfinite(onset) or onset < 0.0 or onset >= duration_sec:
                continue
            mapped = _map_edf_annotation(str(desc))
            if mapped is None:
                continue
            cat, trial_type = mapped
            if cat == "jerk":
                out["jerks"].append(
                    {
                        "onset": onset,
                        "duration": dur,
                        "trial_type": trial_type,
                        "raw_desc": str(desc).strip(),
                        "source": "stage1_edf_ann",
                    }
                )
            elif cat == "artifact":
                eff_dur = dur if dur >= 0.5 else 1.5
                a0 = max(0.0, onset - (0.25 if dur < 0.5 else 0.0))
                a1 = min(duration_sec, max(a0 + 0.5, onset + eff_dur))
                out["artifacts"].append(
                    {
                        "onset": round(a0, 4),
                        "duration": round(a1 - a0, 4),
                        "trial_type": trial_type,
                        "auto_conf": 0.95,
                        "source": "stage1_edf_ann",
                        "raw_desc": str(desc).strip(),
                    }
                )
            elif cat == "non_sspe":
                eff_dur = dur if dur >= 1.0 else 2.0
                a0 = max(0.0, onset)
                a1 = min(duration_sec, a0 + eff_dur)
                out["non_sspe"].append(
                    {
                        "onset": round(a0, 4),
                        "duration": round(a1 - a0, 4),
                        "trial_type": trial_type,
                        "auto_conf": 0.95,
                        "source": "stage1_edf_ann",
                        "raw_desc": str(desc).strip(),
                    }
                )
            elif cat == "background":
                eff_dur = dur if dur >= cfg.bg_min_dur_sec else 4.0
                a0 = max(0.0, onset)
                a1 = min(duration_sec, a0 + eff_dur)
                if a1 - a0 >= cfg.bg_min_dur_sec:
                    out["background_candidates"].append(
                        {
                            "onset": round(a0, 4),
                            "duration": round(a1 - a0, 4),
                            "trial_type": "BACKGROUND",
                            "auto_conf": 0.90,
                            "source": "stage1_edf_ann",
                            "raw_desc": str(desc).strip(),
                        }
                    )
    finally:
        raw.close()
        del raw

    return out


def _compute_core_window_stats(
    core: np.ndarray,
    fs: int,
    sig_cfg: SignalConfig,
    hard_broken_uv: float = 8000.0,
) -> dict[str, float]:
    """Compute biophysical spatial, spectral, and artifact indicators on a `(19, T)` slice."""
    n_ch, n_t = core.shape
    if n_t < 8:
        return {
            "n_good": 0.0,
            "mean_abs_uv": 0.0,
            "max_raw_abs_uv": 0.0,
            "med_p2p_uv": 0.0,
            "q75_p2p_uv": 0.0,
            "max_p2p_uv": 0.0,
            "top1_top2_ratio": 1.0,
            "spatial_generality": 0.0,
            "pop_ratio": 1.0,
            "electrode_pop_ratio": float(np.log1p(1.0)),
            "eog_ratio": 1.0,
            "frontal_eog_ratio": float(np.log1p(1.0)),
            "fp_corr": 0.0,
            "fp_mean_p2p_uv": 0.0,
            "delta_ratio": 0.0,
            "p_3hz_ratio": 0.0,
            "p_slow_ratio": 0.0,
            "hb_ratio": 0.0,
            "bsi": 0.0,
        }

    max_abs_ch = np.max(np.abs(core), axis=1)
    ptp_ch = np.ptp(core, axis=1)
    std_ch = np.std(core, axis=1)
    finite_ch = np.all(np.isfinite(core), axis=1)

    # First identify non-flat, non-saturated channels (allow giant physiological bursts up to hard_broken_uv
    # when generalized across channels; single-channel broken spikes are caught via pop_ratio / hard_broken_uv)
    non_flat = finite_ch & (std_ch >= sig_cfg.flat_channel_std_uv) & (max_abs_ch <= hard_broken_uv)
    med_all_p2p = float(np.median(ptp_ch[non_flat])) if np.any(non_flat) else 0.0
    # A channel is broken/popping if > broken_channel_uv AND > 2.5x the spatial median (i.e. isolated spike)
    # OR if > hard_broken_uv
    good_mask = non_flat & (
        (max_abs_ch <= sig_cfg.broken_channel_uv)
        | (ptp_ch <= 2.5 * max(med_all_p2p, 1.0))
    )
    n_good = int(np.sum(good_mask))
    max_raw_abs = float(np.max(max_abs_ch[finite_ch])) if np.any(finite_ch) else 0.0

    if n_good == 0:
        if not np.any(non_flat):
            return {
                "n_good": 0.0,
                "mean_abs_uv": 0.0,
                "max_raw_abs_uv": max_raw_abs,
                "med_p2p_uv": 0.0,
                "q75_p2p_uv": 0.0,
                "max_p2p_uv": 0.0,
                "top1_top2_ratio": 1.0,
                "spatial_generality": 0.0,
                "pop_ratio": 99.0,
                "electrode_pop_ratio": float(np.log1p(99.0)),
                "eog_ratio": 1.0,
                "frontal_eog_ratio": float(np.log1p(1.0)),
                "fp_corr": 0.0,
                "fp_mean_p2p_uv": 0.0,
                "delta_ratio": 0.0,
                "p_3hz_ratio": 0.0,
                "p_slow_ratio": 0.0,
                "hb_ratio": 0.0,
                "bsi": 0.0,
            }
        eval_mask = non_flat
    else:
        eval_mask = good_mask

    good_idx = np.where(eval_mask)[0]
    g_p2p = ptp_ch[good_idx]
    med_p2p = float(np.median(g_p2p))
    q75_p2p = float(np.percentile(g_p2p, 75))
    q80_p2p = float(np.percentile(g_p2p, 80))
    max_p2p = float(np.max(g_p2p))
    sorted_p2p = np.sort(g_p2p)
    top2_p2p = float(sorted_p2p[-2]) if sorted_p2p.size >= 2 else max_p2p
    top1_top2_ratio = float(max_p2p / (top2_p2p + 1e-6))
    mean_abs_uv = float(np.mean(np.abs(core[good_idx])))

    spatial_gen = float(np.mean(g_p2p >= 0.35 * q80_p2p)) if q80_p2p > 1e-6 else 0.0
    pop_ratio = float(max_p2p / (med_p2p + 1e-6))

    ch_names = list(sig_cfg.standard_10_20)
    fp1_i = ch_names.index("Fp1")
    fp2_i = ch_names.index("Fp2")
    post_idxs = [ch_names.index(c) for c in ("P3", "Pz", "P4", "O1", "O2") if eval_mask[ch_names.index(c)]]
    fp_idxs = [i for i in (fp1_i, fp2_i) if eval_mask[i]]
    if fp_idxs and post_idxs:
        fp_mean_p2p = float(np.mean(ptp_ch[fp_idxs]))
        post_mean_p2p = float(np.mean(ptp_ch[post_idxs]))
        eog_ratio = float(fp_mean_p2p / (post_mean_p2p + 1e-6))
    else:
        fp_mean_p2p = 0.0
        eog_ratio = 1.0

    if eval_mask[fp1_i] and eval_mask[fp2_i]:
        s1 = core[fp1_i] - np.mean(core[fp1_i])
        s2 = core[fp2_i] - np.mean(core[fp2_i])
        denom_fp = float(np.sqrt(np.sum(s1 * s1) * np.sum(s2 * s2)))
        fp_corr = float(np.sum(s1 * s2) / denom_fp) if denom_fp > 1e-12 else 0.0
    else:
        fp_corr = 0.0

    # Spectral distribution across good channels
    cg = core[good_idx].astype(np.float64, copy=False)
    cg = cg - np.mean(cg, axis=1, keepdims=True)
    freqs = np.fft.rfftfreq(n_t, d=1.0 / float(fs))
    psd = np.median(np.abs(np.fft.rfft(cg, axis=1)) ** 2, axis=0)
    p_tot = float(np.sum(psd[(freqs >= 0.5) & (freqs <= 30.0)])) + 1e-12
    p_delta = float(np.sum(psd[(freqs >= 0.5) & (freqs <= 4.0)]))
    p_3hz = float(np.sum(psd[(freqs >= 2.3) & (freqs <= 4.2)]))
    p_slow = float(np.sum(psd[(freqs >= 0.5) & (freqs <= 2.2)]))
    p_hb = float(np.sum(psd[(freqs >= 20.0) & (freqs <= 30.0)]))

    # Reference-invariant lag-tolerant Double-Banana Bilateral Synchrony Index (8 homologous bipolar pairs):
    # Subtracting adjacent scalp electrodes cancels Average-Reference (CAR) zero-sum anti-correlation identically.
    # Averaging SIGNED pair correlations at each shared inter-hemispheric lag ensures random-polarity movement
    # artifacts cancel to ~0 while true bilaterally synchronous Radermecker complexes stay strongly positive.
    ch_map = {c: idx for idx, c in enumerate(sig_cfg.standard_10_20)}
    bipolar_homologous_names = (
        (("Fp1", "F3"), ("Fp2", "F4")),
        (("F3", "C3"), ("F4", "C4")),
        (("C3", "P3"), ("C4", "P4")),
        (("P3", "O1"), ("P4", "O2")),
        (("Fp1", "F7"), ("Fp2", "F8")),
        (("F7", "T3"), ("F8", "T4")),
        (("T3", "T5"), ("T4", "T6")),
        (("T5", "O1"), ("T6", "O2")),
    )
    max_lag = min(int(round(0.25 * fs)), n_t // 4)
    lag_step = max(1, fs // 32)
    valid_pair_sigs: list[tuple[np.ndarray, np.ndarray, float]] = []
    for (la_n, lb_n), (ra_n, rb_n) in bipolar_homologous_names:
        la_i, lb_i, ra_i, rb_i = ch_map[la_n], ch_map[lb_n], ch_map[ra_n], ch_map[rb_n]
        if not (eval_mask[la_i] and eval_mask[lb_i] and eval_mask[ra_i] and eval_mask[rb_i]):
            continue
        dl = (core[la_i] - core[lb_i]).astype(np.float64, copy=False)
        dr = (core[ra_i] - core[rb_i]).astype(np.float64, copy=False)
        dl = dl - np.mean(dl)
        dr = dr - np.mean(dr)
        rms_l = float(np.sqrt(np.mean(dl * dl)))
        rms_r = float(np.sqrt(np.mean(dr * dr)))
        if rms_l <= 1e-8 or rms_r <= 1e-8:
            continue
        lr_bal = min(rms_l, rms_r) / max(rms_l, rms_r, 1e-8)
        valid_pair_sigs.append((dl, dr, lr_bal))
    if valid_pair_sigs:
        best_signed_bsi = -1.0
        for lag in range(-max_lag, max_lag + 1, lag_step):
            lag_vals: list[float] = []
            for dl, dr, lr_bal in valid_pair_sigs:
                if lag == 0:
                    la_s, ra_s = dl, dr
                elif lag > 0:
                    la_s, ra_s = dl[:-lag], dr[lag:]
                else:
                    k = -lag
                    la_s, ra_s = dl[k:], dr[:-k]
                den_lr = float(np.sqrt(np.sum(la_s * la_s) * np.sum(ra_s * ra_s)))
                if den_lr > 1e-12:
                    rv = float(np.sum(la_s * ra_s)) / den_lr
                    lag_vals.append(rv * (0.4 + 0.6 * lr_bal))
            if lag_vals:
                mean_lag = float(np.mean(lag_vals))
                if mean_lag > best_signed_bsi:
                    best_signed_bsi = mean_lag
        bsi = float(max(best_signed_bsi, 0.0))
    else:
        bsi = 0.0

    return {
        "n_good": float(n_good),
        "mean_abs_uv": mean_abs_uv,
        "max_raw_abs_uv": max_raw_abs,
        "med_p2p_uv": med_p2p,
        "q75_p2p_uv": q75_p2p,
        "max_p2p_uv": max_p2p,
        "top1_top2_ratio": top1_top2_ratio,
        "spatial_generality": spatial_gen,
        "pop_ratio": pop_ratio,
        "electrode_pop_ratio": float(np.log1p(max(pop_ratio, 0.0))),
        "eog_ratio": eog_ratio,
        "frontal_eog_ratio": float(np.log1p(max(eog_ratio, 0.0))),
        "fp_corr": fp_corr,
        "fp_mean_p2p_uv": fp_mean_p2p,
        "delta_ratio": float(p_delta / p_tot),
        "p_3hz_ratio": float(p_3hz / p_tot),
        "p_slow_ratio": float(p_slow / p_tot),
        "hb_ratio": float(p_hb / p_tot),
        "bsi": bsi,
    }


def _compute_core_window_stats_batch(
    data_uv: np.ndarray,
    starts: Sequence[int],
    win_samp: int,
    fs: int,
    sig_cfg: SignalConfig,
    hard_broken_uv: float = 8000.0,
    device: str | torch.device = "cpu",
    chunk_size: int = 512,
) -> dict[str, np.ndarray]:
    """
    Batched PyTorch (CUDA/XPU/CPU) computation of core window biophysical & artifact stats.
    Matches `_compute_core_window_stats` across `(W, 19, win_samp)` slices in ~1/30th the time.
    """
    n_win = len(starts)
    keys = (
        "n_good",
        "mean_abs_uv",
        "max_raw_abs_uv",
        "med_p2p_uv",
        "q75_p2p_uv",
        "max_p2p_uv",
        "top1_top2_ratio",
        "spatial_generality",
        "pop_ratio",
        "electrode_pop_ratio",
        "eog_ratio",
        "frontal_eog_ratio",
        "fp_corr",
        "fp_mean_p2p_uv",
        "delta_ratio",
        "p_3hz_ratio",
        "p_slow_ratio",
        "hb_ratio",
        "bsi",
    )
    if n_win == 0 or win_samp < 8:
        return {k: np.zeros(n_win, dtype=np.float64) for k in keys}

    dev = device if isinstance(device, torch.device) else resolve_autolabel_torch_device(str(device))
    n_ch, n_samples = data_uv.shape
    ch_names = list(sig_cfg.standard_10_20)
    fp1_i = ch_names.index("Fp1")
    fp2_i = ch_names.index("Fp2")
    post_idx_t = torch.tensor(
        [ch_names.index(c) for c in ("P3", "Pz", "P4", "O1", "O2")],
        dtype=torch.long,
        device=dev,
    )
    left_i = torch.tensor(list(sig_cfg.left_idx), dtype=torch.long, device=dev)
    right_i = torch.tensor(list(sig_cfg.right_idx), dtype=torch.long, device=dev)

    freqs = np.fft.rfftfreq(win_samp, d=1.0 / float(fs))
    f_tot_m = torch.from_numpy((freqs >= 0.5) & (freqs <= 30.0)).to(dev)
    f_del_m = torch.from_numpy((freqs >= 0.5) & (freqs <= 4.0)).to(dev)
    f_3hz_m = torch.from_numpy((freqs >= 2.3) & (freqs <= 4.2)).to(dev)
    f_slw_m = torch.from_numpy((freqs >= 0.5) & (freqs <= 2.2)).to(dev)
    f_hb_m = torch.from_numpy((freqs >= 20.0) & (freqs <= 30.0)).to(dev)

    max_lag = min(int(round(0.25 * fs)), win_samp // 4)
    lag_step = max(1, fs // 32)
    lags = list(range(-max_lag, max_lag + 1, lag_step))

    data_f32 = np.ascontiguousarray(data_uv, dtype=np.float32)
    data_t = torch.from_numpy(data_f32).to(dev, non_blocking=True)
    rel_idx = torch.arange(win_samp, dtype=torch.long, device=dev)
    starts_arr = np.asarray(starts, dtype=np.int64)

    out: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    with torch.no_grad():
        for b0 in range(0, n_win, chunk_size):
            b1 = min(n_win, b0 + chunk_size)
            st_t = torch.from_numpy(starts_arr[b0:b1]).to(dev)
            idx_mat = torch.clamp(st_t[:, None] + rel_idx[None, :], 0, max(0, n_samples - 1))
            X = data_t[:, idx_mat].permute(1, 0, 2).contiguous()  # (B, C, L)
            B = X.shape[0]

            finite_ch = torch.isfinite(X).all(dim=2)
            X_safe = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            abs_X = X_safe.abs()
            max_abs_ch = abs_X.amax(dim=2)
            ptp_ch = X_safe.amax(dim=2) - X_safe.amin(dim=2)
            std_ch = X_safe.std(dim=2, unbiased=False)

            non_flat = finite_ch & (std_ch >= sig_cfg.flat_channel_std_uv) & (max_abs_ch <= hard_broken_uv)
            any_nf = non_flat.any(dim=1)
            ptp_nf = ptp_ch.masked_fill(~non_flat, float("nan"))
            med_all_p2p = torch.nan_to_num(torch.nanmedian(ptp_nf, dim=1).values, nan=0.0)

            good_mask = non_flat & (
                (max_abs_ch <= sig_cfg.broken_channel_uv)
                | (ptp_ch <= 2.5 * torch.clamp(med_all_p2p[:, None], min=1.0))
            )
            n_good = good_mask.sum(dim=1).to(torch.float64)
            any_good = good_mask.any(dim=1, keepdim=True)
            eval_mask = torch.where(any_good, good_mask, non_flat)

            ptp_eval = ptp_ch.masked_fill(~eval_mask, float("nan"))
            med_p2p = torch.nan_to_num(torch.nanmedian(ptp_eval, dim=1).values, nan=0.0)
            q75_p2p = torch.nan_to_num(torch.nanquantile(ptp_eval, 0.75, dim=1), nan=0.0)
            q80_p2p = torch.nan_to_num(torch.nanquantile(ptp_eval, 0.80, dim=1), nan=0.0)

            ptp_sorted = torch.sort(ptp_ch.masked_fill(~eval_mask, -1.0), dim=1, descending=True).values
            max_p2p = torch.clamp(ptp_sorted[:, 0], min=0.0)
            top2_p2p = torch.where(ptp_sorted[:, 1] >= 0.0, ptp_sorted[:, 1], max_p2p)
            top1_top2 = max_p2p / (top2_p2p + 1e-6)

            eval_cnt = torch.clamp(eval_mask.sum(dim=1), min=1).to(X_safe.dtype)
            mean_abs_uv = (abs_X.mean(dim=2) * eval_mask.to(X_safe.dtype)).sum(dim=1) / eval_cnt
            max_raw_abs = torch.where(
                finite_ch.any(dim=1),
                max_abs_ch.masked_fill(~finite_ch, 0.0).amax(dim=1),
                torch.zeros(B, device=dev, dtype=X_safe.dtype),
            )

            spatial_gen = torch.where(
                q80_p2p > 1e-6,
                ((ptp_ch >= 0.35 * q80_p2p[:, None]) & eval_mask).sum(dim=1).to(X_safe.dtype) / eval_cnt,
                torch.zeros(B, device=dev, dtype=X_safe.dtype),
            )
            pop_ratio = torch.where(
                any_nf,
                max_p2p / (med_p2p + 1e-6),
                torch.full((B,), 99.0, device=dev, dtype=X_safe.dtype),
            )

            fp_mask = eval_mask[:, [fp1_i, fp2_i]]
            post_mask = eval_mask[:, post_idx_t]
            has_fp_post = fp_mask.any(dim=1) & post_mask.any(dim=1)
            fp_cnt = torch.clamp(fp_mask.sum(dim=1), min=1).to(X_safe.dtype)
            post_cnt = torch.clamp(post_mask.sum(dim=1), min=1).to(X_safe.dtype)
            fp_mean_raw = (ptp_ch[:, [fp1_i, fp2_i]] * fp_mask.to(X_safe.dtype)).sum(dim=1) / fp_cnt
            post_mean_raw = (ptp_ch[:, post_idx_t] * post_mask.to(X_safe.dtype)).sum(dim=1) / post_cnt
            fp_mean_p2p = torch.where(has_fp_post, fp_mean_raw, torch.zeros_like(fp_mean_raw))
            eog_ratio = torch.where(
                has_fp_post,
                fp_mean_raw / (post_mean_raw + 1e-6),
                torch.ones_like(fp_mean_raw),
            )

            both_fp = eval_mask[:, fp1_i] & eval_mask[:, fp2_i]
            s1 = X_safe[:, fp1_i, :] - X_safe[:, fp1_i, :].mean(dim=1, keepdim=True)
            s2 = X_safe[:, fp2_i, :] - X_safe[:, fp2_i, :].mean(dim=1, keepdim=True)
            den_fp = torch.sqrt((s1 * s1).sum(dim=1) * (s2 * s2).sum(dim=1))
            fp_corr = torch.where(
                both_fp & (den_fp > 1e-12),
                (s1 * s2).sum(dim=1) / torch.clamp(den_fp, min=1e-12),
                torch.zeros_like(den_fp),
            )

            # Batched spectral ratios across good channels
            X_zc = X_safe - X_safe.mean(dim=2, keepdim=True)
            power = torch.fft.rfft(X_zc, dim=2).abs().square()  # (B, C, F)
            psd = torch.nan_to_num(
                torch.nanmedian(power.masked_fill(~eval_mask[:, :, None], float("nan")), dim=1).values,
                nan=0.0,
            )
            p_tot = psd[:, f_tot_m].sum(dim=1) + 1e-12
            delta_r = psd[:, f_del_m].sum(dim=1) / p_tot
            p3_r = psd[:, f_3hz_m].sum(dim=1) / p_tot
            pslw_r = psd[:, f_slw_m].sum(dim=1) / p_tot
            phb_r = psd[:, f_hb_m].sum(dim=1) / p_tot

            # Reference-invariant batched lag-tolerant Double-Banana BSI across 8 homologous bipolar pairs
            # Average SIGNED pair correlations at each shared lag so random-polarity movement cancels to ~0
            bip_pairs_idx = (
                (ch_names.index("Fp1"), ch_names.index("F3"), ch_names.index("Fp2"), ch_names.index("F4")),
                (ch_names.index("F3"), ch_names.index("C3"), ch_names.index("F4"), ch_names.index("C4")),
                (ch_names.index("C3"), ch_names.index("P3"), ch_names.index("C4"), ch_names.index("P4")),
                (ch_names.index("P3"), ch_names.index("O1"), ch_names.index("P4"), ch_names.index("O2")),
                (ch_names.index("Fp1"), ch_names.index("F7"), ch_names.index("Fp2"), ch_names.index("F8")),
                (ch_names.index("F7"), ch_names.index("T3"), ch_names.index("F8"), ch_names.index("T4")),
                (ch_names.index("T3"), ch_names.index("T5"), ch_names.index("T4"), ch_names.index("T6")),
                (ch_names.index("T5"), ch_names.index("O1"), ch_names.index("T6"), ch_names.index("O2")),
            )
            dl_list, dr_list, ok_list, bal_list = [], [], [], []
            for la_i, lb_i, ra_i, rb_i in bip_pairs_idx:
                p_ok = eval_mask[:, la_i] & eval_mask[:, lb_i] & eval_mask[:, ra_i] & eval_mask[:, rb_i]
                dl = X_safe[:, la_i, :] - X_safe[:, lb_i, :]
                dr = X_safe[:, ra_i, :] - X_safe[:, rb_i, :]
                dl = dl - dl.mean(dim=1, keepdim=True)
                dr = dr - dr.mean(dim=1, keepdim=True)
                rms_l = torch.sqrt((dl * dl).mean(dim=1))
                rms_r = torch.sqrt((dr * dr).mean(dim=1))
                p_ok = p_ok & (rms_l > 1e-8) & (rms_r > 1e-8)
                lr_bal = torch.minimum(rms_l, rms_r) / torch.clamp(torch.maximum(rms_l, rms_r), min=1e-8)
                dl_list.append(dl)
                dr_list.append(dr)
                ok_list.append(p_ok)
                bal_list.append(0.4 + 0.6 * lr_bal)
            DL = torch.stack(dl_list, dim=1)   # (B, 8, L)
            DR = torch.stack(dr_list, dim=1)   # (B, 8, L)
            POK = torch.stack(ok_list, dim=1)  # (B, 8)
            BAL = torch.stack(bal_list, dim=1) # (B, 8)
            pok_f = POK.to(X_safe.dtype)
            pok_cnt = pok_f.sum(dim=1)
            best_bsi = torch.full((B,), -1.0, device=dev, dtype=X_safe.dtype)
            for lag in lags:
                if lag == 0:
                    la_s, ra_s = DL, DR
                elif lag > 0:
                    la_s, ra_s = DL[:, :, :-lag], DR[:, :, lag:]
                else:
                    k = -lag
                    la_s, ra_s = DL[:, :, k:], DR[:, :, :-k]
                den_lr = torch.sqrt((la_s * la_s).sum(dim=2) * (ra_s * ra_s).sum(dim=2))
                rv = torch.where(
                    POK & (den_lr > 1e-12),
                    (la_s * ra_s).sum(dim=2) / torch.clamp(den_lr, min=1e-12),
                    torch.zeros_like(den_lr),
                )
                lag_mean = (rv * BAL * pok_f).sum(dim=1) / torch.clamp(pok_cnt, min=1.0)
                best_bsi = torch.maximum(best_bsi, lag_mean)
            bsi = torch.where(pok_cnt > 0.0, torch.clamp(best_bsi, min=0.0), torch.zeros_like(best_bsi))

            # Zero out non-flat=False entries uniformly
            zero_f = torch.zeros(B, device=dev, dtype=X_safe.dtype)
            batch_map = {
                "n_good": n_good,
                "mean_abs_uv": torch.where(any_nf, mean_abs_uv, zero_f),
                "max_raw_abs_uv": max_raw_abs,
                "med_p2p_uv": torch.where(any_nf, med_p2p, zero_f),
                "q75_p2p_uv": torch.where(any_nf, q75_p2p, zero_f),
                "max_p2p_uv": torch.where(any_nf, max_p2p, zero_f),
                "top1_top2_ratio": torch.where(any_nf, top1_top2, torch.ones_like(zero_f)),
                "spatial_generality": torch.where(any_nf, spatial_gen, zero_f),
                "pop_ratio": pop_ratio,
                "electrode_pop_ratio": torch.log1p(torch.clamp(pop_ratio, min=0.0)),
                "eog_ratio": torch.where(any_nf, eog_ratio, torch.ones_like(zero_f)),
                "frontal_eog_ratio": torch.log1p(torch.clamp(torch.where(any_nf, eog_ratio, torch.ones_like(zero_f)), min=0.0)),
                "fp_corr": torch.where(any_nf, fp_corr, zero_f),
                "fp_mean_p2p_uv": torch.where(any_nf, fp_mean_p2p, zero_f),
                "delta_ratio": torch.where(any_nf, delta_r, zero_f),
                "p_3hz_ratio": torch.where(any_nf, p3_r, zero_f),
                "p_slow_ratio": torch.where(any_nf, pslw_r, zero_f),
                "hb_ratio": torch.where(any_nf, phb_r, zero_f),
                "bsi": torch.where(any_nf, bsi, zero_f),
            }
            for k in keys:
                out[k].append(batch_map[k].detach().cpu().numpy().astype(np.float64))

    return {k: np.concatenate(out[k], axis=0) for k in keys}


def detect_stage2_artifacts(
    data_uv: np.ndarray,
    meta: Mapping[str, Any],
    context_summaries: Mapping[str, Any],
    sig_cfg: SignalConfig,
    cfg: AutoLabelConfig | None = None,
    device: str | torch.device = "cpu",
) -> list[dict[str, Any]]:
    """
    Stage 2: Vectorized / GPU-batched recording scan at 0.5s steps using pre-LPF EMG RMS
    and 0.5-30 Hz channel statistics to detect ELECT_POP, EMG_MUSCLE, EYE_BLINK,
    MOVEMENT_DRIFT, and FLATLINE_SKIP.
    """
    cfg = cfg or AutoLabelConfig()
    fs = int(sig_cfg.fs)
    n_samples = int(data_uv.shape[1])
    duration_sec = float(n_samples) / float(fs)
    if n_samples < fs:
        return []

    step_samp = max(1, int(round(cfg.stage2_step_sec * fs)))
    win_samp = max(16, int(round(cfg.stage2_win_sec * fs)))
    half_win = win_samp // 2

    emg_rms_arr = meta.get("emg_hf_rms_uv")
    baseline_emg = 2.0
    if emg_rms_arr is not None and len(emg_rms_arr) > 0:
        valid_emg = emg_rms_arr[np.isfinite(emg_rms_arr)]
        if valid_emg.size > 0:
            baseline_emg = max(float(np.percentile(valid_emg, 25)), 2.0)

    emg_ratio_16 = context_summaries.get("emg_hf_ratio_16hz")
    ctx_fs = int(context_summaries.get("context_fs", 16))

    centers = list(range(half_win, n_samples - half_win + 1, step_samp))
    if not centers:
        return []
    starts = [max(0, c - half_win) for c in centers]
    batch_stats = _compute_core_window_stats_batch(
        data_uv=data_uv,
        starts=starts,
        win_samp=win_samp,
        fs=fs,
        sig_cfg=sig_cfg,
        hard_broken_uv=cfg.hard_broken_uv,
        device=device,
    )

    frame_hits: dict[str, list[tuple[float, float, float]]] = {
        "FLATLINE_SKIP": [],
        "ELECT_POP": [],
        "EMG_MUSCLE": [],
        "EYE_BLINK": [],
        "MOVEMENT_DRIFT": [],
    }

    has_emg_arr = emg_rms_arr is not None and len(emg_rms_arr) == n_samples
    emg_csum = None
    if has_emg_arr:
        emg_safe = np.nan_to_num(np.asarray(emg_rms_arr, dtype=np.float64), nan=0.0)
        emg_csum = np.concatenate(([0.0], np.cumsum(emg_safe)))

    for idx, center_samp in enumerate(centers):
        s0 = starts[idx]
        s1 = min(n_samples, s0 + win_samp)
        n_good = float(batch_stats["n_good"][idx])
        mean_abs_uv = float(batch_stats["mean_abs_uv"][idx])
        delta_ratio = float(batch_stats["delta_ratio"][idx])
        med_p2p = float(batch_stats["med_p2p_uv"][idx])
        q75_p2p = float(batch_stats["q75_p2p_uv"][idx])
        max_p2p = float(batch_stats["max_p2p_uv"][idx])
        max_raw_abs = float(batch_stats["max_raw_abs_uv"][idx])
        top1_top2 = float(batch_stats["top1_top2_ratio"][idx])
        spatial_gen = float(batch_stats["spatial_generality"][idx])
        pop_ratio = float(batch_stats["pop_ratio"][idx])
        eog_ratio = float(batch_stats["eog_ratio"][idx])
        fp_mean_p2p = float(batch_stats["fp_mean_p2p_uv"][idx])
        fp_corr = float(batch_stats["fp_corr"][idx])

        t_center = float(center_samp) / float(fs)
        f0 = max(0.0, t_center - 0.5 * cfg.stage2_step_sec)
        f1 = min(duration_sec, t_center + 0.5 * cfg.stage2_step_sec)

        # 1. Flatline / broken channels
        if n_good < cfg.min_good_channels or mean_abs_uv < cfg.flatline_max_mean_abs_uv:
            frame_hits["FLATLINE_SKIP"].append((f0, f1, 0.95))
            continue

        # 2. Pre-LPF / high-beta EMG muscle artifact
        emg_hf_ratio = 0.0
        if emg_ratio_16 is not None and len(emg_ratio_16) > 0:
            c16 = int(np.clip(round(t_center * ctx_fs), 0, len(emg_ratio_16) - 1))
            emg_hf_ratio = float(emg_ratio_16[c16])
        emg_rms_local = 0.0
        if emg_csum is not None and s1 > s0:
            emg_rms_local = float((emg_csum[s1] - emg_csum[s0]) / float(s1 - s0))

        is_emg_rms_spike = (
            emg_rms_local > cfg.emg_hf_baseline_mult * baseline_emg
            and emg_rms_local >= cfg.emg_hf_min_rms_uv
            and (emg_hf_ratio >= cfg.emg_hf_rms_min_ratio or delta_ratio < 0.65)
        )
        if is_emg_rms_spike or emg_hf_ratio >= cfg.emg_hf_ratio_thresh:
            conf = min(0.98, 0.72 + 0.25 * max(emg_hf_ratio / 0.4, emg_rms_local / (5.0 * baseline_emg)))
            frame_hits["EMG_MUSCLE"].append((f0, f1, conf))
            continue

        # 3. Single-channel electrode pop or isolated >2000 uV broken spike
        is_focal_pop = top1_top2 >= 1.55 or spatial_gen < 0.65 or med_p2p < 140.0
        if (max_raw_abs > cfg.hard_broken_uv) or (
            max_raw_abs > sig_cfg.broken_channel_uv and pop_ratio >= 2.2 and is_focal_pop
        ) or (
            pop_ratio >= cfg.elect_pop_ratio
            and max_p2p >= cfg.elect_pop_min_p2p_uv
            and is_focal_pop
        ):
            conf = min(0.98, 0.72 + 0.05 * min(pop_ratio, 5.0))
            frame_hits["ELECT_POP"].append((f0, f1, conf))
            continue

        # 4. Frontal eye blink (Fp1/Fp2 dominant and bilaterally correlated)
        if (
            eog_ratio >= cfg.eye_blink_eog_ratio
            and fp_mean_p2p >= cfg.eye_blink_min_fp_uv
            and fp_corr >= cfg.eye_blink_min_corr
        ):
            conf = min(0.96, 0.70 + 0.05 * min(eog_ratio, 5.0))
            frame_hits["EYE_BLINK"].append((f0, f1, conf))
            continue

        # 5. Movement / slow drift
        if (
            q75_p2p >= cfg.movement_min_p2p_uv
            and delta_ratio < cfg.movement_max_delta_ratio
        ) or (
            q75_p2p >= cfg.movement_min_gen_p2p_uv
            and spatial_gen < cfg.movement_max_generality
        ):
            frame_hits["MOVEMENT_DRIFT"].append((f0, f1, 0.80))

    events: list[dict[str, Any]] = []
    for trial_type, hits in frame_hits.items():
        if not hits:
            continue
        merged = _merge_intervals([(a, b) for a, b, _ in hits], max_gap_sec=cfg.stage2_step_sec)
        for ma, mb in merged:
            confs = [c for a, b, c in hits if b > ma and a < mb]
            events.append(
                {
                    "onset": round(ma, 4),
                    "duration": round(max(0.25, mb - ma), 4),
                    "trial_type": trial_type,
                    "auto_conf": round(float(np.mean(confs)) if confs else 0.85, 4),
                    "source": "stage2_signal",
                }
            )
    events.sort(key=lambda e: float(e["onset"]))
    return events


def _estimate_burst_span_16hz(
    env_16hz: np.ndarray,
    pk_idx: int,
    quiet_floor: float,
    max_half_samples: int = 64,
) -> tuple[float, float, float]:
    """
    Estimate burst `(onset_sec, end_sec, w50_sec)` around `pk_idx` at 16 Hz.
    """
    n = env_16hz.shape[0]
    if n == 0:
        return 0.0, 0.5, 0.5

    pk_val = float(env_16hz[pk_idx])
    fl_left = env_16hz[max(0, pk_idx - 80) : max(0, pk_idx - 8)]
    fl_right = env_16hz[min(n, pk_idx + 8) : min(n, pk_idx + 80)]
    flanks = np.concatenate([fl_left, fl_right])
    local_base = float(np.percentile(flanks, 25)) if flanks.size > 0 else quiet_floor
    local_base = max(local_base, quiet_floor * 0.7)

    half_thresh = local_base + 0.42 * max(pk_val - local_base, 0.0)
    low_thresh = local_base + 0.25 * max(pk_val - local_base, 0.0)

    # W50 width (for absence/ictal sustained-train detection)
    l50 = pk_idx
    while l50 > 0 and (pk_idx - l50) < max_half_samples * 2 and env_16hz[l50 - 1] >= half_thresh:
        l50 -= 1
    r50 = pk_idx
    while r50 + 1 < n and (r50 - pk_idx) < max_half_samples * 2 and env_16hz[r50 + 1] >= half_thresh:
        r50 += 1
    w50_sec = float(max(1, r50 - l50)) / 16.0

    # Complex boundary (descend to 25% prominence or local minimum within +-4s)
    l_bound = pk_idx
    while l_bound > 0 and (pk_idx - l_bound) < max_half_samples:
        if env_16hz[l_bound - 1] < low_thresh:
            break
        if env_16hz[l_bound - 1] > env_16hz[l_bound] * 1.15 and (pk_idx - l_bound) >= 4:
            break
        l_bound -= 1

    r_bound = pk_idx
    while r_bound + 1 < n and (r_bound - pk_idx) < max_half_samples:
        if env_16hz[r_bound + 1] < low_thresh:
            break
        if env_16hz[r_bound + 1] > env_16hz[r_bound] * 1.15 and (r_bound - pk_idx) >= 4:
            break
        r_bound += 1

    onset_sec = float(l_bound) / 16.0
    end_sec = float(r_bound + 1) / 16.0
    return onset_sec, max(end_sec, onset_sec + 0.25), w50_sec


def _compute_recording_stereotypy_and_template(
    raw_stack: np.ndarray,
    good_ch_mask: np.ndarray,
    top_idxs: np.ndarray,
    fs: int,
    cz_idx: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Phase-center burst windows around their dominant generalized peak within +-0.5s,
    polarity-align (`align_burst_polarities`), build the canonical 19-ch template,
    and compute lag-tolerant stereotypy R.
    """
    n_cand, n_ch, win_len = raw_stack.shape
    c_mid = win_len // 2
    g_idx = np.where(good_ch_mask)[0]
    if g_idx.size == 0:
        g_idx = np.arange(n_ch)

    # Center each burst on its strongest absolute deflection across good channels within +-0.5s
    search_half = min(int(round(0.5 * fs)), win_len // 4)
    centered = np.empty_like(raw_stack)
    for i in range(n_cand):
        arr = raw_stack[i]
        # Sum of squared amplitude across good channels smoothed lightly (~60 ms)
        pow_1d = np.mean(arr[g_idx, c_mid - search_half : c_mid + search_half] ** 2, axis=0)
        pk_off = int(np.argmax(pow_1d)) - search_half
        shift = -pk_off
        if shift == 0:
            centered[i] = arr
        elif shift > 0:
            centered[i, :, shift:] = arr[:, : win_len - shift]
            centered[i, :, :shift] = arr[:, :1]
        else:
            k = -shift
            centered[i, :, : win_len - k] = arr[:, k:]
            centered[i, :, win_len - k :] = arr[:, -1:]

    # Polarity-align using Cz (or best good central channel if Cz is bad)
    align_ch = cz_idx if good_ch_mask[cz_idx] else int(g_idx[0])
    aligned = align_burst_polarities(centered, cz_idx=align_ch)

    core_half = min(256, win_len // 4)  # +-1.0s
    aligned_cores = aligned[:, :, c_mid - core_half : c_mid + core_half]

    template_core = np.median(aligned_cores[top_idxs], axis=0)

    # Compute lag-tolerant pairwise correlation across top candidates for stereotypy
    top_sub = aligned_cores[top_idxs][:, g_idx, :].astype(np.float64, copy=False)
    m = top_sub.shape[0]
    if m < 2:
        return aligned_cores, template_core, 0.60

    max_lag = min(int(round(0.35 * fs)), core_half // 2)
    lag_step = max(1, fs // 32)  # 8 samples = ~31ms step
    lags = range(-max_lag, max_lag + 1, lag_step)

    # Pre-normalize inner slice [-0.65s, +0.65s] for fast lag search
    inner_0 = max_lag
    inner_1 = top_sub.shape[2] - max_lag
    if inner_1 - inner_0 < 32:
        inner_0, inner_1 = 0, top_sub.shape[2]
        lags = [0]

    ref_vecs = top_sub[:, :, inner_0:inner_1]
    ref_vecs = ref_vecs - np.mean(ref_vecs, axis=2, keepdims=True)
    ref_flat = ref_vecs.reshape(m, -1)
    ref_flat = ref_flat / np.maximum(np.linalg.norm(ref_flat, axis=1, keepdims=True), 1e-8)

    # Best |corr| over lags for each pair (i, j)
    best_corr = np.abs(ref_flat @ ref_flat.T)
    for lag in lags:
        if lag == 0:
            continue
        shifted = top_sub[:, :, inner_0 + lag : inner_1 + lag]
        shifted = shifted - np.mean(shifted, axis=2, keepdims=True)
        sh_flat = shifted.reshape(m, -1)
        sh_flat = sh_flat / np.maximum(np.linalg.norm(sh_flat, axis=1, keepdims=True), 1e-8)
        c_mat = np.abs(ref_flat @ sh_flat.T)
        best_corr = np.maximum(best_corr, c_mat)

    tri_r, tri_c = np.triu_indices(m, k=1)
    stereotypy_r = float(np.clip(np.median(best_corr[tri_r, tri_c]), 0.0, 1.0))
    return aligned_cores, template_core, stereotypy_r


def _lag_tolerant_template_corr(
    cand_core: np.ndarray,
    tmpl_core: np.ndarray,
    g_idx: np.ndarray,
    fs: int,
) -> float:
    """Compute max |Pearson r| between candidate and canonical template over +-0.35s lag."""
    c_sub = cand_core[g_idx].astype(np.float64, copy=False)
    t_sub = tmpl_core[g_idx].astype(np.float64, copy=False)
    n_t = c_sub.shape[1]
    max_lag = min(int(round(0.35 * fs)), n_t // 4)
    inner_0 = max_lag
    inner_1 = n_t - max_lag
    if inner_1 - inner_0 < 32:
        t_flat = (t_sub - np.mean(t_sub, axis=1, keepdims=True)).ravel()
        c_flat = (c_sub - np.mean(c_sub, axis=1, keepdims=True)).ravel()
        denom = max(float(np.linalg.norm(t_flat) * np.linalg.norm(c_flat)), 1e-8)
        return float(np.clip(abs(float(np.dot(t_flat, c_flat))) / denom, 0.0, 1.0))

    t_in = t_sub[:, inner_0:inner_1]
    t_in = (t_in - np.mean(t_in, axis=1, keepdims=True)).ravel()
    t_norm = max(float(np.linalg.norm(t_in)), 1e-8)

    lag_step = max(1, fs // 32)
    best_r = 0.0
    for lag in range(-max_lag, max_lag + 1, lag_step):
        c_in = c_sub[:, inner_0 + lag : inner_1 + lag]
        c_in = (c_in - np.mean(c_in, axis=1, keepdims=True)).ravel()
        c_norm = max(float(np.linalg.norm(c_in)), 1e-8)
        r = abs(float(np.dot(t_in, c_in))) / (t_norm * c_norm)
        if r > best_r:
            best_r = r
    return float(np.clip(best_r, 0.0, 1.0))


def _lag_tolerant_template_corr_batch(
    aligned_cores: np.ndarray,
    tmpl_core: np.ndarray,
    g_idx: np.ndarray,
    fs: int,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Batched PyTorch (CUDA/XPU/CPU) max |Pearson r| across all candidates & lags."""
    n_cand = aligned_cores.shape[0]
    if n_cand == 0:
        return np.empty(0, dtype=np.float64)
    dev = device if isinstance(device, torch.device) else resolve_autolabel_torch_device(str(device))
    with torch.no_grad():
        c_sub = torch.from_numpy(np.ascontiguousarray(aligned_cores[:, g_idx, :], dtype=np.float32)).to(dev)
        t_sub = torch.from_numpy(np.ascontiguousarray(tmpl_core[g_idx, :], dtype=np.float32)).to(dev)
        n_t = c_sub.shape[2]
        max_lag = min(int(round(0.35 * fs)), n_t // 4)
        inner_0 = max_lag
        inner_1 = n_t - max_lag
        if inner_1 - inner_0 < 32:
            t_in = (t_sub - t_sub.mean(dim=1, keepdim=True)).reshape(-1)
            c_in = (c_sub - c_sub.mean(dim=2, keepdim=True)).reshape(n_cand, -1)
            den = torch.clamp(torch.linalg.norm(t_in) * torch.linalg.norm(c_in, dim=1), min=1e-8)
            r = torch.clamp((c_in @ t_in).abs() / den, 0.0, 1.0)
            return r.detach().cpu().numpy().astype(np.float64)

        t_in = t_sub[:, inner_0:inner_1]
        t_in = (t_in - t_in.mean(dim=1, keepdim=True)).reshape(-1)
        t_norm = torch.clamp(torch.linalg.norm(t_in), min=1e-8)

        lag_step = max(1, fs // 32)
        best_r = torch.zeros(n_cand, device=dev, dtype=torch.float32)
        for lag in range(-max_lag, max_lag + 1, lag_step):
            c_in = c_sub[:, :, inner_0 + lag : inner_1 + lag]
            c_in = (c_in - c_in.mean(dim=2, keepdim=True)).reshape(n_cand, -1)
            c_norm = torch.clamp(torch.linalg.norm(c_in, dim=1), min=1e-8)
            r = (c_in @ t_in).abs() / (t_norm * c_norm)
            best_r = torch.maximum(best_r, r)
        return torch.clamp(best_r, 0.0, 1.0).detach().cpu().numpy().astype(np.float64)


def detect_stage3_sspe(
    data_uv: np.ndarray,
    meta: Mapping[str, Any],
    context_summaries: Mapping[str, Any],
    stage1: Mapping[str, list[dict[str, Any]]],
    stage2_artifacts: Sequence[Mapping[str, Any]],
    sig_cfg: SignalConfig,
    cfg: AutoLabelConfig | None = None,
    device: str | torch.device = "cpu",
    inference_engine: Any = None,
) -> dict[str, Any]:
    """
    Stage 3: Patient-adaptive 2-pass Radermecker complex detector.

    Returns dict with keys:
    - `'sspe'`: list of confident SSPE event dicts
    - `'ambiguous'`: list of AMBIGUOUS_SKIP event dicts
    - `'vetoed_non_sspe'`: list of NON_SSPE_NEURO event dicts vetoed by rhythmicity/mimic checks
    - `'diagnostics'`: recording-level summary metrics
    """
    cfg = cfg or AutoLabelConfig()
    fs = int(sig_cfg.fs)
    n_samples = int(data_uv.shape[1])
    duration_sec = float(n_samples) / float(fs)
    env_16hz = np.asarray(context_summaries["env_16hz"], dtype=np.float64)
    macro_16hz = np.asarray(context_summaries["macro_16hz"], dtype=np.float64)
    fast_16hz = np.asarray(context_summaries["fast_16hz"], dtype=np.float64)
    emg_16hz = np.asarray(context_summaries["emg_hf_ratio_16hz"], dtype=np.float64)

    if env_16hz.size < 16:
        return {"sspe": [], "ambiguous": [], "vetoed_non_sspe": [], "diagnostics": {}}

    # Recording-level quiet floor (clamped >= 5.0 uV so burst-suppression flatlines don't inflate SNR)
    raw_q25 = float(np.percentile(env_16hz, 25))
    quiet_floor = max(raw_q25, 5.0)
    is_suppressed_bg = raw_q25 < 4.0

    # Hilbert magnitude envelope @ 16 Hz (phase-invariant complex width without 1Hz zero-crossing dips)
    d64 = data_uv[:, :: max(1, fs // 64)]
    from scipy.signal import hilbert as _scipy_hilbert
    h_med = np.median(np.abs(_scipy_hilbert(d64, axis=1)), axis=0)
    h_trim = (h_med.shape[0] // 4) * 4
    hilb_16hz = h_med[:h_trim].reshape(-1, 4).mean(axis=1) if h_trim >= 4 else env_16hz.copy()
    hilb_q25 = max(float(np.percentile(hilb_16hz, 25)), 5.0) if hilb_16hz.size > 0 else quiet_floor

    # Lightly smoothed envelope (~0.3s Hanning @ 16Hz) and 1s envelope for sustained-train check
    kernel = np.hanning(7)[1:-1]
    kernel = kernel / np.sum(kernel)
    env_smooth = np.convolve(env_16hz, kernel, mode="same")
    env_1s = np.convolve(env_16hz, np.ones(16, dtype=np.float64) / 16.0, mode="same")

    # Build hard artifact exclusion intervals from Stage 1 & Stage 2
    art_intervals: list[tuple[float, float]] = []
    for ev in list(stage1.get("artifacts", [])) + list(stage2_artifacts):
        a0 = float(ev["onset"])
        a1 = a0 + float(ev["duration"])
        art_intervals.append((a0, a1))

    non_sspe_intervals = [
        (float(ev["onset"]), float(ev["onset"]) + float(ev["duration"]))
        for ev in stage1.get("non_sspe", [])
    ]

    # ------------------------------------------------------------------
    # Pass 1: Candidate Peak Discovery + Neurophysiological Complex Merge
    # ------------------------------------------------------------------
    min_dist_16 = max(4, int(round(cfg.sspe_min_peak_distance_sec * 16.0)))
    height_thresh = quiet_floor * 1.60
    raw_peaks_16, _ = find_peaks(
        env_smooth,
        height=height_thresh,
        distance=min_dist_16,
        prominence=quiet_floor * 0.48,
    )

    # Merge tight micro-ripples within 0.70s; wider multi-phasic complex splits are
    # resolved in Pass 2 via burst-island span NMS so adjacent sharp bursts stay separate.
    merged_peaks_16: list[int] = []
    short_merge_16 = int(round(0.70 * 16.0))
    for pk in raw_peaks_16:
        pk_i = int(pk)
        if not merged_peaks_16:
            merged_peaks_16.append(pk_i)
            continue
        prev = merged_peaks_16[-1]
        gap = pk_i - prev
        if gap <= short_merge_16:
            sm_valley = float(np.min(env_smooth[prev : pk_i + 1]))
            min_sm_pk = float(min(env_smooth[prev], env_smooth[pk_i]))
            if sm_valley >= 0.65 * min_sm_pk:
                if env_smooth[pk_i] > env_smooth[prev]:
                    merged_peaks_16[-1] = pk_i
                continue
        merged_peaks_16.append(pk_i)

    # Map Stage 1 JERK anchors onto their generalized delta burst peaks in [-3.5s, +1.5s]
    jerk_peaks_16: dict[int, dict[str, Any]] = {}
    for jk in stage1.get("jerks", []):
        t_jk = float(jk["onset"])
        i0 = max(0, int(round((t_jk - cfg.jerk_search_back_sec) * 16.0)))
        i1 = min(env_16hz.size, int(round((t_jk + cfg.jerk_search_fwd_sec) * 16.0)) + 1)
        if i1 <= i0:
            continue
        pk_local = i0 + int(np.argmax(env_16hz[i0:i1]))
        # Snap to existing merged peak if within 1.2s
        snap_idx = None
        for mp in merged_peaks_16:
            if abs(mp - pk_local) <= int(round(1.2 * 16.0)):
                snap_idx = mp
                break
        if snap_idx is not None:
            jerk_peaks_16[snap_idx] = jk
        else:
            merged_peaks_16.append(pk_local)
            jerk_peaks_16[pk_local] = jk

    merged_peaks_16 = sorted(set(merged_peaks_16))

    candidates: list[dict[str, Any]] = []
    win_samp = int(sig_cfg.window_samples)
    half_win_samp = win_samp // 2
    half_core_samp = max(1, int(round(1.5 * fs)))
    full_core_samp = 2 * half_core_samp

    # Pre-filter peaks clear of Stage 1/2 artifacts & PHOTIC and batch full-core stats on device
    active_pks: list[tuple[int, float, bool]] = []
    batch_starts: list[int] = []
    batch_map_idx: dict[int, int] = {}
    for pk16 in merged_peaks_16:
        t_pk = float(pk16) / 16.0
        is_jerk = pk16 in jerk_peaks_16
        if not is_jerk and _intervals_overlap(t_pk - 0.15, t_pk + 0.15, art_intervals):
            continue
        if _intervals_overlap(t_pk - 0.15, t_pk + 0.15, non_sspe_intervals):
            continue
        pk_samp = int(round(t_pk * fs))
        c0 = pk_samp - half_core_samp
        c1 = pk_samp + half_core_samp
        if c0 >= 0 and c1 <= n_samples:
            batch_map_idx[pk16] = len(batch_starts)
            batch_starts.append(c0)
        active_pks.append((pk16, t_pk, is_jerk))

    core_batch_stats = (
        _compute_core_window_stats_batch(
            data_uv=data_uv,
            starts=batch_starts,
            win_samp=full_core_samp,
            fs=fs,
            sig_cfg=sig_cfg,
            hard_broken_uv=cfg.hard_broken_uv,
            device=device,
        )
        if batch_starts
        else {}
    )

    for pk16, t_pk, is_jerk in active_pks:
        pk_val = float(env_16hz[pk16])
        pk_ratio_q25 = pk_val / quiet_floor

        # Flank trough in [-5.0s, -0.5s] U [+0.5s, +5.0s]
        fl_l = env_16hz[max(0, pk16 - 80) : max(0, pk16 - 8)]
        fl_r = env_16hz[min(env_16hz.size, pk16 + 8) : min(env_16hz.size, pk16 + 80)]
        flanks = np.concatenate([fl_l, fl_r])
        flank_trough = float(np.percentile(flanks, 25)) if flanks.size > 0 else quiet_floor
        flank_contrast = pk_val / max(flank_trough, 1.0)

        onset_s, end_s, w50_s = _estimate_burst_span_16hz(env_16hz, pk16, quiet_floor=quiet_floor)
        dur_s = end_s - onset_s

        pk_samp = int(round(t_pk * fs))
        if pk16 in batch_map_idx:
            bi = batch_map_idx[pk16]
            st = {k: float(v[bi]) for k, v in core_batch_stats.items()}
        else:
            c0 = max(0, pk_samp - half_core_samp)
            c1 = min(n_samples, pk_samp + half_core_samp)
            st = _compute_core_window_stats(
                data_uv[:, c0:c1], fs=fs, sig_cfg=sig_cfg, hard_broken_uv=cfg.hard_broken_uv
            )

        # Sustained 1s-RMS burst span around pk16:
        # - `dur_1s_sec` (at 2.0*q25, 0.35*pk) detects 8-15s absence/ictal trains
        # - `dur_1s_wide` (at 1.60*q25, 0.25*pk) measures full complex envelope width
        thr_1s = max(2.0 * quiet_floor, float(env_1s[pk16]) * 0.35)
        l_1s, r_1s = pk16, pk16
        while l_1s > 0 and (pk16 - l_1s) < 240 and env_1s[l_1s - 1] >= thr_1s:
            l_1s -= 1
        while r_1s + 1 < env_1s.size and (r_1s - pk16) < 240 and env_1s[r_1s + 1] >= thr_1s:
            r_1s += 1
        dur_1s_sec = float(r_1s - l_1s + 1) / 16.0

        # Hilbert envelope width above max(1.8*hilb_q25, 0.30*peak) for sharp vs wide complex separation
        h_pk = int(np.clip(pk16, 0, hilb_16hz.size - 1))
        thr_h = max(1.8 * hilb_q25, float(hilb_16hz[h_pk]) * 0.30)
        lh, rh = h_pk, h_pk
        while lh > 0 and (h_pk - lh) < 96 and hilb_16hz[lh - 1] >= thr_h:
            lh -= 1
        while rh + 1 < hilb_16hz.size and (rh - h_pk) < 96 and hilb_16hz[rh + 1] >= thr_h:
            rh += 1
        hilb_w_sec = float(rh - lh + 1) / 16.0

        c16 = int(np.clip(pk16, 0, emg_16hz.size - 1))
        emg_r = float(emg_16hz[c16])
        mac_r = float(macro_16hz[c16])
        fst_r = float(fast_16hz[c16])

        # Stage 1 JERK anchor gate
        if is_jerk:
            if (
                emg_r < cfg.jerk_max_emg_ratio
                and st["electrode_pop_ratio"] < cfg.jerk_max_pop_ratio
                and st["delta_ratio"] >= cfg.jerk_min_delta_ratio
                and st["spatial_generality"] >= cfg.jerk_min_generality
                and pk_ratio_q25 >= 1.5
            ):
                pass_stage1_jerk = True
            else:
                continue
        else:
            pass_stage1_jerk = False
            # Pass 1 neurophysiology gates
            if pk_val < cfg.sspe_min_peak_uv or st["med_p2p_uv"] < cfg.sspe_min_med_p2p_uv:
                continue
            if pk_ratio_q25 < cfg.sspe_prominence_mult:
                continue
            if flank_contrast < cfg.sspe_flank_contrast:
                continue
            if st["n_good"] < cfg.min_good_channels:
                continue
            if st["spatial_generality"] < cfg.sspe_min_generality:
                continue
            if st["electrode_pop_ratio"] >= cfg.sspe_max_pop_ratio:
                continue
            if st["frontal_eog_ratio"] >= cfg.sspe_max_eog_ratio:
                continue
            if emg_r >= cfg.sspe_max_emg_ratio:
                continue
            if st["delta_ratio"] < cfg.sspe_min_delta_ratio:
                continue
            if st["bsi"] < cfg.sspe_min_bsi:
                continue
            if dur_s < cfg.sspe_min_dur_sec:
                continue

        # Extract 8s centered window with edge-padding for Pass 2 template matching
        w0 = pk_samp - half_win_samp
        w1 = w0 + win_samp
        win_arr = np.empty((data_uv.shape[0], win_samp), dtype=np.float32)
        if w0 >= 0 and w1 <= n_samples:
            win_arr[:] = data_uv[:, w0:w1]
        else:
            src0 = max(0, w0)
            src1 = min(n_samples, w1)
            dst0 = src0 - w0
            dst1 = dst0 + (src1 - src0)
            if src1 > src0:
                win_arr[:, dst0:dst1] = data_uv[:, src0:src1]
                if dst0 > 0:
                    win_arr[:, :dst0] = win_arr[:, dst0 : dst0 + 1]
                if dst1 < win_samp:
                    win_arr[:, dst1:] = win_arr[:, dst1 - 1 : dst1]
            else:
                win_arr.fill(0.0)

        candidates.append(
            {
                "pk16": int(pk16),
                "t_peak": float(t_pk),
                "onset": float(max(0.0, onset_s)),
                "duration": float(min(cfg.sspe_max_dur_sec, dur_s)),
                "w50_sec": float(w50_s),
                "dur_1s_sec": float(dur_1s_sec),
                "hilb_w_sec": float(hilb_w_sec),
                "is_jerk_anchor": bool(pass_stage1_jerk),
                "pk_ratio_q25": float(pk_ratio_q25),
                "flank_contrast": float(flank_contrast),
                "spatial_generality": float(st["spatial_generality"]),
                "electrode_pop_ratio": float(st["electrode_pop_ratio"]),
                "frontal_eog_ratio": float(st["frontal_eog_ratio"]),
                "emg_hf_ratio": float(emg_r),
                "delta_ratio": float(st["delta_ratio"]),
                "p_3hz_ratio": float(st["p_3hz_ratio"]),
                "p_slow_ratio": float(st["p_slow_ratio"]),
                "bsi": float(st["bsi"]),
                "macro_periodicity": float(mac_r),
                "fast_rhythmicity": float(fst_r),
                "window_8s": win_arr,
            }
        )

    if not candidates:
        return {
            "sspe": [],
            "ambiguous": [],
            "vetoed_non_sspe": [],
            "diagnostics": {
                "quiet_floor_uv": round(quiet_floor, 3),
                "raw_q25_uv": round(raw_q25, 3),
                "n_pass1_candidates": 0,
                "recording_stereotypy_r": 0.0,
            },
        }

    # ------------------------------------------------------------------
    # Pass 2: Phase-Centered Polarity-Aligned Canonical Template & Mimic Veto
    # ------------------------------------------------------------------
    cz_idx = list(sig_cfg.standard_10_20).index("Cz")
    raw_stack = np.stack([c["window_8s"] for c in candidates], axis=0)

    # Recording-level good channels (avoid flat/broken channels distorting template correlation)
    ch_std = np.std(data_uv[:, :: max(1, fs // 32)], axis=1)
    ch_max = np.max(np.abs(data_uv[:, :: max(1, fs // 32)]), axis=1)
    rec_good_mask = (ch_std >= sig_cfg.flat_channel_std_uv) & (ch_max <= cfg.hard_broken_uv)
    g_idx = np.where(rec_good_mask)[0]
    if g_idx.size == 0:
        rec_good_mask = ch_std >= sig_cfg.flat_channel_std_uv
        g_idx = np.where(rec_good_mask)[0]
    if g_idx.size == 0:
        rec_good_mask = np.ones(data_uv.shape[0], dtype=bool)
        g_idx = np.arange(data_uv.shape[0])

    # Preliminary quality rank to select clean bursts for building the canonical template
    prelim_scores = np.array(
        [
            0.30 * min(c["pk_ratio_q25"] / 6.0, 1.0)
            + 0.25 * min(c["delta_ratio"], 1.0)
            + 0.25 * c["spatial_generality"]
            + 0.20 * max(0.0, c["bsi"])
            - (0.50 if c["fast_rhythmicity"] >= cfg.sspe_fast_veto_abs else 0.0)
            + (0.30 if c["is_jerk_anchor"] else 0.0)
            for c in candidates
        ],
        dtype=np.float64,
    )
    n_cand = len(candidates)
    n_top = min(24, max(3, (n_cand + 1) // 2)) if n_cand >= 3 else n_cand
    top_idxs = np.argsort(-prelim_scores)[:n_top]

    aligned_cores, template_core, stereotypy_r = _compute_recording_stereotypy_and_template(
        raw_stack=raw_stack,
        good_ch_mask=rec_good_mask,
        top_idxs=top_idxs,
        fs=fs,
        cz_idx=cz_idx,
    )

    rec_q50_uv = max(float(np.percentile(env_16hz, 50)), quiet_floor)
    rec_q99_uv = float(np.percentile(env_16hz, 99))
    rec_q97_ratio = float(np.percentile(env_16hz, 97)) / quiet_floor
    giant_to_q50 = rec_q99_uv / rec_q50_uv
    rec_q99_ratio = rec_q99_uv / quiet_floor

    # Wide polyphasic complex detector: measure 75th-percentile 2s-smoothed burst-island duration.
    # Recordings with broad 3.4s+ multi-phasic complexes (SUB_3, SUB_4, SUB_6, SUB_7, sub_c_001/032)
    # benefit from intra-complex plateau merging up to 3.6s, while sharp doublet trains (SUB_1: 2.91s)
    # keep tight 0.75s separation so adjacent sharp complexes are never merged.
    env_2s = np.convolve(env_16hz, np.ones(32, dtype=np.float64) / 32.0, mode="same")
    ab2 = env_2s >= (1.75 * quiet_floor)
    ed2 = np.diff(np.concatenate(([0], ab2.astype(np.int8), [0])))
    st2 = np.where(ed2 == 1)[0]
    en2 = np.where(ed2 == -1)[0]
    isl_2s = (en2 - st2) / 16.0 if st2.size > 0 else np.empty(0, dtype=np.float64)
    p75_2s_island = float(np.percentile(isl_2s, 75)) if isl_2s.size > 0 else 0.0
    is_wide_complex_rec = p75_2s_island >= 3.15
    rec_macro_med = float(np.median([c["macro_periodicity"] for c in candidates]))
    rec_fast_med = float(np.median([c["fast_rhythmicity"] for c in candidates]))
    rec_is_fast_mimic = (
        rec_fast_med >= cfg.sspe_fast_veto_abs
        or (rec_fast_med >= cfg.sspe_fast_veto_rel and rec_fast_med > rec_macro_med + cfg.sspe_fast_veto_margin)
    )

    r_tmpls = (
        np.full(n_cand, 0.65, dtype=np.float64)
        if n_cand == 1
        else _lag_tolerant_template_corr_batch(
            aligned_cores, template_core, g_idx=g_idx, fs=fs, device=device
        )
    )

    # Optional OpenVINO Intel Arc GPU / PyTorch GPU neural adjudicator (--ai-verify)
    ai_probs_cand: np.ndarray | None = None
    if inference_engine is not None and n_cand > 0 and n_samples >= win_samp:
        try:
            cwt_sum = precompute_recording_cwt_summaries(data_uv, cfg=sig_cfg)
            max_start = max(0, n_samples - win_samp)
            win_starts = np.asarray(
                [int(np.clip(int(round(c["t_peak"] * fs)) - half_win_samp, 0, max_start)) for c in candidates],
                dtype=np.int64,
            )
            feats = extract_window_features_batch(
                data_uv=data_uv,
                start_indices=win_starts,
                cwt_summaries=cwt_sum,
                cfg=sig_cfg,
                context_summaries=context_summaries,
            )
            ai_res = inference_engine.predict_batch(
                feats["norm_wins"],
                feats["physics_14d"],
                tta=True,
            )
            ai_probs_cand = np.asarray(ai_res["probs"], dtype=np.float64)
        except Exception as exc:
            logger.warning("Optional AI-verify pass failed; continuing with pure DSP labels: %s", exc)
            ai_probs_cand = None

    sspe_out: list[dict[str, Any]] = []
    ambig_out: list[dict[str, Any]] = []
    veto_out: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        r_tmpl = float(r_tmpls[idx])

        # Rhythmic / seizure / absence / burst-suppression vetoes
        is_sustained_absence = (
            cand["w50_sec"] > cfg.sspe_max_sustained_w50_sec
            or cand["dur_1s_sec"] > cfg.sspe_max_sustained_1s_sec
            or (
                cand["p_3hz_ratio"] >= cfg.absence_3hz_power_thresh
                and cand["p_slow_ratio"] < cfg.absence_slow_delta_ceil
            )
        )
        is_fast_train = (
            cand["fast_rhythmicity"] >= cfg.sspe_fast_veto_abs
            or (
                cand["fast_rhythmicity"] >= cfg.sspe_fast_veto_rel
                and cand["fast_rhythmicity"] > cand["macro_periodicity"] + cfg.sspe_fast_veto_margin
            )
        )
        is_polymorphic_bs = is_suppressed_bg and (cand["delta_ratio"] < 0.62 or stereotypy_r < 0.35)

        if (is_sustained_absence or is_fast_train or rec_is_fast_mimic or is_polymorphic_bs) and not cand["is_jerk_anchor"]:
            veto_out.append(
                {
                    "onset": round(cand["onset"], 4),
                    "duration": round(cand["duration"], 4),
                    "trial_type": "NON_SSPE_NEURO",
                    "auto_conf": 0.85,
                    "source": "stage3_mimic_veto",
                }
            )
            continue

        # Composite biophysical + morphology confidence in [0, 1]
        # Patient-adaptive amplitude scale: compare against both quiet_floor AND recording burst scale
        s_amp_floor = float(np.clip((cand["pk_ratio_q25"] - 1.9) / 4.0, 0.0, 1.0))
        scale_target = max(0.38 * min(rec_q97_ratio, 18.0), 2.5)
        s_amp_rel = float(np.clip(cand["pk_ratio_q25"] / scale_target, 0.0, 1.0))
        s_amp = 0.45 * s_amp_floor + 0.55 * s_amp_rel

        # Amplitude & burst-scale gate:
        # 1) When patient has sparse giant bursts (q99/q50 >= 6.0, e.g. SUB_4, SUB_5),
        #    background ripples (<0.53*q99_ratio) are demoted to AMBIGUOUS_SKIP.
        #    For 5.0 <= q99/q50 < 6.0 (SUB_6, sub_c_017, sub_c_024), demote below 0.46*q99_ratio.
        # 2) When stereotyped high-amplitude complexes dominate (rec_q97_ratio >= 5.0, stereo >= 0.45),
        #    low-amplitude waves below 0.55*rec_q97_ratio are demoted cleanly without hurting SUB_1/015.
        scale_gate = 1.0
        if not cand["is_jerk_anchor"]:
            if giant_to_q50 >= 6.0:
                min_giant_ratio = max(0.53 * min(rec_q99_ratio, 18.0), 2.7 * (rec_q50_uv / quiet_floor))
                if cand["pk_ratio_q25"] < min_giant_ratio:
                    scale_gate = float(np.clip(0.62 * (cand["pk_ratio_q25"] / max(min_giant_ratio, 1e-6)), 0.35, 0.68))
            elif giant_to_q50 >= 5.0 and stereotypy_r >= 0.45:
                min_giant_ratio = max(0.45 * min(rec_q99_ratio, 18.0), 2.75)
                if cand["pk_ratio_q25"] < min_giant_ratio:
                    scale_gate = float(np.clip(0.70 * (cand["pk_ratio_q25"] / max(min_giant_ratio, 1e-6)), 0.42, 0.74))
            elif rec_q97_ratio >= 5.0 and stereotypy_r >= 0.45:
                min_amp_ratio = max(2.75, 0.52 * min(rec_q97_ratio, 11.0))
                if cand["pk_ratio_q25"] < min_amp_ratio:
                    scale_gate = float(np.clip(0.72 * (cand["pk_ratio_q25"] / max(min_amp_ratio, 1e-6)), 0.50, 0.75))

        s_flank = float(np.clip((cand["flank_contrast"] - 1.25) / 2.75, 0.0, 1.0))
        s_delta = float(np.clip((cand["delta_ratio"] - 0.45) / 0.45, 0.0, 1.0))
        s_gen = float(np.clip((cand["spatial_generality"] - 0.40) / 0.50, 0.0, 1.0))
        s_bsi = float(np.clip((cand["bsi"] - 0.10) / 0.70, 0.0, 1.0))
        s_tmpl = float(np.clip((r_tmpl - 0.25) / 0.55, 0.0, 1.0))
        s_clean = float(
            np.clip(
                1.0
                - 0.35 * (cand["emg_hf_ratio"] / 0.28)
                - 0.35 * (cand["electrode_pop_ratio"] / float(np.log1p(4.0)))
                - 0.30 * (cand["frontal_eog_ratio"] / float(np.log1p(3.0))),
                0.0,
                1.0,
            )
        )
        s_macro = float(np.clip(0.50 + 0.50 * (cand["macro_periodicity"] / 0.30), 0.50, 1.0))

        stereo_factor = 1.0
        if n_cand >= 5 and stereotypy_r < 0.25:
            stereo_factor = 0.78
        if r_tmpl < cfg.sspe_min_template_r and n_cand >= 3:
            s_tmpl *= 0.65
        tmpl_fidelity = 1.0
        if not cand["is_jerk_anchor"] and n_cand >= 5 and stereotypy_r >= 0.55 and r_tmpl < 0.42:
            tmpl_fidelity = float(np.clip(0.65 + 0.25 * (r_tmpl / 0.42), 0.65, 0.88))

        raw_conf = (
            0.25 * s_amp
            + 0.14 * s_flank
            + 0.15 * s_delta
            + 0.12 * s_gen
            + 0.08 * s_bsi
            + 0.14 * s_tmpl
            + 0.06 * s_clean
            + 0.06 * s_macro
        ) * stereo_factor * scale_gate * tmpl_fidelity

        if cand["is_jerk_anchor"]:
            auto_conf = float(np.clip(max(raw_conf + 0.22, 0.80), 0.0, 0.99))
        else:
            auto_conf = float(np.clip(raw_conf, 0.0, 0.99))

        ai_src_tag = ""
        if ai_probs_cand is not None and not cand["is_jerk_anchor"]:
            p_sspe_ai = float(ai_probs_cand[idx, 0])
            p_non_sspe_ai = float(ai_probs_cand[idx, 3]) if ai_probs_cand.shape[1] >= 4 else 0.0
            if p_non_sspe_ai >= 0.70 and auto_conf < 0.85:
                veto_out.append(
                    {
                        "onset": round(cand["onset"], 4),
                        "duration": round(cand["duration"], 4),
                        "trial_type": "NON_SSPE_NEURO",
                        "auto_conf": round(p_non_sspe_ai, 4),
                        "source": "stage3_ai_veto",
                    }
                )
                continue
            auto_conf = float(np.clip(0.65 * auto_conf + 0.35 * p_sspe_ai, 0.0, 0.99))
            if cfg.sspe_conf_ambiguous <= auto_conf < cfg.sspe_conf_accept and p_sspe_ai >= 0.82 and r_tmpl >= 0.35:
                auto_conf = max(auto_conf, cfg.sspe_conf_accept + 0.02)
                ai_src_tag = "+ai_gpu"

        row = {
            "onset": round(cand["onset"], 4),
            "duration": round(cand["duration"], 4),
            "t_peak": round(cand["t_peak"], 4),
            "auto_conf": round(auto_conf, 4),
            "template_r": round(r_tmpl, 4),
            "macro_periodicity": round(cand["macro_periodicity"], 4),
            "fast_rhythmicity": round(cand["fast_rhythmicity"], 4),
            "delta_ratio": round(cand["delta_ratio"], 4),
            "spatial_generality": round(cand["spatial_generality"], 4),
            "source": ("stage1_jerk_anchor" if cand["is_jerk_anchor"] else "stage3_radermecker") + ai_src_tag,
        }

        if auto_conf >= cfg.sspe_conf_accept:
            row["trial_type"] = "SSPE"
            row["_pk16"] = int(cand["pk16"])
            row["_hilbw"] = float(cand["hilb_w_sec"])
            sspe_out.append(row)
        elif auto_conf >= cfg.sspe_conf_ambiguous:
            row["trial_type"] = "AMBIGUOUS_SKIP"
            ambig_out.append(row)

    # Pass 2 Complex-Island NMS:
    # 1) Direct interval overlap (>= 0.15s): any overlapping detections belong to the same event.
    # 2) Biphasic complex merge: N-P complex halves (<= 0.80s in moderate-contrast doublets,
    #    <= 0.98s in high-contrast >= 4.85x recordings) where hilb_16hz/env_1s stay elevated.
    # 3) Shoulder-tail collapse (when rec_q97_ratio >= 4.85): collapse weaker sub-peaks
    #    (dur <= 0.55s and auto_conf <= primary - 0.07) within 2.70s riding on a >= 0.86 primary tail.
    # 4) Wide polyphasic-complex merge (dt_pk <= 3.30s when p75_2s_island >= 3.15s).
    if len(sspe_out) >= 2:
        sspe_sorted = sorted(sspe_out, key=lambda r: float(r["auto_conf"]), reverse=True)
        kept: list[dict[str, Any]] = []
        biph_max_dt = 0.98 if rec_q97_ratio >= 4.75 else 0.75
        biph_min_gap = -0.60 if rec_q97_ratio >= 4.75 else -0.22
        for cand_r in sspe_sorted:
            pk_c = int(cand_r["_pk16"])
            t_c = float(cand_r["t_peak"])
            on_c = float(cand_r["onset"])
            end_c = on_c + float(cand_r["duration"])
            merged_into_existing = False
            for k_r in kept:
                t_k = float(k_r["t_peak"])
                dt_pk = abs(t_c - t_k)
                on_k = float(k_r["onset"])
                end_k = on_k + float(k_r["duration"])
                gap_overlap = min(end_c, end_k) - max(on_c, on_k)
                spans_overlap = gap_overlap >= 0.10
                max_dt = 3.25 if is_wide_complex_rec else (2.65 if rec_q97_ratio >= 4.75 else 2.15)
                if not spans_overlap and dt_pk > max_dt:
                    continue
                pk_k = int(k_r["_pk16"])
                lo_i, hi_i = min(pk_c, pk_k), max(pk_c, pk_k)
                sm_val = float(np.min(env_smooth[lo_i : hi_i + 1]))
                v_1s = float(np.min(env_1s[lo_i : hi_i + 1]))
                min_1s_pk = float(min(env_1s[pk_c], env_1s[pk_k]))
                h_val = float(np.min(hilb_16hz[lo_i : hi_i + 1])) if hilb_16hz.size > hi_i else 0.0
                biphasic_same = (
                    dt_pk <= biph_max_dt
                    and gap_overlap >= biph_min_gap
                    and (
                        sm_val >= 1.75 * quiet_floor
                        or v_1s >= 1.60 * quiet_floor
                        or h_val >= 1.30 * hilb_q25
                    )
                )
                shoulder_tail = (
                    rec_q97_ratio >= 4.75
                    and dt_pk <= 2.65
                    and float(k_r["auto_conf"]) >= 0.85
                    and float(cand_r["auto_conf"]) <= float(k_r["auto_conf"]) - 0.07
                    and float(cand_r["duration"]) <= 0.55
                    and v_1s >= 1.24 * quiet_floor
                ) or (
                    dt_pk <= 2.15
                    and float(k_r["auto_conf"]) >= 0.90
                    and float(cand_r["auto_conf"]) <= float(k_r["auto_conf"]) - 0.12
                    and float(cand_r["duration"]) <= 0.40
                    and v_1s >= 1.40 * quiet_floor
                )
                plateau_1s = False
                if is_wide_complex_rec and dt_pk <= 3.25:
                    plateau_1s = v_1s >= max(1.52 * quiet_floor, 0.47 * min_1s_pk)
                if spans_overlap or biphasic_same or shoulder_tail or plateau_1s:
                    new_on = min(on_k, on_c)
                    new_end = max(end_k, end_c)
                    k_r["onset"] = round(new_on, 4)
                    k_r["duration"] = round(min(cfg.sspe_max_dur_sec, new_end - new_on), 4)
                    merged_into_existing = True
                    break
            if not merged_into_existing:
                kept.append(cand_r)
        kept.sort(key=lambda r: float(r["onset"]))
        # Overlap closure: if span expansion created touching/overlapping intervals, merge them cleanly
        closed: list[dict[str, Any]] = []
        for r in kept:
            if not closed:
                closed.append(r)
                continue
            prev = closed[-1]
            p_end = float(prev["onset"]) + float(prev["duration"])
            r_on = float(r["onset"])
            r_end = r_on + float(r["duration"])
            if r_on <= p_end + 0.05:
                new_end = max(p_end, r_end)
                if float(r["auto_conf"]) > float(prev["auto_conf"]):
                    prev["t_peak"] = r["t_peak"]
                    prev["auto_conf"] = r["auto_conf"]
                    prev["template_r"] = r["template_r"]
                prev["duration"] = round(min(cfg.sspe_max_dur_sec, new_end - float(prev["onset"])), 4)
            else:
                closed.append(r)
        sspe_out = closed

    for r in sspe_out:
        r.pop("_pk16", None)
        r.pop("_hilbw", None)

    # Clinical periodicity guard: Radermecker complexes are periodic; a lone isolated
    # non-JERK event with zero recurrence across the recording is demoted to AMBIGUOUS_SKIP.
    if len(sspe_out) == 1 and not str(sspe_out[0].get("source", "")).startswith("stage1_jerk_anchor"):
        lone = sspe_out.pop(0)
        lone["trial_type"] = "AMBIGUOUS_SKIP"
        ambig_out.append(lone)

    return {
        "sspe": sspe_out,
        "ambiguous": ambig_out,
        "vetoed_non_sspe": veto_out,
        "diagnostics": {
            "quiet_floor_uv": round(quiet_floor, 3),
            "raw_q25_uv": round(raw_q25, 3),
            "n_pass1_candidates": int(n_cand),
            "recording_stereotypy_r": round(stereotypy_r, 4),
            "macro_med": round(rec_macro_med, 4),
            "fast_med": round(rec_fast_med, 4),
        },
    }


def generate_background_intervals(
    duration_sec: float,
    context_summaries: Mapping[str, Any],
    forbidden_events: Sequence[Mapping[str, Any]],
    stage1_bg_candidates: Sequence[Mapping[str, Any]],
    extra_forbidden_intervals: Sequence[tuple[float, float]] = (),
    cfg: AutoLabelConfig | None = None,
) -> list[dict[str, Any]]:
    """
    Stage 4: Emit verified quiet BACKGROUND intervals >= 3.0s clear of ALL SSPE,
    AMBIGUOUS_SKIP, JERK, NON_SSPE_NEURO, and ARTIFACT events.
    """
    cfg = cfg or AutoLabelConfig()
    margin = float(cfg.bg_clear_margin_sec)
    env_16hz = np.asarray(context_summaries.get("env_16hz", []), dtype=np.float64)
    quiet_floor = max(float(np.percentile(env_16hz, 25)) if env_16hz.size > 0 else 10.0, 5.0)

    forbidden: list[tuple[float, float]] = []
    for ev in forbidden_events:
        a0 = float(ev["onset"]) - margin
        a1 = float(ev["onset"]) + max(float(ev.get("duration", 0.0)), 0.1) + margin
        forbidden.append((max(0.0, a0), min(duration_sec, a1)))
    for fa, fb in extra_forbidden_intervals:
        forbidden.append((max(0.0, float(fa) - margin), min(duration_sec, float(fb) + margin)))

    # Also mark high-envelope bursts (> 2.4x quiet_floor) so unannotated bursts never enter BG
    if env_16hz.size > 0:
        loud = env_16hz > (quiet_floor * cfg.bg_max_quiet_mult)
        # Convert contiguous loud frames into forbidden intervals
        idx = 0
        n16 = env_16hz.size
        while idx < n16:
            if loud[idx]:
                j = idx + 1
                while j < n16 and loud[j]:
                    j += 1
                forbidden.append((max(0.0, idx / 16.0 - 1.5), min(duration_sec, j / 16.0 + 1.5)))
                idx = j
            else:
                idx += 1

    clean_spans = _subtract_intervals(0.0, duration_sec, forbidden)
    bg_events: list[dict[str, Any]] = []
    emitted_spans: list[tuple[float, float]] = []

    # First honor Stage 1 clinical state anchors (HV / SLEEPING / AWAKE) trimmed to clean spans
    for cand in stage1_bg_candidates:
        c0 = float(cand["onset"])
        c1 = c0 + float(cand["duration"])
        for sa, sb in clean_spans:
            oa = max(c0, sa)
            ob = min(c1, sb)
            if ob - oa >= cfg.bg_min_dur_sec:
                bg_events.append(
                    {
                        "onset": round(oa, 4),
                        "duration": round(ob - oa, 4),
                        "trial_type": "BACKGROUND",
                        "auto_conf": 0.92,
                        "source": "stage1_edf_bg_verified",
                    }
                )
                emitted_spans.append((oa, ob))

    # Fill remaining clean spans into bounded chunks (3s..12s)
    for sa, sb in clean_spans:
        sub_spans = _subtract_intervals(sa, sb, emitted_spans)
        for ua, ub in sub_spans:
            if ub - ua < cfg.bg_min_dur_sec:
                continue
            cur = ua
            while cur + cfg.bg_min_dur_sec <= ub:
                chunk_end = min(ub, cur + cfg.bg_max_chunk_sec)
                if ub - chunk_end < cfg.bg_min_dur_sec:
                    chunk_end = ub
                bg_events.append(
                    {
                        "onset": round(cur, 4),
                        "duration": round(chunk_end - cur, 4),
                        "trial_type": "BACKGROUND",
                        "auto_conf": 0.90,
                        "source": "stage4_clean_bg",
                    }
                )
                cur = chunk_end

    bg_events.sort(key=lambda e: float(e["onset"]))
    return bg_events


def _merge_with_human_tsv(
    auto_events: Sequence[Mapping[str, Any]],
    human_tsv_path: str,
    duration_sec: float,
    merge_tol_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """
    Merge auto-detected events with human gold-standard `*_events.tsv` labels.
    Human labels ALWAYS take precedence within +-`merge_tol_sec` (never edits source TSV).
    """
    parsed = parse_bids_events(human_tsv_path)

    human_rows: list[dict[str, Any]] = []
    human_excl_by_type: list[tuple[float, float]] = []
    for idx in range(len(parsed)):
        lbl = int(parsed.iloc[idx]["label"])
        on_s = float(parsed.iloc[idx]["onset"])
        dur_s = max(float(parsed.iloc[idx]["duration"]), 0.0)
        tt = str(parsed.iloc[idx]["raw_trial_type"])
        if lbl in (0, 1, 2, 3):
            human_rows.append(
                {
                    "onset": round(on_s, 4),
                    "duration": round(dur_s, 4),
                    "trial_type": tt,
                    "auto_conf": 1.0,
                    "source": "human_gold",
                }
            )
            human_excl_by_type.append((on_s - merge_tol_sec, on_s + max(dur_s, 0.1) + merge_tol_sec))

    merged: list[dict[str, Any]] = list(human_rows)
    for ev in auto_events:
        a0 = float(ev["onset"])
        a1 = a0 + max(float(ev.get("duration", 0.0)), 0.1)
        if not _intervals_overlap(a0, a1, human_excl_by_type):
            merged.append(dict(ev))

    merged.sort(key=lambda e: float(e["onset"]))
    return merged


def autolabel_recording(
    edf_path: str,
    sig_cfg: SignalConfig | None = None,
    cfg: AutoLabelConfig | None = None,
    prefer_human: bool = False,
    human_tsv_path: str | None = None,
    device: str | torch.device = "auto",
    inference_engine: Any = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Run the complete 4-stage neurophysiology auto-labeller on an EDF file.

    Returns `(events_df, summary)` where `events_df` is BIDS-compliant with columns
    `['onset', 'duration', 'trial_type', 'auto_conf', 'source', ...]`.
    """
    sig_cfg = sig_cfg or SignalConfig()
    cfg = cfg or AutoLabelConfig()

    data_uv, meta = load_and_preprocess_edf(edf_path, cfg=sig_cfg)
    ctx = precompute_recording_context_features(
        data_uv, cfg=sig_cfg, emg_hf_rms_uv=meta.get("emg_hf_rms_uv")
    )

    result = autolabel_array(
        data_uv=data_uv,
        meta=meta,
        context_summaries=ctx,
        edf_path=edf_path,
        sig_cfg=sig_cfg,
        cfg=cfg,
        prefer_human=prefer_human,
        human_tsv_path=human_tsv_path,
        device=device,
        inference_engine=inference_engine,
    )
    return result


def autolabel_array(
    data_uv: np.ndarray,
    meta: Mapping[str, Any] | None = None,
    context_summaries: Mapping[str, Any] | None = None,
    edf_path: str | None = None,
    sig_cfg: SignalConfig | None = None,
    cfg: AutoLabelConfig | None = None,
    prefer_human: bool = False,
    human_tsv_path: str | None = None,
    device: str | torch.device = "auto",
    inference_engine: Any = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Run the 4-stage neurophysiology auto-labeller on an already-preprocessed `(19, N)` array.
    """
    sig_cfg = sig_cfg or SignalConfig()
    cfg = cfg or AutoLabelConfig()
    fs = int(sig_cfg.fs)
    n_samples = int(data_uv.shape[1])
    duration_sec = float(n_samples) / float(fs)

    if meta is None:
        meta = {
            "edf_path": edf_path or "",
            "patient_id": extract_visit_metadata(edf_path)["patient_id"] if edf_path else "UNKNOWN",
            "duration_sec": duration_sec,
            "emg_hf_rms_uv": None,
        }
    if context_summaries is None:
        context_summaries = precompute_recording_context_features(
            data_uv, cfg=sig_cfg, emg_hf_rms_uv=meta.get("emg_hf_rms_uv")
        )

    # Stage 1: EDF+ Annotation Harvester
    if edf_path and os.path.exists(edf_path):
        stage1 = harvest_edf_annotations(edf_path, duration_sec=duration_sec, cfg=cfg)
    else:
        stage1 = {"artifacts": [], "non_sspe": [], "jerks": [], "background_candidates": []}

    # Stage 2: Pre-LPF Multi-Domain Artifact Detector
    stage2_art = detect_stage2_artifacts(
        data_uv=data_uv,
        meta=meta,
        context_summaries=context_summaries,
        sig_cfg=sig_cfg,
        cfg=cfg,
        device=device,
    )

    # Stage 3: Patient-Adaptive 2-Pass Radermecker Complex Detector
    stage3 = detect_stage3_sspe(
        data_uv=data_uv,
        meta=meta,
        context_summaries=context_summaries,
        stage1=stage1,
        stage2_artifacts=stage2_art,
        sig_cfg=sig_cfg,
        cfg=cfg,
        device=device,
        inference_engine=inference_engine,
    )

    # Combine non-background events
    non_bg_events: list[dict[str, Any]] = []
    non_bg_events.extend(stage1["artifacts"])
    non_bg_events.extend(stage1["non_sspe"])
    non_bg_events.extend(stage2_art)
    non_bg_events.extend(stage3["sspe"])
    non_bg_events.extend(stage3["ambiguous"])
    non_bg_events.extend(stage3["vetoed_non_sspe"])

    # If prefer_human, merge human non-BG events BEFORE Stage 4 so Stage 4 respects them too
    extra_jerk_forb = [
        (float(j["onset"]), float(j["onset"]) + max(float(j.get("duration", 0.0)), 1.0))
        for j in stage1["jerks"]
    ]
    if prefer_human and human_tsv_path and os.path.exists(human_tsv_path):
        merged_non_bg = _merge_with_human_tsv(
            non_bg_events,
            human_tsv_path=human_tsv_path,
            duration_sec=duration_sec,
            merge_tol_sec=cfg.human_merge_tol_sec,
        )
        # Separate human BACKGROUND from forbidden non-BG events
        human_bg = [e for e in merged_non_bg if _classify_trial_type(str(e["trial_type"]).upper()) == 2]
        forbidden_for_bg = [e for e in merged_non_bg if _classify_trial_type(str(e["trial_type"]).upper()) != 2]
        auto_bg = generate_background_intervals(
            duration_sec=duration_sec,
            context_summaries=context_summaries,
            forbidden_events=forbidden_for_bg,
            stage1_bg_candidates=stage1["background_candidates"],
            extra_forbidden_intervals=extra_jerk_forb,
            cfg=cfg,
        )
        # Keep auto_bg that doesn't overlap human_bg +-2s
        human_bg_spans = [
            (float(e["onset"]) - cfg.human_merge_tol_sec, float(e["onset"]) + float(e["duration"]) + cfg.human_merge_tol_sec)
            for e in human_bg
        ]
        all_events = list(forbidden_for_bg) + list(human_bg) + [
            e for e in auto_bg if not _intervals_overlap(float(e["onset"]), float(e["onset"]) + float(e["duration"]), human_bg_spans)
        ]
    else:
        bg_events = generate_background_intervals(
            duration_sec=duration_sec,
            context_summaries=context_summaries,
            forbidden_events=non_bg_events,
            stage1_bg_candidates=stage1["background_candidates"],
            extra_forbidden_intervals=extra_jerk_forb,
            cfg=cfg,
        )
        all_events = non_bg_events + bg_events

    all_events.sort(key=lambda e: (float(e["onset"]), str(e["trial_type"])))

    cols = [
        "onset",
        "duration",
        "trial_type",
        "auto_conf",
        "source",
        "t_peak",
        "template_r",
        "macro_periodicity",
        "fast_rhythmicity",
        "delta_ratio",
        "spatial_generality",
    ]
    if all_events:
        df = pd.DataFrame(all_events)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        df = df[cols]
    else:
        df = pd.DataFrame(columns=cols)

    summary = {
        "patient_id": meta.get("patient_id", "UNKNOWN"),
        "duration_sec": round(duration_sec, 3),
        "n_sspe": int(len(stage3["sspe"])),
        "n_ambiguous": int(len(stage3["ambiguous"])),
        "n_vetoed_non_sspe": int(len(stage3["vetoed_non_sspe"])),
        "n_stage1_art": int(len(stage1["artifacts"])),
        "n_stage1_jerks": int(len(stage1["jerks"])),
        "n_stage2_art": int(len(stage2_art)),
        "n_total_rows": int(len(df)),
        **stage3.get("diagnostics", {}),
    }
    return df, summary


def evaluate_detection_against_human(
    pred_df: pd.DataFrame,
    human_tsv_path: str,
    tol_sec: float = 2.0,
    span_mode: str = "active",
) -> dict[str, Any]:
    """
    Evaluate auto-detected `SSPE` events (without human TSV hints) against human gold labels
    using strict 1-to-1 matching within the human-labeled span.

    `span_mode`:
    - `'active'`: human-reviewed active spans `[first_event - 2s, last_event + 2s]` excluding
      unannotated `>35s` blank gaps with zero human SSPE/Background annotations (e.g. `SUB_1`
      707s unannotated middle gap).
    - `'reviewed'`: `[0, max(SSPE_tmax, local_BG_tmax) + 5.0]` without gap exclusion.
    - `'full_tsv'`: `[0, all_tsv_tmax + 5.0]`.
    """
    human_ev = parse_bids_events(human_tsv_path)
    sspe_gt = human_ev[human_ev["label"] == 0].sort_values("onset").reset_index(drop=True)
    bg_gt = human_ev[human_ev["label"] == 2]

    active_spans: list[tuple[float, float]] = []
    if span_mode == "active":
        # Build active reviewed intervals from human SSPE and interval BG annotations
        if len(sspe_gt) > 0:
            sspe_tmax = float(sspe_gt["end"].max())
            bg_int = bg_gt[(bg_gt["duration"] > 0.0) & (bg_gt["end"] <= sspe_tmax + 60.0)]
            ann_df = pd.concat([sspe_gt, bg_int], ignore_index=True).sort_values("onset")
            ev_spans = [
                (max(0.0, float(r["onset"]) - 2.0), float(r["end"]) + 2.0)
                for _, r in ann_df.iterrows()
            ]
            # Merge adjacent annotations separated by <= 35s (exclude >35s unannotated gaps)
            active_spans = _merge_intervals(ev_spans, max_gap_sec=35.0)
            t_max = max(b for _, b in active_spans) if active_spans else sspe_tmax + 5.0
        else:
            t_max = float(human_ev["end"].max()) + 5.0 if len(human_ev) > 0 else 0.0
            active_spans = [(0.0, t_max)]
    elif span_mode == "reviewed":
        if len(sspe_gt) > 0:
            sspe_tmax = float(sspe_gt["end"].max())
            bg_int = bg_gt[(bg_gt["duration"] > 0.0) & (bg_gt["end"] <= sspe_tmax + 60.0)]
            t_max = max([sspe_tmax] + ([float(bg_int["end"].max())] if len(bg_int) > 0 else [])) + 5.0
        else:
            t_max = float(human_ev["end"].max()) + 5.0 if len(human_ev) > 0 else 0.0
        active_spans = [(0.0, t_max)]
    else:
        t_max = (float(human_ev["end"].max()) + 5.0) if len(human_ev) > 0 else 0.0
        active_spans = [(0.0, t_max)]

    # Filter predicted SSPE events inside active_spans
    pred_sspe = pred_df[pred_df["trial_type"].astype(str).str.upper() == "SSPE"].copy()
    if len(pred_sspe) > 0:
        t_peak_s = (
            pd.to_numeric(pred_sspe["t_peak"], errors="coerce")
            if "t_peak" in pred_sspe.columns
            else pd.Series(np.nan, index=pred_sspe.index, dtype=float)
        )
        fallback_ctr = pd.to_numeric(pred_sspe["onset"], errors="coerce") + 0.5 * pd.to_numeric(
            pred_sspe["duration"], errors="coerce"
        ).fillna(0.0)
        pred_center = np.where(np.isfinite(t_peak_s.to_numpy(dtype=np.float64)), t_peak_s.to_numpy(dtype=np.float64), fallback_ctr.to_numpy(dtype=np.float64))
        pred_sspe = pred_sspe.assign(_center=pred_center)
        in_span = pred_sspe["_center"].apply(
            lambda tc: np.isfinite(tc) and any(a <= float(tc) <= b for a, b in active_spans)
        )
        pred_sspe = pred_sspe[in_span]
        if "auto_conf" in pred_sspe.columns:
            pred_sspe = pred_sspe.sort_values("auto_conf", ascending=False).reset_index(drop=True)
        else:
            pred_sspe = pred_sspe.sort_values("_center", ascending=True).reset_index(drop=True)

    n_gt = len(sspe_gt)
    gt_on = sspe_gt["onset"].to_numpy(dtype=np.float64) if n_gt else np.empty(0)
    gt_end = sspe_gt["end"].to_numpy(dtype=np.float64) if n_gt else np.empty(0)
    gt_ctr = sspe_gt["center"].to_numpy(dtype=np.float64) if n_gt else np.empty(0)

    matched_gt: set[int] = set()
    tp = 0
    fp = 0
    for _, row in pred_sspe.iterrows():
        tc = float(row["_center"])
        if n_gt > 0:
            in_win = (tc >= (gt_on - tol_sec)) & (tc <= (gt_end + tol_sec))
            cands = [int(i) for i in np.where(in_win)[0] if int(i) not in matched_gt]
        else:
            cands = []
        if cands:
            best_i = min(cands, key=lambda idx: abs(float(gt_ctr[idx]) - tc))
            matched_gt.add(best_i)
            tp += 1
        else:
            fp += 1

    fn = n_gt - len(matched_gt)
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if n_gt == 0 else 0.0)
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    return {
        "n_gt_sspe": int(n_gt),
        "n_pred_sspe": int(len(pred_sspe)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "sensitivity": sens,
        "precision": prec,
        "f1": f1,
        "t_max_eval_sec": round(t_max, 2),
    }
