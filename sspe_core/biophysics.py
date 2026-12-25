"""Biophysical feature extraction (14D FiLM + clinical metrics) and cross-patient commonality engine."""

from __future__ import annotations

import logging
import warnings
from typing import Any, Mapping, Sequence

import numba
import numpy as np
import pandas as pd
from mne.time_frequency import tfr_array_morlet
from scipy.signal import butter, decimate, hilbert, sosfilt, sosfiltfilt, welch
from sklearn.decomposition import NMF, PCA
from sklearn.exceptions import ConvergenceWarning

from sspe_core.config import STANDARD_10_20, SignalConfig


logger = logging.getLogger("sspe_core.biophysics")


# ==============================================================================
# 1. Recording-Level Morlet CWT Precomputation & Batched Window Extraction
# ==============================================================================
def precompute_recording_cwt_summaries(
    data_uv: np.ndarray,
    cfg: SignalConfig | None = None,
) -> dict[str, Any]:
    """
    Compute full-recording Morlet CWT once on [C3, C4, Cz] and immediately reduce to
    lightweight prefix-sum / power summaries so `full_tfr_complex` can be freed.
    """
    cfg = cfg or SignalConfig()
    clean_uv = np.nan_to_num(data_uv, nan=0.0, posinf=0.0, neginf=0.0)

    c3_idx = cfg.standard_10_20.index("C3")
    c4_idx = cfg.standard_10_20.index("C4")
    cz_idx = cfg.standard_10_20.index("Cz")

    freqs = np.asarray(cfg.cwt_freqs, dtype=np.float64)
    n_cycles = np.clip(freqs / 2.0, 3.0, None)

    n_samples = int(clean_uv.shape[1])
    c3_c4_cz_uv = clean_uv[[c3_idx, c4_idx, cz_idx]]
    c3_dead = bool(n_samples == 0 or float(np.std(c3_c4_cz_uv[0])) < cfg.flat_channel_std_uv)
    c4_dead = bool(n_samples == 0 or float(np.std(c3_c4_cz_uv[1])) < cfg.flat_channel_std_uv)

    # Guard recordings shorter than the longest Morlet wavelet (~5 s at 1 Hz, 3 cycles) via symmetric reflect padding
    min_cwt_samples = max(64, int(np.ceil(float(np.max(n_cycles / np.maximum(freqs, 0.25))) * float(cfg.fs) * 2.1)))
    pad_each = 0
    if n_samples < min_cwt_samples:
        pad_each = max(1, (min_cwt_samples - n_samples + 1) // 2)
        pad_mode = "reflect" if n_samples > 1 else "constant"
        c3_c4_cz_padded = np.pad(c3_c4_cz_uv, ((0, 0), (pad_each, pad_each)), mode=pad_mode)
    else:
        c3_c4_cz_padded = c3_c4_cz_uv

    c3_c4_cz_volts = (c3_c4_cz_padded / 1e6).reshape(1, 3, -1)
    # Windows-safe: n_jobs=1 avoids spawning 22 joblib subprocesses for 3 channels
    full_tfr_complex = tfr_array_morlet(
        c3_c4_cz_volts,
        sfreq=float(cfg.fs),
        freqs=freqs,
        n_cycles=n_cycles,
        output="complex",
        n_jobs=1,
        verbose="ERROR",
    )[0]  # (3, F, N_pad)
    if pad_each > 0:
        full_tfr_complex = full_tfr_complex[:, :, pad_each : pad_each + n_samples]

    delta_mask = (freqs >= 1.0) & (freqs <= 4.0)
    fast_mask = (freqs >= 8.0) & (freqs <= 30.0)

    power_cz_full = (np.abs(full_tfr_complex[2]) ** 2).astype(np.float32, copy=False)

    # Unit-amplitude cross-phase in delta band for O(1) prefix-sum PLV (zeroed if C3 or C4 is flatlined)
    c3_delta = full_tfr_complex[0, delta_mask, :]
    c4_delta = full_tfr_complex[1, delta_mask, :]
    if c3_dead or c4_dead:
        unit_phase_diff = np.zeros_like(c3_delta, dtype=np.complex128)
    else:
        phase_diff = np.angle(c3_delta) - np.angle(c4_delta)
        unit_phase_diff = np.exp(1j * phase_diff).astype(np.complex128, copy=False)

    n_delta = unit_phase_diff.shape[0]
    csum_plv = np.zeros((n_delta, n_samples + 1), dtype=np.complex128)
    if n_samples > 0:
        np.cumsum(unit_phase_diff, axis=1, out=csum_plv[:, 1:])

    fast_power_1d = np.mean(power_cz_full[fast_mask, :], axis=0, dtype=np.float64) if n_samples > 0 else np.zeros(1, dtype=np.float64)
    csum_fast = np.zeros(n_samples + 1, dtype=np.float64)
    if n_samples > 0:
        np.cumsum(fast_power_1d, out=csum_fast[1:])

    global_quiet_fast_power = float(max(np.percentile(fast_power_1d, 25), 1e-24))
    global_background_baseline = float(max(np.percentile(np.abs(clean_uv), 25), 1.0)) if n_samples > 0 else 1.0

    del full_tfr_complex, unit_phase_diff, c3_delta, c4_delta

    return {
        "power_cz_full": power_cz_full,
        "csum_plv": csum_plv,
        "csum_fast": csum_fast,
        "global_quiet_fast_power": global_quiet_fast_power,
        "global_background_baseline": global_background_baseline,
        "freqs": freqs,
        "delta_mask": delta_mask,
        "fast_mask": fast_mask,
        "fs": int(cfg.fs),
        "n_samples": int(n_samples),
    }


@numba.njit(cache=True)
def _sliding_acf_peak_numba(
    sig: np.ndarray,
    c_idx: np.ndarray,
    min_trough_lag: int,
    min_lag: int,
    max_lag: int,
    half_win: int,
    trough_ceil: float,
    prom_scale: float,
) -> np.ndarray:
    """
    O(1)-per-window prefix-sum sliding normalized autocorrelation peak with trough + prominence
    gating to separate genuine periodic trains from single-burst self-overlap.
    """
    m = sig.shape[0]
    n_eval = c_idx.shape[0]
    out = np.zeros(n_eval, dtype=np.float32)
    if m < 8 or n_eval == 0:
        return out

    cs_s = np.empty(m + 1, dtype=np.float64)
    cs_s2 = np.empty(m + 1, dtype=np.float64)
    cs_s[0] = 0.0
    cs_s2[0] = 0.0
    for i in range(m):
        v = sig[i]
        cs_s[i + 1] = cs_s[i] + v
        cs_s2[i + 1] = cs_s2[i] + v * v

    run_min = np.ones(n_eval, dtype=np.float64)
    cs_uv = np.empty(m + 1, dtype=np.float64)
    cs_uv[0] = 0.0

    for k in range(min_trough_lag, max_lag + 1):
        lim = m - k
        if lim < 8:
            break
        acc = 0.0
        for i in range(lim):
            acc += sig[i] * sig[i + k]
            cs_uv[i + 1] = acc

        for idx in range(n_eval):
            c = c_idx[idx]
            a = c - half_win
            if a < 0:
                a = 0
            b = c + half_win
            if b > lim:
                b = lim
            n = b - a
            if n < 8:
                continue

            su = cs_s[b] - cs_s[a]
            sv = cs_s[b + k] - cs_s[a + k]
            su2 = cs_s2[b] - cs_s2[a]
            sv2 = cs_s2[b + k] - cs_s2[a + k]
            suv = cs_uv[b] - cs_uv[a]

            nf = float(n)
            cov = suv - (su * sv) / nf
            vu = su2 - (su * su) / nf
            vv = sv2 - (sv * sv) / nf
            if vu <= 1e-12 or vv <= 1e-12:
                r = 0.0
            else:
                r = cov / np.sqrt(vu * vv)

            if k >= min_lag and r > 0.0:
                prom = r - run_min[idx]
                if prom > 0.0:
                    trough_gate = (trough_ceil - run_min[idx]) / 0.20
                    if trough_gate < 0.0:
                        trough_gate = 0.0
                    elif trough_gate > 1.0:
                        trough_gate = 1.0
                    prom_gate = prom / prom_scale
                    if prom_gate > 1.0:
                        prom_gate = 1.0
                    sc = r * trough_gate * prom_gate
                    if sc > out[idx]:
                        out[idx] = np.float32(sc)

            if r < run_min[idx]:
                run_min[idx] = r

    return out


def _compute_16hz_q75_envelope(
    data_uv: np.ndarray,
    good_ch_mask: np.ndarray,
    fs: int,
) -> np.ndarray:
    """Compute a 16 Hz robust spatial RMS envelope (q75 across good channels)."""
    step16 = max(1, int(fs) // 16)
    n_samples = int(data_uv.shape[1])
    n16 = n_samples // step16
    if n16 < 1:
        return np.empty(0, dtype=np.float64)

    ch_idx = np.where(good_ch_mask)[0]
    if ch_idx.size == 0:
        ch_idx = np.arange(data_uv.shape[0])

    trimmed = data_uv[ch_idx, : n16 * step16].astype(np.float32, copy=False)
    blocks = trimmed.reshape(ch_idx.size, n16, step16)
    ch_rms = np.sqrt(np.mean(blocks * blocks, axis=2))
    if ch_rms.shape[0] == 1:
        return ch_rms[0].astype(np.float64)
    k_q = int(0.75 * (ch_rms.shape[0] - 1))
    return np.partition(ch_rms, k_q, axis=0)[k_q].astype(np.float64)


def precompute_recording_context_features(
    data_uv: np.ndarray,
    cfg: SignalConfig | None = None,
    emg_hf_rms_uv: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Precompute fast 16 Hz recording-context trajectories for:
    - `macro_periodicity_4_16s` (±30s window, lag [3.5s, 18.0s])
    - `fast_rhythmicity_05_35hz` (±15s window, lag [0.25s, 2.5s])
    - `emg_hf_ratio` (pre-LPF 30–70 Hz + 20–30 Hz high-beta energy vs 0.5–30 Hz EEG)
    """
    cfg = cfg or SignalConfig()
    fs = int(cfg.fs)
    if np.all(np.isfinite(data_uv)):
        clean_uv = data_uv
    else:
        clean_uv = np.nan_to_num(data_uv, nan=0.0, posinf=0.0, neginf=0.0)
    n_ch, n_samples = clean_uv.shape
    if n_samples == 0:
        empty_16 = np.zeros(1, dtype=np.float32)
        return {
            "env_16hz": empty_16,
            "macro_16hz": empty_16,
            "fast_16hz": empty_16,
            "emg_hf_ratio_16hz": empty_16,
            "hf_emg_ratio_16hz": None,
            "hb_ratio_16hz": empty_16,
            "fs": fs,
            "context_fs": 16,
            "n_samples": 0,
            "has_wideband_emg": bool(emg_hf_rms_uv is not None),
        }

    qc_stride = max(1, fs // 64)  # 4 @ 256 Hz for O(N/4) channel QC
    qc_view = clean_uv[:, ::qc_stride]
    max_abs_ch = np.max(np.abs(qc_view), axis=1)
    std_ch = np.std(qc_view, axis=1)
    good_ch_mask = (
        np.all(np.isfinite(data_uv[:, ::qc_stride]), axis=1)
        & (max_abs_ch <= cfg.broken_channel_uv)
        & (std_ch >= cfg.flat_channel_std_uv)
    )
    if not np.any(good_ch_mask):
        good_ch_mask = std_ch >= cfg.flat_channel_std_uv
    if not np.any(good_ch_mask):
        good_ch_mask = np.ones(n_ch, dtype=bool)

    step16 = max(1, fs // 16)
    n16 = n_samples // step16
    if n16 < 16:
        empty_16 = np.zeros(max(1, n16), dtype=np.float32)
        return {
            "env_16hz": empty_16,
            "macro_16hz": empty_16,
            "fast_16hz": empty_16,
            "emg_hf_ratio_16hz": empty_16,
            "hf_emg_ratio_16hz": None,
            "hb_ratio_16hz": empty_16,
            "fs": fs,
            "context_fs": 16,
            "n_samples": int(n_samples),
            "has_wideband_emg": bool(emg_hf_rms_uv is not None),
        }

    env_16hz = _compute_16hz_q75_envelope(clean_uv, good_ch_mask, fs)

    # Macro periodicity [3.5s, 18.0s] over ±30s evaluated at 8 Hz lag resolution -> interp to 16 Hz
    n8 = n16 // 2
    if n8 >= 16:
        env_8hz = 0.5 * (env_16hz[: n8 * 2 : 2] + env_16hz[1 : n8 * 2 : 2])
        c8 = np.arange(0, n8, 2, dtype=np.int64)
        macro_eval = _sliding_acf_peak_numba(
            env_8hz,
            c8,
            min_trough_lag=12,   # 1.5s
            min_lag=28,          # 3.5s
            max_lag=144,         # 18.0s
            half_win=240,        # ±30s @ 8 Hz
            trough_ceil=0.35,
            prom_scale=0.15,
        )
        macro_8hz = np.interp(
            np.arange(n8, dtype=np.float64),
            c8.astype(np.float64),
            macro_eval.astype(np.float64),
        )
        macro_16hz = np.interp(
            np.linspace(0.0, float(max(n8 - 1, 0)), n16, dtype=np.float64),
            np.arange(n8, dtype=np.float64),
            macro_8hz,
        ).astype(np.float32)
    else:
        macro_16hz = np.zeros(n16, dtype=np.float32)

    # Fast rhythmicity [0.25s, 2.5s] over ±15s at 16 Hz -> interp to 16 Hz
    c16 = np.arange(0, n16, 4, dtype=np.int64)
    fast_eval = _sliding_acf_peak_numba(
        env_16hz,
        c16,
        min_trough_lag=2,    # 0.125s
        min_lag=4,           # 0.25s
        max_lag=40,          # 2.50s
        half_win=240,        # ±15s @ 16 Hz
        trough_ceil=0.30,
        prom_scale=0.15,
    )
    fast_16hz = np.interp(
        np.arange(n16, dtype=np.float64),
        c16.astype(np.float64),
        fast_eval.astype(np.float64),
    ).astype(np.float32)

    # High-beta (20-30 Hz) vs total EEG (0.5-30 Hz) 16 Hz RMS ratio
    good_idx = np.where(good_ch_mask)[0]
    eeg_trimmed = clean_uv[good_idx, : n16 * step16].astype(np.float32, copy=False)
    eeg_blocks = eeg_trimmed.reshape(good_idx.size, n16, step16)
    eeg_med_rms = np.median(np.sqrt(np.mean(eeg_blocks * eeg_blocks, axis=2)), axis=0).astype(np.float64)

    # Decimate by 2 only when step16 is evenly divisible by 2 to preserve exact 16 Hz block alignment
    decim_hb = 2 if (fs >= 200 and step16 % 2 == 0) else 1
    fs_hb = float(fs) / float(decim_hb)
    nyq_hb = fs_hb / 2.0
    if nyq_hb > 31.0 and n_samples > 64:
        hi_hb = min(30.0, nyq_hb - 0.5)
        sos_hb = butter(4, [20.0 / nyq_hb, hi_hb / nyq_hb], btype="band", output="sos")
        hb_in = clean_uv[good_idx, ::decim_hb].astype(np.float32, copy=False)
        hb_sig = sosfilt(sos_hb, hb_in, axis=1).astype(np.float32, copy=False)
        step_hb16 = max(1, step16 // decim_hb)
        n_hb_samp = min(hb_sig.shape[1] // step_hb16, n16)
        hb_blocks = hb_sig[:, : n_hb_samp * step_hb16].reshape(good_idx.size, n_hb_samp, step_hb16)
        hb_med_rms = np.median(np.sqrt(np.mean(hb_blocks * hb_blocks, axis=2)), axis=0).astype(np.float64)
        if n_hb_samp < n16:
            hb_med_rms = np.pad(hb_med_rms, (0, n16 - n_hb_samp), mode="edge")
        hb_ratio_16hz = np.clip(
            (hb_med_rms * hb_med_rms) / ((eeg_med_rms * eeg_med_rms) + 1.0),
            0.0,
            1.0,
        ).astype(np.float32)
    else:
        hb_ratio_16hz = np.zeros(n16, dtype=np.float32)

    hf_ratio_16hz: np.ndarray | None = None
    if emg_hf_rms_uv is not None:
        emg_arr = np.asarray(emg_hf_rms_uv, dtype=np.float32).ravel()
        if emg_arr.shape[0] >= n16 * step16:
            emg_16 = np.mean(emg_arr[: n16 * step16].reshape(n16, step16), axis=1).astype(np.float64)
        elif emg_arr.shape[0] > 0:
            emg_16 = np.interp(
                np.linspace(0.0, float(emg_arr.shape[0] - 1), n16, dtype=np.float64),
                np.arange(emg_arr.shape[0], dtype=np.float64),
                emg_arr.astype(np.float64),
            )
        else:
            emg_16 = np.zeros(n16, dtype=np.float64)
        emg_16 = np.nan_to_num(emg_16, nan=0.0, posinf=0.0, neginf=0.0)
        hf_ratio_16hz = np.clip(
            (emg_16 * emg_16) / ((eeg_med_rms * eeg_med_rms) + (emg_16 * emg_16) + 1.0),
            0.0,
            1.0,
        ).astype(np.float32)
        emg_hf_ratio_16hz = np.clip(0.65 * hf_ratio_16hz + 0.35 * hb_ratio_16hz, 0.0, 1.0).astype(
            np.float32
        )
    else:
        emg_hf_ratio_16hz = hb_ratio_16hz

    return {
        "env_16hz": env_16hz.astype(np.float32),
        "macro_16hz": macro_16hz,
        "fast_16hz": fast_16hz,
        "emg_hf_ratio_16hz": emg_hf_ratio_16hz,
        "hf_emg_ratio_16hz": hf_ratio_16hz,
        "hb_ratio_16hz": hb_ratio_16hz,
        "fs": int(fs),
        "context_fs": 16,
        "n_samples": int(n_samples),
        "has_wideband_emg": bool(emg_hf_rms_uv is not None),
    }


def _contiguous_fwhm_samples(envelope: np.ndarray, peak_idx: int) -> int:
    """Compute contiguous Full-Width at Half-Maximum (samples) around peak_idx."""
    n = envelope.shape[0]
    if n == 0:
        return 0
    half_val = float(envelope[peak_idx]) * 0.5
    if half_val <= 0.0:
        return 0

    left = peak_idx
    while left > 0 and envelope[left - 1] > half_val:
        left -= 1

    right = peak_idx
    while right + 1 < n and envelope[right + 1] > half_val:
        right += 1

    return int(right - left)


def extract_window_features_batch(
    data_uv: np.ndarray,
    start_indices: Sequence[int] | np.ndarray,
    cwt_summaries: Mapping[str, Any],
    cfg: SignalConfig | None = None,
    baseline_p2p_uv: float | None = None,
    context_summaries: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """
    Extract normalized EEG windows, 14D FiLM physics features (plus 8D slice alias `physics_8d`),
    and clinical markers for a batch of window start indices using precomputed CWT & context summaries.
    """
    cfg = cfg or SignalConfig()
    starts = np.asarray(start_indices, dtype=np.int64)
    batch_size = int(starts.shape[0])
    n_channels = int(data_uv.shape[0])
    win_len = int(cfg.window_samples)
    fs = int(cfg.fs)

    if batch_size == 0:
        empty_14 = np.empty((0, 14), dtype=np.float32)
        return {
            "norm_wins": np.empty((0, n_channels, win_len), dtype=np.float32),
            "raw_wins": np.empty((0, n_channels, win_len), dtype=np.float32),
            "good_mask": np.empty((0, n_channels), dtype=bool),
            "physics_14d": empty_14,
            "physics_8d": np.empty((0, 8), dtype=np.float32),
            "physics_features": empty_14,
            "bsi": np.empty(0, dtype=np.float32),
            "suppression_ratio_sr": np.empty(0, dtype=np.float32),
            "background_index": np.empty(0, dtype=np.float32),
            "peak_sample_idx": np.empty(0, dtype=np.int64),
            "true_burst_time_sec": np.empty(0, dtype=np.float64),
            "burst_peak_to_peak_uv": np.empty(0, dtype=np.float32),
        }

    # Gather (B, C, W) windows safely (guarding against partial tail slices)
    raw_wins = np.zeros((batch_size, n_channels, win_len), dtype=np.float32)
    total_avail = int(data_uv.shape[1])
    for b_i, s in enumerate(starts):
        s_int = max(0, int(s))
        e_int = min(total_avail, s_int + win_len)
        if e_int > s_int:
            raw_wins[b_i, :, : e_int - s_int] = data_uv[:, s_int:e_int]

    finite_mask = np.all(np.isfinite(raw_wins), axis=2)
    raw_wins = np.nan_to_num(raw_wins, nan=0.0, posinf=0.0, neginf=0.0)

    max_abs_ch = np.max(np.abs(raw_wins), axis=2)
    std_ch = np.std(raw_wins, axis=2)
    good_mask = finite_mask & (max_abs_ch <= cfg.broken_channel_uv) & (std_ch >= cfg.flat_channel_std_uv)

    # Single-pass quantile normalization across time axis
    q25, med, q75 = np.quantile(raw_wins, [0.25, 0.50, 0.75], axis=2)
    iqr = np.maximum(q75 - q25, cfg.iqr_floor_uv)
    norm_wins = ((raw_wins - med[:, :, None]) / iqr[:, :, None]).astype(np.float32, copy=False)
    norm_wins[~good_mask] = 0.0

    # Good-channel statistics
    abs_wins = np.abs(raw_wins)
    good_counts = np.sum(good_mask, axis=1)
    safe_counts = np.maximum(good_counts, 1)[:, None]
    masked_abs = np.where(good_mask[:, :, None], abs_wins, 0.0)
    voltage_envelopes = np.sum(masked_abs, axis=1) / safe_counts  # (B, W)

    peak_sample_idx = np.argmax(voltage_envelopes, axis=1).astype(np.int64)
    true_burst_time_sec = (starts + peak_sample_idx) / float(fs)

    ptp_per_ch = np.max(raw_wins, axis=2) - np.min(raw_wins, axis=2)
    ptp_good = np.where(good_mask, ptp_per_ch, 0.0)
    burst_p2p_uv = np.max(ptp_good, axis=1).astype(np.float32)

    base_ref = float(
        baseline_p2p_uv
        if baseline_p2p_uv is not None
        else cwt_summaries.get("global_background_baseline", 1.0)
    )
    base_ref = max(base_ref, 1.0)
    scaled_abs_v = burst_p2p_uv / 1000.0
    rel_amp = burst_p2p_uv / base_ref

    # Instantaneous PSD from precomputed Cz Morlet power
    power_cz_full = cwt_summaries["power_cz_full"]
    freqs = cwt_summaries["freqs"]
    delta_mask = cwt_summaries["delta_mask"]
    n_rec_samples = int(cwt_summaries["n_samples"])

    global_peak_idx = np.clip(starts + peak_sample_idx, 0, n_rec_samples - 1)
    instant_psds = power_cz_full[:, global_peak_idx].T.astype(np.float64, copy=False)  # (B, F)

    total_power_sum = np.sum(instant_psds, axis=1) + 1e-24
    delta_ratio = (np.sum(instant_psds[:, delta_mask], axis=1) / total_power_sum).astype(np.float32)

    psd_pmf = instant_psds / total_power_sum[:, None]
    log2_f = np.log2(max(len(freqs), 2))
    spec_entropy = -np.sum(psd_pmf * np.log2(psd_pmf + 1e-12), axis=1) / log2_f
    spec_entropy = np.clip(spec_entropy, 0.0, 1.0).astype(np.float32)

    # Contiguous FWHM around peak_sample_idx
    burst_width_sec = np.zeros(batch_size, dtype=np.float32)
    for b_i in range(batch_size):
        if good_counts[b_i] > 0:
            fwhm_samps = _contiguous_fwhm_samples(voltage_envelopes[b_i], int(peak_sample_idx[b_i]))
            burst_width_sec[b_i] = float(fwhm_samps) / float(fs)

    # Sharpness over good channels only
    deriv_max_ch = np.max(np.abs(np.diff(raw_wins, axis=2)), axis=2)
    deriv_max_good = np.max(np.where(good_mask, deriv_max_ch, 0.0), axis=1)
    peak_env = np.max(voltage_envelopes, axis=1)
    sharpness = np.where(
        good_counts > 0,
        deriv_max_good / (peak_env + 1e-6),
        0.0,
    ).astype(np.float32)

    # O(1) prefix-sum Delta PLV
    csum_plv = cwt_summaries["csum_plv"]
    end_indices = np.clip(starts + win_len, 0, n_rec_samples)
    start_clamped = np.clip(starts, 0, n_rec_samples)
    eff_len = np.maximum(end_indices - start_clamped, 1)
    plv_complex = (csum_plv[:, end_indices] - csum_plv[:, start_clamped]) / eff_len[None, :]
    cwt_delta_plv = np.mean(np.abs(plv_complex), axis=0).astype(np.float32)

    # O(1) peak-relative ERSP suppression drop (dB): [t_peak-2.5, t_peak-0.5] vs [t_peak+0.5, t_peak+2.5]
    csum_fast = cwt_summaries["csum_fast"]
    quiet_fast = float(cwt_summaries["global_quiet_fast_power"])
    min_seg_samples = max(int(0.25 * fs), 1)
    s_05 = int(0.5 * fs)
    s_25 = int(2.5 * fs)

    cwt_suppression_db = np.zeros(batch_size, dtype=np.float32)
    for b_i in range(batch_size):
        tp = int(global_peak_idx[b_i])
        b_start = max(0, tp - s_25)
        b_end = max(0, tp - s_05)
        if b_end - b_start >= min_seg_samples:
            base_pw = (csum_fast[b_end] - csum_fast[b_start]) / float(b_end - b_start)
        else:
            base_pw = quiet_fast

        p_start = min(n_rec_samples, tp + s_05)
        p_end = min(n_rec_samples, tp + s_25)
        if p_end - p_start >= min_seg_samples:
            post_pw = (csum_fast[p_end] - csum_fast[p_start]) / float(p_end - p_start)
        else:
            post_pw = base_pw

        cwt_suppression_db[b_i] = float(
            np.clip(10.0 * np.log10((post_pw + 1e-24) / (base_pw + 1e-24)), -40.0, 40.0)
        )

    physics_8d = np.stack(
        [
            scaled_abs_v,
            rel_amp,
            delta_ratio,
            spec_entropy,
            burst_width_sec,
            sharpness,
            cwt_delta_plv,
            cwt_suppression_db,
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    # Features 8..13 (spatial generality, electrode pop, frontal EOG, EMG HF, macro & fast rhythmicity)
    ch_names = list(cfg.standard_10_20)
    frontal_idxs = [ch_names.index(c) for c in ("Fp1", "Fp2") if c in ch_names and ch_names.index(c) < n_channels]
    posterior_idxs = [
        ch_names.index(c)
        for c in ("P3", "Pz", "P4", "O1", "O2")
        if c in ch_names and ch_names.index(c) < n_channels
    ]
    half_core = max(1, int(round(1.5 * fs)))  # 384 samples @ 256 Hz

    ctx_macro = context_summaries.get("macro_16hz") if context_summaries is not None else None
    ctx_fast = context_summaries.get("fast_16hz") if context_summaries is not None else None
    ctx_hf_emg = context_summaries.get("hf_emg_ratio_16hz") if context_summaries is not None else None
    ctx_fs = int(context_summaries.get("context_fs", 16)) if context_summaries is not None else 16
    step_ctx = max(1, fs // max(ctx_fs, 1))

    spatial_generality = np.zeros(batch_size, dtype=np.float32)
    electrode_pop_ratio = np.zeros(batch_size, dtype=np.float32)
    frontal_eog_ratio = np.zeros(batch_size, dtype=np.float32)
    emg_hf_ratio = np.zeros(batch_size, dtype=np.float32)
    macro_periodicity = np.zeros(batch_size, dtype=np.float32)
    fast_rhythmicity = np.zeros(batch_size, dtype=np.float32)

    for b_i in range(batch_size):
        g_mask = good_mask[b_i]
        if np.any(g_mask):
            p_idx = int(peak_sample_idx[b_i])
            c_start = max(0, p_idx - half_core)
            c_end = min(win_len, p_idx + half_core)
            if c_end <= c_start:
                c_start, c_end = 0, win_len

            core = raw_wins[b_i, :, c_start:c_end]
            core_p2p = np.ptp(core, axis=1)
            good_p2p = core_p2p[g_mask]

            q80_p2p = float(np.percentile(good_p2p, 80))
            if q80_p2p > 1e-6:
                spatial_generality[b_i] = float(np.mean(good_p2p >= (0.35 * q80_p2p)))

            max_ch_p2p = float(np.max(good_p2p))
            med_ch_p2p = float(np.median(good_p2p))
            electrode_pop_ratio[b_i] = float(np.log1p(max_ch_p2p / (med_ch_p2p + 1e-6)))

            f_vals = [float(core_p2p[idx]) for idx in frontal_idxs if g_mask[idx]]
            p_vals = [float(core_p2p[idx]) for idx in posterior_idxs if g_mask[idx]]
            if f_vals and p_vals:
                frontal_eog_ratio[b_i] = float(
                    np.log1p(float(np.mean(f_vals)) / (float(np.mean(p_vals)) + 1e-6))
                )

            # High-beta 20-30 Hz / 0.5-30 Hz energy ratio on Hann-windowed core good channels
            core_good = core[g_mask].astype(np.float64, copy=False)
            core_centered = core_good - np.mean(core_good, axis=1, keepdims=True)
            hann_w = np.hanning(core_centered.shape[1]) if core_centered.shape[1] > 1 else np.ones(1, dtype=np.float64)
            freqs_c = np.fft.rfftfreq(core_centered.shape[1], d=1.0 / float(fs))
            psd_c = np.median(np.abs(np.fft.rfft(core_centered * hann_w[None, :], axis=1)) ** 2, axis=0)
            p_tot_c = float(np.sum(psd_c[(freqs_c >= 0.5) & (freqs_c <= 30.0)]))
            p_hb_c = float(np.sum(psd_c[(freqs_c >= 20.0) & (freqs_c <= 30.0)]))
            hb_ratio_core = float(np.clip(p_hb_c / (p_tot_c + 1e-12), 0.0, 1.0))

            if ctx_hf_emg is not None and len(ctx_hf_emg) > 0:
                g_c0 = max(0, (int(starts[b_i]) + c_start) // step_ctx)
                g_c1 = min(len(ctx_hf_emg), max(g_c0 + 1, (int(starts[b_i]) + c_end) // step_ctx))
                hf_core = float(np.mean(ctx_hf_emg[g_c0:g_c1]))
                emg_hf_ratio[b_i] = float(np.clip(0.65 * hf_core + 0.35 * hb_ratio_core, 0.0, 1.0))
            else:
                emg_hf_ratio[b_i] = hb_ratio_core

            if ctx_macro is not None and ctx_fast is not None and len(ctx_macro) > 0:
                win_center_samp = int(starts[b_i]) + (win_len // 2)
                c16_idx = int(np.clip(round(win_center_samp / float(step_ctx)), 0, len(ctx_macro) - 1))
                macro_periodicity[b_i] = float(ctx_macro[c16_idx])
                fast_rhythmicity[b_i] = float(ctx_fast[c16_idx])
            else:
                # Deterministic window-local 16 Hz envelope autocorrelation fallback
                win_env16 = _compute_16hz_q75_envelope(raw_wins[b_i], g_mask, fs)
                m_len = win_env16.shape[0]
                if m_len >= 16:
                    c_local = np.array([m_len // 2], dtype=np.int64)
                    macro_periodicity[b_i] = float(
                        _sliding_acf_peak_numba(
                            win_env16,
                            c_local,
                            min_trough_lag=min(24, max(2, m_len // 4)),
                            min_lag=min(56, max(4, m_len // 2)),
                            max_lag=min(96, m_len - 8),
                            half_win=m_len,
                            trough_ceil=0.35,
                            prom_scale=0.15,
                        )[0]
                    )
                    fast_rhythmicity[b_i] = float(
                        _sliding_acf_peak_numba(
                            win_env16,
                            c_local,
                            min_trough_lag=2,
                            min_lag=4,
                            max_lag=min(40, m_len - 8),
                            half_win=m_len,
                            trough_ceil=0.30,
                            prom_scale=0.15,
                        )[0]
                    )

    physics_14d = np.column_stack(
        [
            physics_8d,
            spatial_generality,
            electrode_pop_ratio,
            frontal_eog_ratio,
            emg_hf_ratio,
            macro_periodicity,
            fast_rhythmicity,
        ]
    ).astype(np.float32, copy=False)

    # Reference-invariant Bilateral Symmetry Index (BSI): mean Pearson correlation across
    # the 8 clinical longitudinal bipolar ("double-banana") homologous left/right pairs.
    # Subtracting adjacent channels cancels any common/average reference identically so
    # BSI is immune to the Average-Reference zero-sum anti-correlation artifact (-0.85 on noise).
    ch_map = {name: idx for idx, name in enumerate(cfg.standard_10_20)}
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
    valid_pairs = [
        (ch_map[la], ch_map[lb], ch_map[ra], ch_map[rb])
        for (la, lb), (ra, rb) in bipolar_homologous_names
        if la in ch_map and lb in ch_map and ra in ch_map and rb in ch_map
        and max(ch_map[la], ch_map[lb], ch_map[ra], ch_map[rb]) < n_channels
    ]
    if valid_pairs:
        bsi_sum = np.zeros(batch_size, dtype=np.float64)
        bsi_cnt = np.zeros(batch_size, dtype=np.float64)
        for la, lb, ra, rb in valid_pairs:
            pair_ok = good_mask[:, la] & good_mask[:, lb] & good_mask[:, ra] & good_mask[:, rb]
            dl = raw_wins[:, la, :].astype(np.float64, copy=False) - raw_wins[:, lb, :].astype(np.float64, copy=False)
            dr = raw_wins[:, ra, :].astype(np.float64, copy=False) - raw_wins[:, rb, :].astype(np.float64, copy=False)
            dl_c = dl - np.mean(dl, axis=1, keepdims=True)
            dr_c = dr - np.mean(dr, axis=1, keepdims=True)
            cov_p = np.sum(dl_c * dr_c, axis=1)
            vl_p = np.sum(dl_c ** 2, axis=1)
            vr_p = np.sum(dr_c ** 2, axis=1)
            ok_p = pair_ok & (vl_p > 1e-12) & (vr_p > 1e-12)
            r_p = np.where(ok_p, cov_p / np.sqrt(np.maximum(vl_p * vr_p, 1e-24)), 0.0)
            bsi_sum += np.where(ok_p, r_p, 0.0)
            bsi_cnt += ok_p.astype(np.float64)
        bsi = np.where(bsi_cnt > 0.0, bsi_sum / np.maximum(bsi_cnt, 1.0), 0.0)
    else:
        left_idx = np.asarray(cfg.left_idx, dtype=np.int64)
        right_idx = np.asarray(cfg.right_idx, dtype=np.int64)
        l_good = good_mask[:, left_idx]
        r_good = good_mask[:, right_idx]
        l_cnt = np.sum(l_good, axis=1)
        r_cnt = np.sum(r_good, axis=1)
        lm_raw = np.sum(np.where(l_good[:, :, None], raw_wins[:, left_idx, :], 0.0), axis=1) / np.maximum(l_cnt, 1)[:, None]
        rm_raw = np.sum(np.where(r_good[:, :, None], raw_wins[:, right_idx, :], 0.0), axis=1) / np.maximum(r_cnt, 1)[:, None]
        lm_c = lm_raw - np.mean(lm_raw, axis=1, keepdims=True)
        rm_c = rm_raw - np.mean(rm_raw, axis=1, keepdims=True)
        cov = np.sum(lm_c * rm_c, axis=1)
        var_l = np.sum(lm_c ** 2, axis=1)
        var_r = np.sum(rm_c ** 2, axis=1)
        valid_bsi = (l_cnt > 0) & (r_cnt > 0) & (var_l > 1e-12) & (var_r > 1e-12)
        bsi = np.where(valid_bsi, cov / np.sqrt(np.maximum(var_l * var_r, 1e-24)), 0.0)
    bsi = np.nan_to_num(bsi, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Suppression Ratio computed strictly over good_mask channels
    iso_good = (abs_wins < 15.0) & good_mask[:, :, None]
    iso_counts = np.sum(iso_good, axis=(1, 2))
    denom = np.maximum(good_counts * win_len, 1)
    suppression_ratio_sr = np.where(
        good_counts > 0,
        (iso_counts / denom) * 100.0,
        0.0,
    ).astype(np.float32)
    background_index = (1.0 - (suppression_ratio_sr / 100.0)).astype(np.float32)

    return {
        "norm_wins": norm_wins,
        "raw_wins": raw_wins,
        "good_mask": good_mask,
        "physics_14d": physics_14d,
        "physics_8d": physics_14d[:, :8].copy(),
        "physics_features": physics_14d,
        "bsi": bsi,
        "suppression_ratio_sr": suppression_ratio_sr,
        "background_index": background_index,
        "peak_sample_idx": peak_sample_idx,
        "true_burst_time_sec": true_burst_time_sec,
        "burst_peak_to_peak_uv": burst_p2p_uv,
    }


# ==============================================================================
# 2. Cross-Patient Hidden Commonality Engine
# ==============================================================================
def extract_centered_waveforms(
    waveforms_by_id: Mapping[str, np.ndarray],
    burst_ids: Sequence[str],
    cz_idx: int = 9,
    target_samples: int = 2048,
) -> tuple[np.ndarray, list[str]]:
    """
    Center each burst waveform on its Cz peak via direct slicing and edge padding (NO np.roll).
    """
    aligned_list: list[np.ndarray] = []
    valid_ids: list[str] = []
    center = target_samples // 2

    for bid in burst_ids:
        wave = waveforms_by_id.get(bid)
        if wave is None:
            continue
        arr = np.asarray(wave, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != target_samples:
            continue

        peak_idx = int(np.argmax(np.abs(arr[cz_idx])))
        shift = int(np.clip(center - peak_idx, -target_samples // 4, target_samples // 4))

        centered = np.empty_like(arr)
        if shift == 0:
            centered[:] = arr
        elif shift > 0:
            # Peak was earlier than center -> shift right, edge-pad left
            centered[:, shift:] = arr[:, : target_samples - shift]
            centered[:, :shift] = arr[:, :1]
        else:
            # Peak was later than center -> shift left, edge-pad right
            k = -shift
            centered[:, : target_samples - k] = arr[:, k:]
            centered[:, target_samples - k :] = arr[:, -1:]

        aligned_list.append(centered)
        valid_ids.append(bid)

    if not aligned_list:
        return np.empty((0, 19, target_samples), dtype=np.float32), []

    return np.stack(aligned_list, axis=0).astype(np.float32, copy=False), valid_ids


def align_burst_polarities(
    aligned_waves: np.ndarray,
    cz_idx: int = 9,
) -> np.ndarray:
    """
    Two-pass Cz polarity alignment so inverted dipole complexes reinforce rather than cancel.
    """
    if aligned_waves.shape[0] == 0:
        return aligned_waves.copy()

    waves = aligned_waves.astype(np.float32, copy=True)
    cz_traces = waves[:, cz_idx, :]

    # Anchor pass 1 on the highest-energy Cz burst
    energies = np.sum(cz_traces ** 2, axis=1)
    anchor_idx = int(np.argmax(energies))
    ref1 = cz_traces[anchor_idx]

    dots1 = cz_traces @ ref1
    flip1 = np.where(dots1 < 0.0, -1.0, 1.0).astype(np.float32)
    pass1 = waves * flip1[:, None, None]

    # Pass 2 against robust median Cz template
    template_cz = np.median(pass1[:, cz_idx, :], axis=0)
    dots2 = waves[:, cz_idx, :] @ template_cz
    flip2 = np.where(dots2 < 0.0, -1.0, 1.0).astype(np.float32)
    return (waves * flip2[:, None, None]).astype(np.float32, copy=False)


@numba.njit(parallel=True, cache=True)
def _sample_entropy_batch_numba(
    sub_signals: np.ndarray,
    m: int,
    r_factor: float,
) -> np.ndarray:
    """
    Parallel Numba Sample Entropy (Richman & Moorman 2000) using t_m[:-1] template alignment.
    """
    n_bursts, n_pts = sub_signals.shape
    out = np.zeros(n_bursts, dtype=np.float32)
    n_tmpl = n_pts - m

    for b_idx in numba.prange(n_bursts):
        sig = sub_signals[b_idx]
        std_val = np.std(sig)
        if (not np.isfinite(std_val)) or std_val < 1e-8 or n_tmpl <= 1:
            out[b_idx] = 0.0
            continue

        tol = r_factor * std_val
        count_m = 0
        count_m1 = 0

        for i in range(n_tmpl):
            for j in range(i + 1, n_tmpl):
                match_m = True
                for k in range(m):
                    if abs(sig[i + k] - sig[j + k]) > tol:
                        match_m = False
                        break
                if match_m:
                    count_m += 2
                    if abs(sig[i + m] - sig[j + m]) <= tol:
                        count_m1 += 2

        if count_m == 0:
            out[b_idx] = 0.0
        elif count_m1 == 0:
            # Finite upper-bound estimate when m-matches exist with zero (m+1)-matches
            out[b_idx] = np.float32(np.log(float(count_m)))
        else:
            out[b_idx] = np.float32(-np.log(float(count_m1) / float(count_m)))

    return out


def compute_sample_entropy_numba(
    cz_signals: np.ndarray,
    m: int = 2,
    r_factor: float = 0.2,
    decimate_factor: int = 8,
) -> np.ndarray:
    """
    Compute anti-aliased decimated Sample Entropy across a batch of Cz burst traces (N, T).
    """
    signals = np.nan_to_num(np.asarray(cz_signals, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if signals.ndim == 1:
        signals = signals[None, :]
    if signals.shape[0] == 0:
        return np.empty(0, dtype=np.float32)

    if decimate_factor > 1 and signals.shape[1] >= decimate_factor * 6:
        sub = decimate(signals, decimate_factor, axis=1, zero_phase=True)
    elif decimate_factor > 1:
        sub = signals[:, ::decimate_factor]
    else:
        sub = signals

    sub = np.ascontiguousarray(sub, dtype=np.float64)
    return _sample_entropy_batch_numba(sub, int(m), float(r_factor))


def _tort_mi_from_phase_amp(
    phase: np.ndarray,
    amp: np.ndarray,
    edges: np.ndarray,
    n_bins: int,
) -> float:
    bin_idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    sums = np.bincount(bin_idx, weights=amp, minlength=n_bins).astype(np.float64)
    counts = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)
    amp_ph = np.where(counts > 0, sums / np.maximum(counts, 1.0), 0.0)
    total = float(np.sum(amp_ph))
    if total <= 1e-12:
        return 0.0
    p = amp_ph / total
    q = 1.0 / float(n_bins)
    nonzero = p > 0
    kl = float(np.sum(p[nonzero] * np.log(p[nonzero] / q)))
    return float(max(0.0, kl / np.log(float(n_bins))))


def compute_tort_pac_with_surrogates(
    aligned_waves: np.ndarray,
    patient_ids: Sequence[str],
    fs: int = 256,
    n_bins: int = 18,
    n_surrogates: int = 50,
    cz_idx: int = 9,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute per-burst and per-patient-pooled Tort Phase-Amplitude Coupling (1-4 Hz phase vs
    13-30 Hz amplitude on Cz) alongside time-shift surrogate z-scores.
    """
    n_bursts = int(aligned_waves.shape[0])
    if n_bursts == 0:
        return {
            "per_burst_mi": np.empty(0, dtype=np.float32),
            "per_burst_surrogate_z": np.empty(0, dtype=np.float32),
            "patient_pooled_mi": {},
            "patient_surrogate_z": {},
        }

    nyq = float(fs) / 2.0
    sos_d = butter(4, [1.0 / nyq, 4.0 / nyq], btype="band", output="sos")
    sos_b = butter(4, [13.0 / nyq, min(30.0, nyq - 0.5) / nyq], btype="band", output="sos")

    cz_all = aligned_waves[:, cz_idx, :].astype(np.float64, copy=False)
    delta_all = sosfiltfilt(sos_d, cz_all, axis=1)
    beta_all = sosfiltfilt(sos_b, cz_all, axis=1)

    phases = np.angle(hilbert(delta_all, axis=1))
    amps = np.abs(hilbert(beta_all, axis=1))

    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    per_burst_mi = np.zeros(n_bursts, dtype=np.float32)
    for i in range(n_bursts):
        per_burst_mi[i] = _tort_mi_from_phase_amp(phases[i], amps[i], edges, n_bins)

    rng = np.random.default_rng(seed)
    pat_series = np.asarray(list(patient_ids), dtype=object)
    unique_pats = sorted(set(pat_series.tolist()))

    patient_pooled_mi: dict[str, float] = {}
    patient_surrogate_z: dict[str, float] = {}
    per_burst_z = np.zeros(n_bursts, dtype=np.float32)

    min_shift = max(int(0.5 * fs), 1)
    for pat in unique_pats:
        mask = pat_series == pat
        ph_pool = phases[mask].ravel()
        am_pool = amps[mask].ravel()
        pooled_mi = _tort_mi_from_phase_amp(ph_pool, am_pool, edges, n_bins)
        patient_pooled_mi[pat] = pooled_mi

        t_len = ph_pool.shape[0]
        if t_len > 2 * min_shift + 1 and n_surrogates > 0:
            shifts = rng.integers(min_shift, t_len - min_shift, size=n_surrogates)
            surr_mis = np.array(
                [
                    _tort_mi_from_phase_amp(ph_pool, np.roll(am_pool, int(sh)), edges, n_bins)
                    for sh in shifts
                ],
                dtype=np.float64,
            )
            surr_mean = float(np.mean(surr_mis))
            surr_std = float(np.std(surr_mis))
            z_val = float((pooled_mi - surr_mean) / (surr_std + 1e-8))
        else:
            z_val = 0.0

        patient_surrogate_z[pat] = z_val
        per_burst_z[mask] = float(z_val)

    return {
        "per_burst_mi": per_burst_mi,
        "per_burst_surrogate_z": per_burst_z,
        "patient_pooled_mi": patient_pooled_mi,
        "patient_surrogate_z": patient_surrogate_z,
    }


def compute_aperiodic_1f_features(
    cz_signals: np.ndarray,
    fs: int = 256,
    fit_range_hz: tuple[float, float] = (2.0, 26.0),
    beta_range_hz: tuple[float, float] = (13.0, 26.0),
) -> dict[str, np.ndarray]:
    """
    FOOOF-inspired aperiodic 1/f spectral parameterization on Cz burst traces `(N, T)`.

    Fits a two-pass peak-masked log10-power vs log10-frequency linear baseline
    `log10 P(f) = offset - chi * log10(f)` inside the flat clinical passband (`2-26 Hz`),
    returning:
    - `aperiodic_exponent`: per-burst positive 1/f exponent `chi` (steeper = stronger delta dominance)
    - `beta_excess_db`: mean oscillatory beta power (`13-26 Hz`) above the 1/f floor in dB
    - `psd_freqs`, `psd_median_db`, `psd_aperiodic_db`, `psd_aperiodic_exponent`: cohort median spectra
    """
    sigs = np.asarray(cz_signals, dtype=np.float64)
    if sigs.ndim == 1:
        sigs = sigs[None, :]
    n_bursts, n_t = sigs.shape
    if n_bursts == 0 or n_t < 64:
        return {
            "aperiodic_exponent": np.empty(0, dtype=np.float32),
            "beta_excess_db": np.empty(0, dtype=np.float32),
            "psd_freqs": np.empty(0, dtype=np.float32),
            "psd_median_db": np.empty(0, dtype=np.float32),
            "psd_aperiodic_db": np.empty(0, dtype=np.float32),
            "psd_aperiodic_exponent": np.float32(0.0),
        }

    nperseg = min(512, n_t)
    freqs, pxx = welch(sigs, fs=float(fs), nperseg=nperseg, axis=1)
    fit_mask = (freqs >= float(fit_range_hz[0])) & (freqs <= float(fit_range_hz[1]))
    beta_mask = (freqs >= float(beta_range_hz[0])) & (freqs <= float(beta_range_hz[1]))
    disp_mask = (freqs >= 1.0) & (freqs <= min(28.0, float(fs) / 2.0 - 1.0))

    f_fit = freqs[fit_mask]
    log_f = np.log10(f_fit)
    log_p_all = np.log10(np.maximum(pxx[:, fit_mask], 1e-20))
    log_f_beta = np.log10(freqs[beta_mask])
    log_p_beta_all = np.log10(np.maximum(pxx[:, beta_mask], 1e-20))

    exponents = np.zeros(n_bursts, dtype=np.float32)
    beta_excess = np.zeros(n_bursts, dtype=np.float32)

    # Vectorized pass-1 OLS across all bursts, followed by iterative positive-peak masking (FOOOF-style)
    x_mean = float(np.mean(log_f))
    x_c = log_f - x_mean
    x_var = float(np.sum(x_c ** 2)) + 1e-12

    y_mean1 = np.mean(log_p_all, axis=1, keepdims=True)
    slope1 = ((log_p_all - y_mean1) @ x_c) / x_var
    intercept1 = y_mean1[:, 0] - slope1 * x_mean
    resid1 = log_p_all - (intercept1[:, None] + slope1[:, None] * log_f[None, :])

    # Vectorized pass-2 peak-masked OLS across all bursts simultaneously
    med_r = np.median(resid1, axis=1, keepdims=True)
    mad_r = 1.4826 * np.median(np.abs(resid1 - med_r), axis=1, keepdims=True) + 1e-6
    floor_mask = resid1 <= (med_r + 1.5 * mad_r)  # (N, F_fit)
    w_f = floor_mask.astype(np.float64)
    n_f = np.sum(w_f, axis=1)
    has_enough = n_f >= 6.0
    n_safe = np.maximum(n_f, 1.0)
    xm2 = (w_f @ log_f) / n_safe
    ym2 = np.sum(w_f * log_p_all, axis=1) / n_safe
    dx2 = log_f[None, :] - xm2[:, None]
    dy2 = log_p_all - ym2[:, None]
    sl2 = np.sum(w_f * dx2 * dy2, axis=1) / (np.sum(w_f * dx2 * dx2, axis=1) + 1e-12)
    ic2 = ym2 - sl2 * xm2
    sl_final = np.where(has_enough, sl2, slope1)
    ic_final = np.where(has_enough, ic2, intercept1)

    exponents = (-sl_final).astype(np.float32)
    pred_beta_all = ic_final[:, None] + sl_final[:, None] * log_f_beta[None, :]
    beta_excess = (10.0 * np.mean(log_p_beta_all - pred_beta_all, axis=1)).astype(np.float32)

    # Cohort median log-log spectrum & FOOOF aperiodic baseline for visualization
    med_psd_disp = np.median(pxx[:, disp_mask], axis=0)
    med_psd_db = (10.0 * np.log10(np.maximum(med_psd_disp, 1e-20))).astype(np.float32)
    med_log_p_fit = np.log10(np.maximum(np.median(pxx[:, fit_mask], axis=0), 1e-20))
    sl_c1 = float(np.sum((med_log_p_fit - float(np.mean(med_log_p_fit))) * x_c) / x_var)
    ic_c1 = float(np.mean(med_log_p_fit)) - sl_c1 * x_mean
    res_c = med_log_p_fit - (ic_c1 + sl_c1 * log_f)
    mad_c = 1.4826 * float(np.median(np.abs(res_c - float(np.median(res_c))))) + 1e-6
    fm_c = res_c <= (float(np.median(res_c)) + 1.5 * mad_c)
    if int(np.sum(fm_c)) >= 6:
        xf = log_f[fm_c]
        yf = med_log_p_fit[fm_c]
        xm = float(np.mean(xf))
        xc = xf - xm
        sl_c = float(np.sum((yf - float(np.mean(yf))) * xc) / (float(np.sum(xc ** 2)) + 1e-12))
        ic_c = float(np.mean(yf)) - sl_c * xm
    else:
        sl_c, ic_c = sl_c1, ic_c1
    psd_freqs = freqs[disp_mask].astype(np.float32)
    psd_aperiodic_db = (10.0 * (ic_c + sl_c * np.log10(np.maximum(psd_freqs, 1e-6)))).astype(np.float32)

    return {
        "aperiodic_exponent": np.nan_to_num(exponents, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "beta_excess_db": np.nan_to_num(beta_excess, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "psd_freqs": psd_freqs,
        "psd_median_db": med_psd_db,
        "psd_aperiodic_db": psd_aperiodic_db,
        "psd_aperiodic_exponent": np.float32(-sl_c),
    }


def compute_pac_comodulogram(
    cz_aligned: np.ndarray,
    fs: int = 256,
    phase_freqs: Sequence[float] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0),
    amp_freqs: Sequence[float] = (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0),
    n_bins: int = 18,
    n_surrogates: int = 30,
    max_bursts: int = 1200,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Compute pooled multi-frequency Tort PAC Comodulogram (`phase_freqs x amp_freqs`) with
    circular time-shift surrogate z-scores on concatenated aligned Cz bursts (eliminating
    short-window finite-sample floor bias).
    """
    p_arr = np.asarray(phase_freqs, dtype=np.float32)
    a_arr = np.asarray(amp_freqs, dtype=np.float32)
    mi_mat = np.zeros((len(p_arr), len(a_arr)), dtype=np.float32)
    z_mat = np.zeros((len(p_arr), len(a_arr)), dtype=np.float32)

    sigs = np.asarray(cz_aligned, dtype=np.float64)
    if sigs.ndim == 1:
        sigs = sigs[None, :]
    n_b = int(sigs.shape[0])
    if n_b == 0 or sigs.shape[1] < 128:
        return {
            "pac_phase_freqs": p_arr,
            "pac_amp_freqs": a_arr,
            "pac_comodulogram_mi": mi_mat,
            "pac_comodulogram_z": z_mat,
        }

    rng = np.random.default_rng(seed)
    if n_b > max_bursts:
        pick = np.sort(rng.choice(n_b, size=max_bursts, replace=False))
        sigs = sigs[pick]

    nyq = float(fs) / 2.0
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)

    phase_pools: list[np.ndarray] = []
    for pf in p_arr:
        bw = 0.5 if float(pf) <= 4.0 else 0.75
        lo = max(0.5, float(pf) - bw)
        hi = min(nyq - 1.0, float(pf) + bw)
        sos_p = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
        filt_p = sosfiltfilt(sos_p, sigs, axis=1)
        ph = np.angle(hilbert(filt_p, axis=1)).ravel()
        phase_pools.append(ph)

    amp_pools: list[np.ndarray] = []
    for af in a_arr:
        bw = 2.0
        lo = max(4.0, float(af) - bw)
        hi = min(nyq - 0.5, float(af) + bw)
        if hi <= lo + 0.5:
            amp_pools.append(np.zeros_like(phase_pools[0]))
            continue
        sos_a = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
        filt_a = sosfiltfilt(sos_a, sigs, axis=1)
        am = np.abs(hilbert(filt_a, axis=1)).ravel()
        amp_pools.append(am)

    t_len = phase_pools[0].shape[0]
    min_shift = max(int(0.5 * fs), 1)
    can_surr = t_len > 2 * min_shift + 1 and n_surrogates > 0
    shifts = rng.integers(min_shift, t_len - min_shift, size=n_surrogates) if can_surr else np.empty(0, dtype=np.int64)

    for pi, ph_pool in enumerate(phase_pools):
        bin_idx = np.clip(np.digitize(ph_pool, edges) - 1, 0, n_bins - 1)
        counts = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)
        denom_c = np.maximum(counts, 1.0)
        log_nb = float(np.log(float(n_bins)))
        q_unif = 1.0 / float(n_bins)

        for ai, am_pool in enumerate(amp_pools):
            def _mi_from_sums(sums: np.ndarray) -> float:
                amp_ph = np.where(counts > 0, sums / denom_c, 0.0)
                tot = float(np.sum(amp_ph))
                if tot <= 1e-12:
                    return 0.0
                p = amp_ph / tot
                nz = p > 0
                kl = float(np.sum(p[nz] * np.log(p[nz] / q_unif)))
                return float(max(0.0, kl / log_nb))

            obs_sums = np.bincount(bin_idx, weights=am_pool, minlength=n_bins).astype(np.float64)
            obs_mi = _mi_from_sums(obs_sums)
            mi_mat[pi, ai] = np.float32(obs_mi)
            if can_surr:
                # Zero-copy two-slice bincount matching np.roll(am_pool, sh) identically without copying arrays
                s_vals = np.empty(len(shifts), dtype=np.float64)
                for s_i, sh_raw in enumerate(shifts):
                    sh = int(sh_raw)
                    s1 = np.bincount(bin_idx[:sh], weights=am_pool[t_len - sh :], minlength=n_bins).astype(np.float64)
                    s2 = np.bincount(bin_idx[sh:], weights=am_pool[: t_len - sh], minlength=n_bins).astype(np.float64)
                    s_vals[s_i] = _mi_from_sums(s1 + s2)
                z_mat[pi, ai] = np.float32((obs_mi - float(np.mean(s_vals))) / (float(np.std(s_vals)) + 1e-8))

    return {
        "pac_phase_freqs": p_arr,
        "pac_amp_freqs": a_arr,
        "pac_comodulogram_mi": mi_mat,
        "pac_comodulogram_z": z_mat,
    }


def _compute_delta_wpli_chunk(
    waves_chunk: np.ndarray,
    sos_delta: np.ndarray,
    tri_r: np.ndarray,
    tri_c: np.ndarray,
) -> np.ndarray:
    """Batched zero-phase SOS delta bandpass + analytic wPLI across `(M, C, T)` waveforms."""
    delta_chs = sosfiltfilt(sos_delta, waves_chunk.astype(np.float64, copy=False), axis=2)
    analytic = hilbert(delta_chs, axis=2)
    im_cross = np.imag(analytic[:, tri_r, :] * np.conj(analytic[:, tri_c, :]))
    num = np.abs(np.mean(im_cross, axis=2))
    den = np.mean(np.abs(im_cross), axis=2) + 1e-12
    return np.clip(num / den, 0.0, 1.0).astype(np.float32)


def compute_delta_wpli_nmf(
    aligned_waves: np.ndarray,
    fs: int = 256,
    n_components: int = 4,
    channel_names: Sequence[str] = STANDARD_10_20,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute 171 upper-triangular delta-band (1-4 Hz) weighted Phase Lag Index (wPLI) pairs
    per burst via batched SOS filtering and factorize via NMF with convergence checking.
    """
    n_bursts, n_ch, _ = aligned_waves.shape
    tri_r, tri_c = np.triu_indices(n_ch, k=1)
    n_pairs = len(tri_r)  # 171 for 19 channels

    if n_bursts < 2:
        return {
            "scores": np.zeros((n_bursts, 0), dtype=np.float32),
            "components": np.zeros((0, n_pairs), dtype=np.float32),
            "pair_indices": (tri_r, tri_c),
            "archetype_names": [],
            "converged": False,
        }

    nyq = float(fs) / 2.0
    sos_delta = butter(4, [1.0 / nyq, 4.0 / nyq], btype="band", output="sos")

    wpli_matrix = np.zeros((n_bursts, n_pairs), dtype=np.float32)
    chunk_sz = 128
    for c0 in range(0, n_bursts, chunk_sz):
        c1 = min(c0 + chunk_sz, n_bursts)
        try:
            wpli_matrix[c0:c1] = _compute_delta_wpli_chunk(aligned_waves[c0:c1], sos_delta, tri_r, tri_c)
        except Exception:
            for i in range(c0, c1):
                try:
                    wpli_matrix[i] = _compute_delta_wpli_chunk(aligned_waves[i : i + 1], sos_delta, tri_r, tri_c)[0]
                except Exception:
                    pass

    return _fit_delta_wpli_nmf_from_matrix(
        wpli_matrix,
        tri_r=tri_r,
        tri_c=tri_c,
        n_components=n_components,
        channel_names=channel_names,
        seed=seed,
    )


def _compute_preburst_vigilance_batch(
    waves: np.ndarray,
    fs: int = 256,
) -> np.ndarray:
    """
    Compute pre-burst vigilance proxy: ratio of (theta+alpha 4-13 Hz) to delta (0.5-4 Hz)
    power in the pre-burst baseline `[-3.5 s, -1.5 s]` (samples `[128, 640)` at 256 Hz)
    averaged across channels. Higher values reflect alert/desynchronized pre-burst background;
    lower values reflect deep delta slowing/drowsiness.
    """
    n_b = int(waves.shape[0])
    if n_b == 0:
        return np.empty(0, dtype=np.float32)
    n_t = int(waves.shape[2])
    s0 = min(int(0.5 * fs), max(0, n_t - 64))
    s1 = min(int(2.5 * fs), n_t)
    if s1 - s0 < 32:
        return np.zeros(n_b, dtype=np.float32)
    seg = waves[:, :, s0:s1].astype(np.float64, copy=False)
    seg = seg - np.mean(seg, axis=2, keepdims=True)
    hann_v = np.hanning(seg.shape[2])
    spec = np.abs(np.fft.rfft(seg * hann_v[None, None, :], axis=2)) ** 2
    freqs = np.fft.rfftfreq(seg.shape[2], d=1.0 / float(fs))
    delta_m = (freqs >= 0.5) & (freqs < 4.0)
    vig_m = (freqs >= 4.0) & (freqs <= 13.0)
    p_delta = np.sum(spec[:, :, delta_m], axis=(1, 2))
    p_vig = np.sum(spec[:, :, vig_m], axis=(1, 2))
    ratio = p_vig / (p_delta + 1e-8)
    return np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _center_single_waveform(
    arr: np.ndarray,
    cz_idx: int = 9,
    target_samples: int = 2048,
) -> np.ndarray:
    """Center a single `(19, target_samples)` waveform on its Cz peak without wrap-around."""
    center = target_samples // 2
    peak_idx = int(np.argmax(np.abs(arr[cz_idx])))
    shift = int(np.clip(center - peak_idx, -target_samples // 4, target_samples // 4))
    centered = np.empty_like(arr)
    if shift == 0:
        centered[:] = arr
    elif shift > 0:
        centered[:, shift:] = arr[:, : target_samples - shift]
        centered[:, :shift] = arr[:, :1]
    else:
        k = -shift
        centered[:, : target_samples - k] = arr[:, k:]
        centered[:, target_samples - k :] = arr[:, -1:]
    return centered


def _fit_delta_wpli_nmf_from_matrix(
    wpli_matrix: np.ndarray,
    tri_r: np.ndarray,
    tri_c: np.ndarray,
    n_components: int = 4,
    channel_names: Sequence[str] = STANDARD_10_20,
    seed: int = 42,
) -> dict[str, Any]:
    """Factorize an `(n_bursts, n_pairs)` Delta wPLI matrix via NMF with PCA fallback."""
    n_bursts, n_pairs = wpli_matrix.shape
    if n_bursts < 2:
        return {
            "scores": np.zeros((n_bursts, 0), dtype=np.float32),
            "components": np.zeros((0, n_pairs), dtype=np.float32),
            "pair_indices": (tri_r, tri_c),
            "archetype_names": [],
            "converged": False,
        }
    n_arch = min(int(n_components), n_bursts - 1, n_pairs)
    converged = False
    archetype_names: list[str] = []
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            nmf = NMF(
                n_components=n_arch,
                init="nndsvda",
                random_state=seed,
                tol=1e-3,
                max_iter=1000,
            )
            scores = nmf.fit_transform(wpli_matrix).astype(np.float32)
            components = nmf.components_.astype(np.float32)
            converged = bool(nmf.n_iter_ < nmf.max_iter)

            if not converged:
                logger.info(
                    "Delta wPLI NMF reached max_iter=%d; retrying with max_iter=2000.",
                    nmf.max_iter,
                )
                nmf_retry = NMF(
                    n_components=n_arch,
                    init="nndsvda",
                    random_state=seed,
                    tol=1e-3,
                    max_iter=2000,
                )
                scores = nmf_retry.fit_transform(wpli_matrix).astype(np.float32)
                components = nmf_retry.components_.astype(np.float32)
                converged = bool(nmf_retry.n_iter_ < nmf_retry.max_iter)

        for k in range(n_arch):
            dom_pair = int(np.argmax(components[k]))
            ch_i = channel_names[int(tri_r[dom_pair])]
            ch_j = channel_names[int(tri_c[dom_pair])]
            archetype_names.append(f"{ch_i}-{ch_j} Delta wPLI (A{k + 1})")
    except Exception as exc:
        logger.warning("Delta wPLI NMF failed (%s); falling back to non-negative PCA.", exc)
        pca = PCA(n_components=n_arch, random_state=seed)
        scores = np.maximum(pca.fit_transform(wpli_matrix), 0.0).astype(np.float32)
        components = np.maximum(pca.components_, 0.0).astype(np.float32)
        for k in range(n_arch):
            dom_pair = int(np.argmax(components[k]))
            ch_i = channel_names[int(tri_r[dom_pair])]
            ch_j = channel_names[int(tri_c[dom_pair])]
            archetype_names.append(f"{ch_i}-{ch_j} Delta PCA (A{k + 1})")

    return {
        "scores": scores,
        "components": components,
        "pair_indices": (tri_r, tri_c),
        "archetype_names": archetype_names,
        "converged": converged,
    }


def compute_cross_patient_features(
    df: pd.DataFrame,
    all_raw_waveforms: Mapping[str, np.ndarray],
    fs: int = 256,
    cfg: SignalConfig | None = None,
    grammar_out_path: str = "universal_sspe_grammar.npz",
    export_grammar: bool = True,
    seed: int = 42,
    streaming_threshold: int = 4000,
) -> pd.DataFrame:
    """
    Compute cross-patient biophysical invariants: canonical Radermecker template similarity,
    Eigenburst PCA, Tort PAC (+ patient-pooled & surrogate z-scores), Numba Sample Entropy,
    pre-burst vigilance ratio, and 171-pair Delta wPLI NMF archetypes.

    Automatically switches to a memory-bounded two-pass chunked streaming implementation
    when `n_bursts > streaming_threshold` so 35,000+ burst cohorts run in `<1.5 GB` RAM.
    """
    cfg = cfg or SignalConfig()
    cz_idx = cfg.standard_10_20.index("Cz")
    target_samples = int(cfg.window_sec * fs)
    n_ch = len(cfg.standard_10_20)

    burst_ids = df["Burst_ID"].drop_duplicates().tolist()
    available_ids = [bid for bid in burst_ids if bid in all_raw_waveforms]

    if len(available_ids) < 5:
        logger.warning("Cross-patient engine skipped: fewer than 5 waveforms available.")
        return df

    bid_to_pat = df.drop_duplicates("Burst_ID").set_index("Burst_ID")["Patient_ID"].to_dict()

    if len(available_ids) <= int(streaming_threshold):
        centered, valid_ids = extract_centered_waveforms(
            all_raw_waveforms,
            available_ids,
            cz_idx=cz_idx,
            target_samples=target_samples,
        )
        if len(valid_ids) < 5:
            logger.warning("Cross-patient engine skipped: fewer than 5 valid centered waveforms.")
            return df

        aligned = align_burst_polarities(centered, cz_idx=cz_idx)
        n_bursts = aligned.shape[0]

        # 1. Canonical Template & Similarity
        canonical_template = np.median(aligned, axis=0).astype(np.float32)
        flat_aligned = aligned.reshape(n_bursts, -1)
        norms = np.linalg.norm(flat_aligned, axis=1, keepdims=True) + 1e-8
        flat_normed = flat_aligned / norms
        canonical_flat = canonical_template.reshape(-1)
        canonical_normed = canonical_flat / (np.linalg.norm(canonical_flat) + 1e-8)
        template_similarities = (flat_normed @ canonical_normed).astype(np.float32)

        # 2. Eigenburst PCA
        n_pcs = min(6, n_bursts - 1)
        pca_wave = PCA(n_components=n_pcs, random_state=seed)
        eigenburst_scores = pca_wave.fit_transform(flat_normed).astype(np.float32)
        explained_var = (pca_wave.explained_variance_ratio_[:4] * 100.0).astype(np.float32)

        # 3. Tort PAC with patient-pooled & time-shift surrogates + Comodulogram + 1/f Aperiodic
        valid_pats = [str(bid_to_pat.get(bid, "UNKNOWN")) for bid in valid_ids]
        cz_only_aligned = aligned[:, cz_idx, :]
        pac_res = compute_tort_pac_with_surrogates(
            aligned,
            patient_ids=valid_pats,
            fs=fs,
            cz_idx=cz_idx,
            seed=seed,
        )
        aperiodic_res = compute_aperiodic_1f_features(cz_only_aligned, fs=fs)
        aperiodic_exponents = aperiodic_res["aperiodic_exponent"]
        beta_excess_db = aperiodic_res["beta_excess_db"]
        comod_res = compute_pac_comodulogram(cz_only_aligned, fs=fs, seed=seed)

        # 4. Anti-aliased Numba Sample Entropy & Pre-Burst Vigilance
        sample_entropies = compute_sample_entropy_numba(cz_only_aligned)
        preburst_vigilance = _compute_preburst_vigilance_batch(aligned, fs=fs)

        # 5. 171-pair Delta wPLI + NMF (persisted alongside canonical grammar so Tab 6 matches CSV A1-A4 4/4)
        wpli_res = compute_delta_wpli_nmf(
            aligned,
            fs=fs,
            n_components=4,
            channel_names=cfg.standard_10_20,
            seed=seed,
        )

        if export_grammar:
            np.savez_compressed(
                grammar_out_path,
                canonical_template=canonical_template,
                eigenbursts=pca_wave.components_.astype(np.float32),
                explained_variance=explained_var,
                pac_phase_freqs=comod_res["pac_phase_freqs"],
                pac_amp_freqs=comod_res["pac_amp_freqs"],
                pac_comodulogram_mi=comod_res["pac_comodulogram_mi"],
                pac_comodulogram_z=comod_res["pac_comodulogram_z"],
                psd_freqs=aperiodic_res["psd_freqs"],
                psd_median_db=aperiodic_res["psd_median_db"],
                psd_aperiodic_db=aperiodic_res["psd_aperiodic_db"],
                psd_aperiodic_exponent=aperiodic_res["psd_aperiodic_exponent"],
                delta_wpli_archetypes=np.asarray(wpli_res["archetype_names"], dtype="<U64"),
                delta_wpli_components=np.asarray(wpli_res["components"], dtype=np.float32),
            )
    else:
        # Memory-bounded two-pass chunked streaming engine for large cohorts (>4,000 bursts)
        logger.info(
            "Cross-patient streaming mode active for %d candidate bursts (threshold=%d).",
            len(available_ids),
            int(streaming_threshold),
        )
        valid_ids: list[str] = []
        cz_centered_list: list[np.ndarray] = []
        for bid in available_ids:
            wave = all_raw_waveforms.get(bid)
            if wave is None:
                continue
            arr = np.asarray(wave, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] != n_ch or arr.shape[1] != target_samples:
                continue
            c_arr = _center_single_waveform(arr, cz_idx=cz_idx, target_samples=target_samples)
            cz_centered_list.append(c_arr[cz_idx].copy())
            valid_ids.append(bid)

        n_bursts = len(valid_ids)
        if n_bursts < 5:
            logger.warning("Cross-patient engine skipped: fewer than 5 valid centered waveforms.")
            return df

        cz_stack = np.stack(cz_centered_list, axis=0).astype(np.float32, copy=False)
        del cz_centered_list

        # Exact 2-pass polarity alignment on Cz traces (280 MB for 35k bursts)
        energies = np.sum(cz_stack ** 2, axis=1)
        ref1 = cz_stack[int(np.argmax(energies))]
        flip1 = np.where((cz_stack @ ref1) < 0.0, -1.0, 1.0).astype(np.float32)
        template_cz = np.median(cz_stack * flip1[:, None], axis=0)
        flip_signs = np.where((cz_stack @ template_cz) < 0.0, -1.0, 1.0).astype(np.float32)
        cz_aligned = (cz_stack * flip_signs[:, None]).astype(np.float32, copy=False)
        del cz_stack

        # Exact Tort PAC + surrogates, 1/f Aperiodic, Comodulogram & Sample Entropy directly on Cz
        valid_pats = [str(bid_to_pat.get(bid, "UNKNOWN")) for bid in valid_ids]
        pac_res = compute_tort_pac_with_surrogates(
            cz_aligned[:, None, :],
            patient_ids=valid_pats,
            fs=fs,
            cz_idx=0,
            seed=seed,
        )
        aperiodic_res = compute_aperiodic_1f_features(cz_aligned, fs=fs)
        aperiodic_exponents = aperiodic_res["aperiodic_exponent"]
        beta_excess_db = aperiodic_res["beta_excess_db"]
        comod_res = compute_pac_comodulogram(cz_aligned, fs=fs, seed=seed)
        sample_entropies = compute_sample_entropy_numba(cz_aligned)
        del cz_aligned

        # Stratified sample across patients (<=4,000 bursts) for Canonical Template & Eigenburst PCA
        rng = np.random.default_rng(seed)
        pat_to_indices: dict[str, list[int]] = {}
        for idx_i, p_id in enumerate(valid_pats):
            pat_to_indices.setdefault(p_id, []).append(idx_i)
        max_pca_fit = min(4000, n_bursts)
        per_pat_cap = max(2, int(np.ceil(max_pca_fit / max(len(pat_to_indices), 1))))
        sample_indices: list[int] = []
        for p_id in sorted(pat_to_indices.keys()):
            idxs = pat_to_indices[p_id]
            if len(idxs) <= per_pat_cap:
                sample_indices.extend(idxs)
            else:
                picked = rng.choice(idxs, size=per_pat_cap, replace=False)
                sample_indices.extend(picked.tolist())
        if len(sample_indices) > max_pca_fit:
            sample_indices = rng.choice(sample_indices, size=max_pca_fit, replace=False).tolist()
        sample_indices.sort()

        sample_waves = np.empty((len(sample_indices), n_ch, target_samples), dtype=np.float32)
        for j, s_idx in enumerate(sample_indices):
            arr = np.asarray(all_raw_waveforms[valid_ids[s_idx]], dtype=np.float32)
            c_arr = _center_single_waveform(arr, cz_idx=cz_idx, target_samples=target_samples)
            sample_waves[j] = c_arr * flip_signs[s_idx]

        canonical_template = np.median(sample_waves, axis=0).astype(np.float32)
        canonical_flat = canonical_template.reshape(-1)
        canonical_normed = (canonical_flat / (np.linalg.norm(canonical_flat) + 1e-8)).astype(np.float32)

        sample_flat = sample_waves.reshape(len(sample_indices), -1)
        sample_norms = np.linalg.norm(sample_flat, axis=1, keepdims=True) + 1e-8
        sample_flat /= sample_norms
        n_pcs = min(6, len(sample_indices) - 1)
        pca_wave = PCA(n_components=n_pcs, random_state=seed)
        pca_wave.fit(sample_flat)
        explained_var = (pca_wave.explained_variance_ratio_[:4] * 100.0).astype(np.float32)
        del sample_waves, sample_flat

        # Pass 2: chunked transform for Template Similarity, Eigenburst PCs, Vigilance, and Delta wPLI
        tri_r, tri_c = np.triu_indices(n_ch, k=1)
        n_pairs = len(tri_r)
        nyq = float(fs) / 2.0
        sos_delta = butter(4, [1.0 / nyq, 4.0 / nyq], btype="band", output="sos")

        template_similarities = np.zeros(n_bursts, dtype=np.float32)
        eigenburst_scores = np.zeros((n_bursts, n_pcs), dtype=np.float32)
        preburst_vigilance = np.zeros(n_bursts, dtype=np.float32)
        wpli_matrix = np.zeros((n_bursts, n_pairs), dtype=np.float32)

        chunk_sz = 256
        for c_start in range(0, n_bursts, chunk_sz):
            c_end = min(c_start + chunk_sz, n_bursts)
            m_len = c_end - c_start
            chunk_waves = np.empty((m_len, n_ch, target_samples), dtype=np.float32)
            for j, g_idx in enumerate(range(c_start, c_end)):
                arr = np.asarray(all_raw_waveforms[valid_ids[g_idx]], dtype=np.float32)
                c_arr = _center_single_waveform(arr, cz_idx=cz_idx, target_samples=target_samples)
                chunk_waves[j] = c_arr * flip_signs[g_idx]

            preburst_vigilance[c_start:c_end] = _compute_preburst_vigilance_batch(chunk_waves, fs=fs)

            flat_c = chunk_waves.reshape(m_len, -1)
            norms_c = np.linalg.norm(flat_c, axis=1, keepdims=True) + 1e-8
            normed_c = flat_c / norms_c
            template_similarities[c_start:c_end] = (normed_c @ canonical_normed).astype(np.float32)
            eigenburst_scores[c_start:c_end] = pca_wave.transform(normed_c).astype(np.float32)
            del normed_c

            try:
                wpli_matrix[c_start:c_end] = _compute_delta_wpli_chunk(chunk_waves, sos_delta, tri_r, tri_c)
            except Exception:
                for j in range(m_len):
                    try:
                        wpli_matrix[c_start + j] = _compute_delta_wpli_chunk(
                            chunk_waves[j : j + 1], sos_delta, tri_r, tri_c
                        )[0]
                    except Exception:
                        pass
            del chunk_waves

        wpli_res = _fit_delta_wpli_nmf_from_matrix(
            wpli_matrix,
            tri_r=tri_r,
            tri_c=tri_c,
            n_components=4,
            channel_names=cfg.standard_10_20,
            seed=seed,
        )
        del wpli_matrix

        if export_grammar:
            np.savez_compressed(
                grammar_out_path,
                canonical_template=canonical_template,
                eigenbursts=pca_wave.components_.astype(np.float32),
                explained_variance=explained_var,
                pac_phase_freqs=comod_res["pac_phase_freqs"],
                pac_amp_freqs=comod_res["pac_amp_freqs"],
                pac_comodulogram_mi=comod_res["pac_comodulogram_mi"],
                pac_comodulogram_z=comod_res["pac_comodulogram_z"],
                psd_freqs=aperiodic_res["psd_freqs"],
                psd_median_db=aperiodic_res["psd_median_db"],
                psd_aperiodic_db=aperiodic_res["psd_aperiodic_db"],
                psd_aperiodic_exponent=aperiodic_res["psd_aperiodic_exponent"],
                delta_wpli_archetypes=np.asarray(wpli_res["archetype_names"], dtype="<U64"),
                delta_wpli_components=np.asarray(wpli_res["components"], dtype=np.float32),
            )

    cross_data: dict[str, Any] = {
        "Burst_ID": valid_ids,
        "Template_Similarity": template_similarities.tolist(),
        "PAC_Modulation_Index": pac_res["per_burst_mi"].tolist(),
        "PAC_Surrogate_Z": pac_res["per_burst_surrogate_z"].tolist(),
        "PAC_Patient_Pooled_MI": [pac_res["patient_pooled_mi"].get(p, 0.0) for p in valid_pats],
        "Aperiodic_1f_Exponent": aperiodic_exponents.tolist(),
        "Beta_Excess_Over_1f_dB": beta_excess_db.tolist(),
        "Sample_Entropy_Cz": sample_entropies.tolist(),
        "PreBurst_Vigilance_Ratio": preburst_vigilance.tolist(),
    }

    for pc_i in range(min(4, n_pcs)):
        cross_data[f"Eigenburst_PC{pc_i + 1}"] = eigenburst_scores[:, pc_i].tolist()

    conn_scores = wpli_res["scores"]
    for k in range(conn_scores.shape[1]):
        cross_data[f"Delta_Connectivity_A{k + 1}"] = conn_scores[:, k].tolist()

    cross_df = pd.DataFrame(cross_data)
    new_cols = [c for c in cross_df.columns if c != "Burst_ID"]
    df_clean = df.drop(columns=[c for c in new_cols if c in df.columns], errors="ignore")
    df_out = df_clean.merge(cross_df, on="Burst_ID", how="left")
    df_out[new_cols] = df_out[new_cols].fillna(0.0)
    df_out.attrs["delta_wpli_archetypes"] = wpli_res["archetype_names"]
    df_out.attrs["delta_wpli_converged"] = wpli_res["converged"]
    return df_out
