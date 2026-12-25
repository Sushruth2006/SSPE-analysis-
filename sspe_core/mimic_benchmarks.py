"""Biophysical 19-channel 256 Hz EEG mimic and artifact benchmark generators.

All generators return `(data_uv, events)` where:
- `data_uv`: `np.ndarray` of shape `(19, N)`, `float32`, in microvolts (µV) ordered by
  `sspe_core.config.STANDARD_10_20`.
- `events`: `list[dict[str, Any]]` with BIDS-compatible keys `onset`, `duration`, `trial_type`.

`build_mimic_suite` provides disjoint `train` and `test` suites with non-overlapping seeds
and randomized physiological parameters for out-of-distribution specificity benchmarking.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from sspe_core.config import STANDARD_10_20


_N_CH = len(STANDARD_10_20)
_CH_IDX: dict[str, int] = {name: i for i, name in enumerate(STANDARD_10_20)}

_LEFT_IDX = (_CH_IDX["Fp1"], _CH_IDX["F7"], _CH_IDX["F3"], _CH_IDX["T3"], _CH_IDX["C3"], _CH_IDX["T5"], _CH_IDX["P3"], _CH_IDX["O1"])
_RIGHT_IDX = (_CH_IDX["Fp2"], _CH_IDX["F8"], _CH_IDX["F4"], _CH_IDX["T4"], _CH_IDX["C4"], _CH_IDX["T6"], _CH_IDX["P4"], _CH_IDX["O2"])
_FRONTAL_IDX = (_CH_IDX["Fp1"], _CH_IDX["Fp2"], _CH_IDX["F7"], _CH_IDX["F3"], _CH_IDX["Fz"], _CH_IDX["F4"], _CH_IDX["F8"])
_POSTERIOR_IDX = (_CH_IDX["T5"], _CH_IDX["P3"], _CH_IDX["Pz"], _CH_IDX["P4"], _CH_IDX["T6"], _CH_IDX["O1"], _CH_IDX["O2"])

# Approximate anterior-to-posterior coordinate in [-1 (occipital), +1 (prefrontal)]
_AP_COORD = np.array(
    [
        1.00, 1.00,                     # Fp1, Fp2
        0.55, 0.55, 0.55, 0.55, 0.55,   # F7, F3, Fz, F4, F8
        0.00, 0.00, 0.00, 0.00, 0.00,   # T3, C3, Cz, C4, T4
        -0.55, -0.55, -0.55, -0.55, -0.55,  # T5, P3, Pz, P4, T6
        -1.00, -1.00,                   # O1, O2
    ],
    dtype=np.float64,
)


def _pink_eeg_background(
    rng: np.random.Generator,
    n_channels: int,
    n_samples: int,
    fs: int,
    rms_uv: float = 10.0,
    alpha_uv: float = 5.0,
) -> np.ndarray:
    """Generate spatially correlated 1/f EEG background plus weak posterior alpha."""
    white = rng.normal(0.0, 1.0, size=(n_channels, n_samples))
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(fs))
    scale = np.ones_like(freqs)
    nonzero = freqs > 0.5
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
    scale[~nonzero] = 0.0

    # Mix common latent 1/f rhythm + independent channel 1/f noise
    common_white = rng.normal(0.0, 1.0, size=(1, n_samples))
    common_pink = np.fft.irfft(np.fft.rfft(common_white, axis=1) * scale[None, :], n=n_samples, axis=1)
    indep_pink = np.fft.irfft(np.fft.rfft(white, axis=1) * scale[None, :], n=n_samples, axis=1)

    sig = 0.35 * common_pink + 0.90 * indep_pink
    cur_rms = float(np.std(sig))
    if cur_rms > 1e-8:
        sig *= rms_uv / cur_rms

    if alpha_uv > 0.0 and n_samples > fs:
        t = np.arange(n_samples, dtype=np.float64) / float(fs)
        alpha_freq = float(rng.uniform(8.8, 11.2))
        mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * float(rng.uniform(0.15, 0.4)) * t + float(rng.uniform(0, 2 * np.pi)))
        alpha_wave = alpha_uv * mod * np.sin(2.0 * np.pi * alpha_freq * t + float(rng.uniform(0, 2 * np.pi)))
        post_weight = np.clip(0.5 * (1.0 - _AP_COORD), 0.1, 1.0)[:, None]
        sig += post_weight * alpha_wave[None, :]

    return sig


def _bandpass(sig: np.ndarray, fs: int, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """Zero-phase SOS Butterworth bandpass filter along the last axis (stable across high fs)."""
    nyq = 0.5 * float(fs)
    lo_n = max(lo / nyq, 1e-4)
    hi_n = min(hi / nyq, 0.98)
    if lo_n >= hi_n or sig.shape[-1] < 24:
        return sig
    sos = butter(order, [lo_n, hi_n], btype="band", output="sos")
    return sosfiltfilt(sos, sig, axis=-1)


def _add_waveform(
    target: np.ndarray,
    waveform: np.ndarray,
    center_idx: int,
) -> None:
    """Add `(C, K)` waveform centered at `center_idx` onto `(C, N)` target safely."""
    n_samples = target.shape[1]
    k_len = waveform.shape[1]
    half = k_len // 2
    start = center_idx - half
    end = start + k_len

    src_start = max(0, -start)
    dst_start = max(0, start)
    dst_end = min(n_samples, end)
    src_end = src_start + (dst_end - dst_start)
    if dst_end > dst_start:
        target[:, dst_start:dst_end] += waveform[:, src_start:src_end]


def _append_background_gaps(
    events: list[dict[str, Any]],
    duration_sec: float,
    min_gap_sec: float = 2.0,
    bg_label: str = "BACKGROUND",
) -> list[dict[str, Any]]:
    """Fill uncovered gaps >= `min_gap_sec` with `bg_label` and return sorted events."""
    sorted_ev = sorted(events, key=lambda e: float(e["onset"]))
    merged: list[tuple[float, float]] = []
    for ev in sorted_ev:
        s = max(0.0, float(ev["onset"]))
        e = min(duration_sec, s + max(0.0, float(ev["duration"])))
        if e <= s:
            continue
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    gaps: list[dict[str, Any]] = []
    cursor = 0.0
    for s, e in merged:
        if s - cursor >= min_gap_sec:
            gaps.append(
                {
                    "onset": round(cursor, 4),
                    "duration": round(s - cursor, 4),
                    "trial_type": bg_label,
                }
            )
        cursor = max(cursor, e)

    if duration_sec - cursor >= min_gap_sec:
        gaps.append(
            {
                "onset": round(cursor, 4),
                "duration": round(duration_sec - cursor, 4),
                "trial_type": bg_label,
            }
        )

    out = list(sorted_ev) + gaps
    out.sort(key=lambda e: float(e["onset"]))
    return out


def generate_cjd_gpd_eeg(
    duration_sec: float = 120.0,
    fs: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Generate CJD 0.8-1.4 Hz generalized periodic sharp-wave complexes (PSWCs/GPDs),
    120-320 uV peak-to-peak, 200-400 ms complex width, biphasic/triphasic morphology.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))
    data = _pink_eeg_background(rng, _N_CH, n_samples, fs, rms_uv=9.0, alpha_uv=1.5)

    gpd_freq = float(rng.uniform(0.85, 1.35))
    mean_period = 1.0 / gpd_freq
    triphasic_mix = bool(rng.integers(0, 2))
    polarity = float(rng.choice([-1.0, 1.0]))

    # Diffuse generalized spatial profile with mild fronto-central predominance
    spatial = (0.85 + 0.20 * np.cos(0.9 * _AP_COORD)) * rng.uniform(0.90, 1.10, size=_N_CH)

    # Allow 1-2 brief pauses or full periodic run; place complexes cleanly inside [1.0, duration-1.0]
    events: list[dict[str, Any]] = []
    t_cur = float(rng.uniform(0.8, 1.6))
    run_start = t_cur
    last_t = t_cur

    while t_cur < duration_sec - 0.8:
        width_sec = float(rng.uniform(0.20, 0.40))
        amp_p2p = float(rng.uniform(125.0, 315.0))
        sigma = width_sec / 3.2
        k_half = int(round(0.45 * fs))
        tau = np.arange(-k_half, k_half + 1, dtype=np.float64) / float(fs)

        if triphasic_mix:
            # Triphasic sharp complex (second derivative of Gaussian / Ricker-like + slight asymmetry)
            u = tau / max(sigma, 1e-4)
            shape = (1.0 - 2.0 * (u ** 2)) * np.exp(-(u ** 2)) - 0.35 * u * np.exp(-0.7 * (u ** 2))
        else:
            # Biphasic sharp-and-slow wave (first derivative of Gaussian)
            u = tau / max(sigma, 1e-4)
            shape = -u * np.exp(-0.5 * (u ** 2))

        ptp = float(np.max(shape) - np.min(shape))
        if ptp > 1e-8:
            shape = shape * (amp_p2p / ptp) * polarity

        # Tiny physiological inter-channel jitter (0-10 ms)
        wave = np.empty((_N_CH, shape.size), dtype=np.float64)
        for ch in range(_N_CH):
            shift_samps = float(rng.uniform(-0.005, 0.005) * fs)
            shifted = np.interp(
                np.arange(shape.size, dtype=np.float64) - shift_samps,
                np.arange(shape.size, dtype=np.float64),
                shape,
                left=0.0,
                right=0.0,
            )
            wave[ch] = spatial[ch] * shifted

        _add_waveform(data, wave, int(round(t_cur * fs)))
        ev_onset = max(0.0, t_cur - 0.5 * width_sec)
        ev_dur = min(width_sec, duration_sec - ev_onset)
        if ev_dur > 0.05:
            events.append(
                {
                    "onset": round(ev_onset, 4),
                    "duration": round(ev_dur, 4),
                    "trial_type": "CJD_GPD",
                }
            )
        last_t = t_cur
        t_cur += mean_period * float(rng.uniform(0.92, 1.08))

    if last_t > run_start:
        events = _append_background_gaps(events, duration_sec, min_gap_sec=1.5)
    return data.astype(np.float32), events


def generate_absence_3hz_eeg(
    duration_sec: float = 120.0,
    fs: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Generate 2.8-3.5 Hz generalized rhythmic spike-and-wave trains (8-15 s duration,
    200-450 uV, frontocentral maximum) separated by normal background EEG.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))
    data = _pink_eeg_background(rng, _N_CH, n_samples, fs, rms_uv=11.0, alpha_uv=7.0)

    # Frontocentral spatial gradient (Fp1/Fp2/F3/Fz/F4/C3/Cz/C4 max)
    spatial = np.where(_AP_COORD >= 0.0, 0.85 + 0.30 * _AP_COORD, 0.45 + 0.15 * (1.0 + _AP_COORD))
    spatial[_CH_IDX["Fz"]] = 1.15
    spatial[_CH_IDX["Cz"]] = 1.05
    spatial *= rng.uniform(0.93, 1.07, size=_N_CH)

    events: list[dict[str, Any]] = []
    # Schedule 2-4 trains of 8-15 s separated by background
    n_trains = max(1, min(4, int(duration_sec // 30.0)))
    slot_len = duration_sec / float(n_trains)

    for k in range(n_trains):
        train_dur = float(rng.uniform(8.0, min(15.0, max(8.5, slot_len - 6.0))))
        max_start = max(1.5, (k + 1) * slot_len - train_dur - 1.5)
        min_start = max(1.5, k * slot_len + 1.5)
        if min_start >= max_start:
            continue
        onset = float(rng.uniform(min_start, max_start))
        s0 = int(round(onset * fs))
        n_tr = min(int(round(train_dur * fs)), n_samples - s0)
        if n_tr <= fs:
            continue

        t_tr = np.arange(n_tr, dtype=np.float64) / float(fs)
        f_start = float(rng.uniform(3.05, 3.50))
        f_end = float(rng.uniform(2.80, min(3.10, f_start)))
        # Smooth frequency chirp across the absence train
        inst_freq = f_start + (f_end - f_start) * (t_tr / max(train_dur, 1e-6))
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(fs)

        # Spike-and-wave morphology per 2*pi cycle: sharp negative spike at phi~0.25*pi + broad slow wave
        phi_mod = np.mod(phase, 2.0 * np.pi)
        spike = -1.35 * np.exp(-0.5 * ((phi_mod - 0.55) / 0.16) ** 2)
        slow_wave = 0.95 * np.sin(phi_mod - 0.65) + 0.25 * np.sin(2.0 * (phi_mod - 0.65))
        raw_cycle = spike + slow_wave

        # Taper edges over 0.4 s
        taper_n = min(int(0.4 * fs), n_tr // 4)
        env = np.ones(n_tr, dtype=np.float64)
        if taper_n > 0:
            env[:taper_n] = np.linspace(0.0, 1.0, taper_n)
            env[-taper_n:] = np.linspace(1.0, 0.0, taper_n)

        amp_p2p = float(rng.uniform(210.0, 440.0))
        cur_ptp = float(np.max(raw_cycle) - np.min(raw_cycle))
        train_sig = raw_cycle * (amp_p2p / max(cur_ptp, 1e-8)) * env

        data[:, s0 : s0 + n_tr] += spatial[:, None] * train_sig[None, :]
        events.append(
            {
                "onset": round(onset, 4),
                "duration": round(float(n_tr) / float(fs), 4),
                "trial_type": "ABSENCE_3HZ",
            }
        )

    events = _append_background_gaps(events, duration_sec, min_gap_sec=2.0)
    return data.astype(np.float32), events


def generate_focal_epilepsy_lpd_eeg(
    duration_sec: float = 120.0,
    fs: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Generate focal epilepsy recording with:
    1) Asymmetric Lateralized Periodic Discharges (LPDs) on one randomly chosen hemisphere,
    2) Brief interictal focal spikes (40-150 ms), and
    3) An evolving rhythmic theta/alpha focal seizure (15-30 s).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))
    data = _pink_eeg_background(rng, _N_CH, n_samples, fs, rms_uv=11.0, alpha_uv=6.0)

    hemi = str(rng.choice(["left", "right"]))
    ipsi_idx = _LEFT_IDX if hemi == "left" else _RIGHT_IDX
    contra_idx = _RIGHT_IDX if hemi == "left" else _LEFT_IDX

    # Strong ipsilateral temporal-central-frontal focus, weak volume conduction to midline/contra
    spatial = np.zeros(_N_CH, dtype=np.float64)
    for idx in ipsi_idx:
        spatial[idx] = float(rng.uniform(0.75, 1.10))
    # Peak at temporal/central focus
    focus_ch = _CH_IDX["T3"] if hemi == "left" else _CH_IDX["T4"]
    spatial[focus_ch] = 1.25
    for idx in contra_idx:
        spatial[idx] = float(rng.uniform(0.08, 0.22))
    for mid in (_CH_IDX["Fz"], _CH_IDX["Cz"], _CH_IDX["Pz"]):
        spatial[mid] = float(rng.uniform(0.28, 0.45))

    events: list[dict[str, Any]] = []

    # 1. LPD run in first third (e.g., 4s .. 36s)
    lpd_start = 4.0
    lpd_end = min(36.0, duration_sec * 0.35)
    lpd_freq = float(rng.uniform(0.8, 1.4))
    t_cur = lpd_start
    while t_cur < lpd_end - 0.5:
        width_s = float(rng.uniform(0.15, 0.30))
        amp_uv = float(rng.uniform(130.0, 260.0))
        half = int(round(0.35 * fs))
        tau = np.arange(-half, half + 1, dtype=np.float64) / float(fs)
        u = tau / max(width_s / 3.0, 1e-4)
        lpd_wave = (-1.1 * np.exp(-0.5 * (u / 0.55) ** 2) + 0.55 * np.exp(-0.5 * ((u - 1.1) / 0.9) ** 2))
        lpd_wave *= amp_uv / max(float(np.max(lpd_wave) - np.min(lpd_wave)), 1e-8)
        _add_waveform(data, spatial[:, None] * lpd_wave[None, :], int(round(t_cur * fs)))
        events.append(
            {
                "onset": round(max(0.0, t_cur - 0.5 * width_s), 4),
                "duration": round(width_s, 4),
                "trial_type": f"FOCAL_LPD_{hemi.upper()}",
            }
        )
        t_cur += (1.0 / lpd_freq) * float(rng.uniform(0.90, 1.10))

    # 2. Brief interictal focal spikes (40-150 ms) in middle background zone
    spike_zone_start = lpd_end + 3.0
    spike_zone_end = max(spike_zone_start + 5.0, duration_sec * 0.62)
    n_spikes = max(4, int((spike_zone_end - spike_zone_start) // 4.5))
    spike_times = np.sort(rng.uniform(spike_zone_start, spike_zone_end - 1.0, size=n_spikes))
    for st in spike_times:
        spk_dur = float(rng.uniform(0.04, 0.14))
        amp_uv = float(rng.uniform(140.0, 290.0))
        half = int(round(0.20 * fs))
        tau = np.arange(-half, half + 1, dtype=np.float64) / float(fs)
        sigma_s = max(spk_dur / 2.5, 0.012)
        spk = -np.exp(-0.5 * (tau / sigma_s) ** 2) + 0.40 * np.exp(-0.5 * ((tau - 2.2 * sigma_s) / (1.8 * sigma_s)) ** 2)
        spk *= amp_uv / max(float(np.max(spk) - np.min(spk)), 1e-8)
        _add_waveform(data, spatial[:, None] * spk[None, :], int(round(float(st) * fs)))
        events.append(
            {
                "onset": round(max(0.0, float(st) - 0.5 * spk_dur), 4),
                "duration": round(spk_dur, 4),
                "trial_type": f"INTERICTAL_IED_SPIKE_{hemi.upper()}",
            }
        )

    # 3. Evolving rhythmic theta/alpha focal seizure (15-30 s) in final segment
    sz_dur = float(rng.uniform(15.0, min(30.0, max(16.0, duration_sec * 0.28))))
    sz_onset = max(spike_zone_end + 2.0, duration_sec - sz_dur - 4.0)
    if sz_onset + sz_dur < duration_sec - 0.5:
        s0 = int(round(sz_onset * fs))
        n_sz = int(round(sz_dur * fs))
        t_sz = np.arange(n_sz, dtype=np.float64) / float(fs)
        prog = t_sz / max(sz_dur, 1e-6)
        # Recruiting alpha (10-12 Hz) evolving into high-amplitude rhythmic theta (4.5-6 Hz)
        f_hi = float(rng.uniform(9.5, 12.0))
        f_lo = float(rng.uniform(4.5, 6.5))
        inst_f = f_hi + (f_lo - f_hi) * prog
        phase = 2.0 * np.pi * np.cumsum(inst_f) / float(fs)
        # Amplitude builds up cleanly then terminates abruptly
        amp_env = (0.30 + 0.70 * np.sin(0.5 * np.pi * np.clip(prog / 0.75, 0.0, 1.0)))
        taper = min(int(0.5 * fs), n_sz // 6)
        if taper > 0:
            amp_env[:taper] *= np.linspace(0.0, 1.0, taper)
            amp_env[-taper:] *= np.linspace(1.0, 0.0, taper)

        sz_amp = float(rng.uniform(150.0, 260.0))
        sz_core = 0.5 * sz_amp * amp_env * (np.sin(phase) + 0.35 * np.sin(2.0 * phase + 0.4))
        data[:, s0 : s0 + n_sz] += spatial[:, None] * sz_core[None, :]
        events.append(
            {
                "onset": round(sz_onset, 4),
                "duration": round(sz_dur, 4),
                "trial_type": f"FOCAL_SEIZURE_{hemi.upper()}",
            }
        )

    events = _append_background_gaps(events, duration_sec, min_gap_sec=2.0)
    return data.astype(np.float32), events


def generate_triphasic_metabolic_eeg(
    duration_sec: float = 120.0,
    fs: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Generate hepatic/metabolic encephalopathy 1.5-2.5 Hz frontal-dominant triphasic waves
    with characteristic anterior-to-posterior phase lag (50-120 ms).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))
    # Diffuse theta-delta encephalopathy slowing background
    data = _pink_eeg_background(rng, _N_CH, n_samples, fs, rms_uv=16.0, alpha_uv=1.0)
    t_full = np.arange(n_samples, dtype=np.float64) / float(fs)
    slow_bg = 18.0 * np.sin(2.0 * np.pi * float(rng.uniform(3.5, 5.5)) * t_full + float(rng.uniform(0, 6.28)))
    data += (0.6 + 0.3 * np.abs(_AP_COORD))[:, None] * slow_bg[None, :]

    # Frontal-dominant amplitude weight
    frontal_weight = np.clip(0.65 + 0.45 * _AP_COORD, 0.25, 1.20)
    frontal_weight[_CH_IDX["Fp1"]] = 1.15
    frontal_weight[_CH_IDX["Fp2"]] = 1.15
    frontal_weight[_CH_IDX["Fz"]] = 1.10

    # Anterior-to-posterior lag: 0 ms at prefrontal (+1) -> total_lag_sec (50-120 ms) at occipital (-1)
    total_lag_sec = float(rng.uniform(0.050, 0.120))
    ch_lags_sec = 0.5 * (1.0 - _AP_COORD) * total_lag_sec

    events: list[dict[str, Any]] = []
    # 3-5 runs of 8-18s triphasic wave trains
    n_runs = max(2, min(5, int(duration_sec // 25.0)))
    slot = duration_sec / float(n_runs)

    for k in range(n_runs):
        run_dur = float(rng.uniform(8.0, min(18.0, max(9.0, slot - 4.0))))
        lo_s = k * slot + 1.2
        hi_s = (k + 1) * slot - run_dur - 1.2
        if lo_s >= hi_s:
            continue
        run_onset = float(rng.uniform(lo_s, hi_s))
        freq_tw = float(rng.uniform(1.5, 2.5))
        period = 1.0 / freq_tw
        amp_uv = float(rng.uniform(120.0, 240.0))

        t_cur = run_onset + 0.3
        while t_cur < run_onset + run_dur - 0.3:
            half = int(round(0.35 * fs))
            tau = np.arange(-half, half + 1, dtype=np.float64) / float(fs)
            # Classic triphasic morphology: small negative -> large positive blunt -> slower negative
            w = (
                -0.35 * np.exp(-0.5 * ((tau + 0.08) / 0.032) ** 2)
                + 1.00 * np.exp(-0.5 * (tau / 0.055) ** 2)
                - 0.55 * np.exp(-0.5 * ((tau - 0.12) / 0.075) ** 2)
            )
            w *= amp_uv / max(float(np.max(w) - np.min(w)), 1e-8)

            wave = np.empty((_N_CH, w.size), dtype=np.float64)
            for ch in range(_N_CH):
                lag_samp = ch_lags_sec[ch] * float(fs)
                shifted = np.interp(
                    np.arange(w.size, dtype=np.float64) - lag_samp,
                    np.arange(w.size, dtype=np.float64),
                    w,
                    left=0.0,
                    right=0.0,
                )
                wave[ch] = frontal_weight[ch] * shifted
            _add_waveform(data, wave, int(round(t_cur * fs)))
            t_cur += period * float(rng.uniform(0.90, 1.10))

        events.append(
            {
                "onset": round(run_onset, 4),
                "duration": round(run_dur, 4),
                "trial_type": "TRIPHASIC_METABOLIC",
            }
        )

    events = _append_background_gaps(events, duration_sec, min_gap_sec=2.0)
    return data.astype(np.float32), events


def generate_burst_suppression_eeg(
    duration_sec: float = 120.0,
    fs: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Generate post-anoxic burst-suppression pattern: polymorphic multi-frequency bursts
    (80-250 uV) separated by flat < 10 uV suppression intervals.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))
    # Very low-amplitude flat suppression baseline (< 10 uV everywhere)
    data = rng.normal(0.0, 1.4, size=(_N_CH, n_samples)).astype(np.float64)
    data = np.clip(data, -7.5, 7.5)

    events: list[dict[str, Any]] = []
    t_cur = float(rng.uniform(2.5, 5.0))

    while t_cur < duration_sec - 4.0:
        burst_dur = float(rng.uniform(1.5, 4.2))
        supp_dur = float(rng.uniform(4.0, 9.5))
        s0 = int(round(t_cur * fs))
        n_b = min(int(round(burst_dur * fs)), n_samples - s0)
        if n_b <= fs // 2:
            break

        # Polymorphic burst: mixed delta + theta + alpha + fast spikes with smooth onset/offset
        raw_noise = rng.normal(0.0, 1.0, size=(_N_CH, n_b))
        common_noise = rng.normal(0.0, 1.0, size=(1, n_b))
        mixed = 0.55 * common_noise + 0.65 * raw_noise
        poly = (
            1.2 * _bandpass(mixed, fs, 1.0, 4.0)
            + 0.9 * _bandpass(mixed, fs, 4.0, 12.0)
            + 0.5 * _bandpass(mixed, fs, 12.0, 25.0)
        )
        taper_n = min(int(0.25 * fs), n_b // 3)
        env = np.ones(n_b, dtype=np.float64)
        if taper_n > 0:
            env[:taper_n] = np.linspace(0.0, 1.0, taper_n)
            env[-taper_n:] = np.linspace(1.0, 0.0, taper_n)
        poly *= env[None, :]

        target_ptp = float(rng.uniform(90.0, 240.0))
        cur_ptp = float(np.max(poly) - np.min(poly))
        if cur_ptp > 1e-8:
            poly *= target_ptp / cur_ptp

        data[:, s0 : s0 + n_b] += poly
        events.append(
            {
                "onset": round(t_cur, 4),
                "duration": round(float(n_b) / float(fs), 4),
                "trial_type": "BURST_SUPPRESSION_BURST",
            }
        )
        t_cur += burst_dur + supp_dur

    events = _append_background_gaps(events, duration_sec, min_gap_sec=1.5, bg_label="SUPPRESSION_BACKGROUND")
    return data.astype(np.float32), events


def generate_artifact_battery_eeg(
    duration_sec: float = 120.0,
    fs: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Generate physiological artifact battery over normal background EEG:
    - Frontal EOG eye blinks (Fp1/Fp2 > 3x posterior)
    - 30-70 Hz EMG biting/swallowing bursts
    - Single-channel electrode pops (> 6x median across channels)
    - Gross slow movement drift
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))
    data = _pink_eeg_background(rng, _N_CH, n_samples, fs, rms_uv=10.0, alpha_uv=6.0)

    events: list[dict[str, Any]] = []
    # Partition recording cleanly into 4 non-overlapping artifact zones
    z_len = duration_sec / 4.0

    # 1) Frontal EOG eye blinks (Fp1/Fp2 > 3x posterior)
    blink_spatial = np.clip(0.5 * (_AP_COORD + 0.2), 0.04, 1.0)
    blink_spatial[_CH_IDX["Fp1"]] = 1.0
    blink_spatial[_CH_IDX["Fp2"]] = 1.0
    for idx_ch in _POSTERIOR_IDX:
        blink_spatial[idx_ch] = 0.08  # Fp1/Fp2 is 12.5x posterior (>3x guaranteed)

    n_blinks = max(3, int(z_len // 5.0))
    blink_times = np.sort(rng.uniform(1.5, z_len - 1.5, size=n_blinks))
    for bt in blink_times:
        dur = float(rng.uniform(0.25, 0.45))
        amp = float(rng.uniform(180.0, 340.0))
        half = int(round(0.4 * fs))
        tau = np.arange(-half, half + 1, dtype=np.float64) / float(fs)
        sigma = dur / 2.6
        blink_wave = amp * (np.exp(-0.5 * (tau / sigma) ** 2) - 0.15 * np.exp(-0.5 * ((tau - 1.8 * sigma) / sigma) ** 2))
        _add_waveform(data, blink_spatial[:, None] * blink_wave[None, :], int(round(float(bt) * fs)))
        events.append(
            {
                "onset": round(max(0.0, float(bt) - 0.5 * dur), 4),
                "duration": round(dur, 4),
                "trial_type": "EYE_BLINK_ARTIFACT",
            }
        )

    # 2) 30-70 Hz EMG biting/swallowing bursts (temporal + frontalis emphasis)
    emg_spatial = np.full(_N_CH, 0.25, dtype=np.float64)
    for ch_name in ("Fp1", "Fp2", "F7", "F8", "T3", "T4"):
        emg_spatial[_CH_IDX[ch_name]] = 1.0
    for k in range(3):
        emg_dur = float(rng.uniform(1.2, 2.8))
        emg_on = z_len + 1.5 + k * ((z_len - 3.0) / 3.0)
        if emg_on + emg_dur < 2.0 * z_len - 0.5:
            s0 = int(round(emg_on * fs))
            n_e = int(round(emg_dur * fs))
            raw_emg = rng.normal(0.0, 1.0, size=(_N_CH, n_e))
            hf_emg = _bandpass(raw_emg, fs, 30.0, min(70.0, 0.48 * fs - 1.0))
            taper = min(int(0.15 * fs), n_e // 4)
            env = np.ones(n_e, dtype=np.float64)
            if taper > 0:
                env[:taper] = np.linspace(0.0, 1.0, taper)
                env[-taper:] = np.linspace(1.0, 0.0, taper)
            emg_rms = float(rng.uniform(45.0, 95.0))
            cur_rms = float(np.std(hf_emg))
            if cur_rms > 1e-8:
                hf_emg *= emg_rms / cur_rms
            data[:, s0 : s0 + n_e] += emg_spatial[:, None] * hf_emg * env[None, :]
            events.append(
                {
                    "onset": round(emg_on, 4),
                    "duration": round(emg_dur, 4),
                    "trial_type": "EMG_ARTIFACT",
                }
            )

    # 3) Single-channel electrode pops (> 6x median across channels)
    pop_times = np.sort(rng.uniform(2.0 * z_len + 1.5, 3.0 * z_len - 1.5, size=4))
    for pt in pop_times:
        ch_pop = int(rng.integers(0, _N_CH))
        pop_dur = float(rng.uniform(0.25, 0.55))
        pop_amp = float(rng.uniform(320.0, 580.0)) * float(rng.choice([-1.0, 1.0]))
        half = int(round(0.45 * fs))
        tau = np.arange(-half, half + 1, dtype=np.float64) / float(fs)
        # Sharp step onset at tau=0 followed by exponential electrode recovery
        pop_wave = np.where(tau >= 0.0, pop_amp * np.exp(-tau / max(pop_dur * 0.4, 0.05)), 0.0)
        single_ch = np.zeros((_N_CH, pop_wave.size), dtype=np.float64)
        single_ch[ch_pop] = pop_wave
        _add_waveform(data, single_ch, int(round(float(pt) * fs)))
        events.append(
            {
                "onset": round(float(pt), 4),
                "duration": round(pop_dur, 4),
                "trial_type": "ELECTRODE_POP_ARTIFACT",
            }
        )

    # 4) Gross slow movement drift (< 0.8 Hz, large multi-channel sway)
    for k in range(2):
        mv_dur = float(rng.uniform(2.5, 4.5))
        mv_on = 3.0 * z_len + 1.5 + k * ((z_len - 3.0) / 2.0)
        if mv_on + mv_dur < duration_sec - 0.5:
            s0 = int(round(mv_on * fs))
            n_m = int(round(mv_dur * fs))
            t_m = np.arange(n_m, dtype=np.float64) / float(fs)
            freq_mv = float(rng.uniform(0.35, 0.75))
            ch_weights = rng.uniform(0.5, 1.2, size=_N_CH) * rng.choice([-1.0, 1.0], size=_N_CH)
            drift_amp = float(rng.uniform(180.0, 360.0))
            taper = min(int(0.5 * fs), n_m // 4)
            env = np.sin(np.pi * np.arange(n_m) / max(n_m - 1, 1))
            if taper > 0:
                env = np.minimum(1.0, env * 1.4)
            drift = drift_amp * env * np.sin(2.0 * np.pi * freq_mv * t_m + float(rng.uniform(0, 6.28)))
            data[:, s0 : s0 + n_m] += ch_weights[:, None] * drift[None, :]
            events.append(
                {
                    "onset": round(mv_on, 4),
                    "duration": round(mv_dur, 4),
                    "trial_type": "MOVEMENT_ARTIFACT",
                }
            )

    events = _append_background_gaps(events, duration_sec, min_gap_sec=2.0)
    return data.astype(np.float32), events


def build_mimic_suite(
    split: str = "test",
    fs: int = 256,
    seed_offset: int = 1000,
    duration_sec: float = 120.0,
) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """
    Build the full 6-phenotype synthetic mimic & artifact suite with guaranteed disjoint
    seeds between `split="train"` and `split="test"`.

    Returns `{name: (data_uv, events_df)}` where `events_df` has BIDS columns
    `["onset", "duration", "trial_type"]`.
    """
    split_norm = split.strip().lower()
    if split_norm == "train":
        split_base = 0
    elif split_norm == "test":
        split_base = 100_000
    else:
        raise ValueError(f"Unsupported split '{split}'. Expected 'train' or 'test'.")

    generators = [
        ("cjd_gpd", generate_cjd_gpd_eeg),
        ("absence_3hz", generate_absence_3hz_eeg),
        ("focal_epilepsy_lpd", generate_focal_epilepsy_lpd_eeg),
        ("triphasic_metabolic", generate_triphasic_metabolic_eeg),
        ("burst_suppression", generate_burst_suppression_eeg),
        ("artifact_battery", generate_artifact_battery_eeg),
    ]

    suite: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    for idx, (name, fn) in enumerate(generators):
        seed = int(split_base + int(seed_offset) + idx * 97)
        data_uv, events = fn(duration_sec=duration_sec, fs=fs, seed=seed)
        events_df = pd.DataFrame(events, columns=["onset", "duration", "trial_type"])
        suite[f"{split_norm}_{name}"] = (data_uv, events_df)

    return suite
