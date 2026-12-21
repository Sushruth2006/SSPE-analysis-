"""Shared pytest fixtures for synthetic 19-channel 256 Hz EEG, Radermecker bursts, and BIDS TSVs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sspe_core.config import STANDARD_10_20, SignalConfig


def make_synthetic_radermecker_burst(
    n_channels: int = 19,
    n_samples: int = 2048,
    fs: int = 256,
    center_sample: int = 1024,
    amplitude_uv: float = 280.0,
    polarity: float = 1.0,
    beta_mod_uv: float = 25.0,
    noise_uv: float = 3.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a synthetic 19-channel 256 Hz Radermecker complex (2 Hz triphasic slow wave
    with coupled 18 Hz beta burst at the positive/negative slow-wave peak).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    t0 = float(center_sample) / float(fs)

    # Gaussian-windowed 2 Hz delta wave + 18 Hz beta riders coupled to delta phase
    env = np.exp(-0.5 * ((t - t0) / 0.25) ** 2)
    delta_wave = np.cos(2.0 * np.pi * 2.0 * (t - t0))
    beta_carrier = np.sin(2.0 * np.pi * 18.0 * (t - t0))
    # Modulate beta amplitude strongly at positive peaks of delta_wave for genuine PAC
    pac_gate = np.clip(0.5 * (1.0 + delta_wave), 0.0, 1.0) ** 2

    core_sig = polarity * amplitude_uv * 0.5 * env * delta_wave + beta_mod_uv * env * pac_gate * beta_carrier

    # Bilateral spatial weights strongest centrally (Cz, C3, C4, Fz, Pz)
    spatial = np.linspace(0.65, 1.0, n_channels, dtype=np.float64)
    cz_idx = STANDARD_10_20.index("Cz")
    spatial[cz_idx] = 1.15
    spatial[STANDARD_10_20.index("C3")] = 1.0
    spatial[STANDARD_10_20.index("C4")] = 1.0

    # Slight inter-channel phase lag for realistic non-zero wPLI
    waves = np.empty((n_channels, n_samples), dtype=np.float32)
    for ch in range(n_channels):
        lag_samples = (ch % 5) - 2
        shifted_core = np.interp(
            np.arange(n_samples) - lag_samples,
            np.arange(n_samples),
            core_sig,
            left=core_sig[0],
            right=core_sig[-1],
        )
        noise = rng.normal(0.0, noise_uv, size=n_samples)
        waves[ch] = (spatial[ch] * shifted_core + noise).astype(np.float32)

    return waves


@pytest.fixture(scope="session")
def signal_cfg() -> SignalConfig:
    """Default SignalConfig fixture (19-ch, 256 Hz, 2048-sample / 8s window)."""
    return SignalConfig()


@pytest.fixture
def synthetic_eeg_19ch() -> dict[str, object]:
    """
    40-second (10,240 samples @ 256 Hz) synthetic 19-channel continuous EEG with:
    - Low-amplitude alpha/theta background (~6 uV RMS)
    - 4 embedded Radermecker bursts of alternating +/- polarity at 6s, 14s, 22s, 30s
    - Separate copy with 1 broken channel (>2000 uV) and 1 flatline channel (0 uV)
    """
    rng = np.random.default_rng(123)
    fs = 256
    duration_sec = 40
    n_samples = fs * duration_sec
    n_channels = 19
    t = np.arange(n_samples, dtype=np.float64) / float(fs)

    # Low-amplitude background EEG (not flatline, <15 uV suppressed inter-burst)
    clean = rng.normal(0.0, 2.5, size=(n_channels, n_samples)).astype(np.float32)
    alpha = 4.0 * np.sin(2.0 * np.pi * 10.0 * t)[None, :]
    clean += alpha.astype(np.float32)

    burst_centers_sec = [6.0, 14.0, 22.0, 30.0]
    polarities = [1.0, -1.0, 1.0, -1.0]
    for idx, (center_s, pol) in enumerate(zip(burst_centers_sec, polarities)):
        burst = make_synthetic_radermecker_burst(
            n_channels=n_channels,
            n_samples=2048,
            fs=fs,
            center_sample=1024,
            amplitude_uv=320.0,
            polarity=pol,
            beta_mod_uv=30.0,
            noise_uv=2.0,
            seed=100 + idx,
        )
        start = int(center_s * fs) - 1024
        clean[:, start : start + 2048] += burst

    dirty = clean.copy()
    # Channel 17 (O1): flatline 0 uV
    dirty[17, :] = 0.0
    # Channel 18 (O2): broken over-voltage > 2000 uV
    dirty[18, :] = 3500.0 * np.sin(2.0 * np.pi * 3.0 * t).astype(np.float32)
    dirty[18, 500] = 4200.0

    return {
        "clean": clean,
        "dirty": dirty,
        "fs": fs,
        "burst_centers_sec": burst_centers_sec,
        "polarities": polarities,
        "flatline_ch_idx": 17,
        "broken_ch_idx": 18,
    }


@pytest.fixture
def synthetic_radermecker_bursts() -> dict[str, object]:
    """
    Batch of 12 synthetic 19-ch 2048-sample Radermecker bursts across 3 patients
    with mixed positive/negative polarities and off-center peak offsets.
    """
    bursts: dict[str, np.ndarray] = {}
    patient_ids: list[str] = []
    burst_ids: list[str] = []

    offsets = [-180, -90, 0, 110, 210, -140, 60, -40, 150, -200, 80, 30]
    polarities = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]

    for i, (off, pol) in enumerate(zip(offsets, polarities)):
        pat = f"SUB_{(i // 4) + 1}"
        bid = f"{pat}_{10.0 + i * 7.5:.3f}"
        wave = make_synthetic_radermecker_burst(
            n_channels=19,
            n_samples=2048,
            fs=256,
            center_sample=1024 + off,
            amplitude_uv=260.0 + 15.0 * (i % 3),
            polarity=pol,
            beta_mod_uv=28.0,
            noise_uv=2.5,
            seed=200 + i,
        )
        bursts[bid] = wave
        burst_ids.append(bid)
        patient_ids.append(pat)

    return {
        "waveforms_by_id": bursts,
        "burst_ids": burst_ids,
        "patient_ids": patient_ids,
        "polarities": polarities,
        "offsets": offsets,
    }


@pytest.fixture
def mixed_case_bids_tsv(tmp_path: Path) -> Path:
    """Create a mixed-case BIDS *_events.tsv covering SSPE, Artifacts, and Background."""
    tsv_path = tmp_path / "SUB_TEST_events.tsv"
    lines = [
        "onset\tduration\ttrial_type",
        "2.0\t1.5\tSSPE",
        "10.0\t2.0\tBackground",
        "18.0\t3.0\tBACKGROUND",
        "26.0\t1.2\tBODY MOVEMENT",
        "32.0\t0.8\tELECT. ARTIFACT",
        "40.0\t1.0\tEye Blink",
        "48.0\t1.6\tRadermecker",
    ]
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tsv_path
