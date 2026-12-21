"""Tests for sspe_core.biophysics feature parity and cross-patient commonality engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sspe_core.biophysics import (
    _contiguous_fwhm_samples,
    align_burst_polarities,
    compute_cross_patient_features,
    compute_delta_wpli_nmf,
    compute_sample_entropy_numba,
    compute_tort_pac_with_surrogates,
    extract_centered_waveforms,
    extract_window_features_batch,
    precompute_recording_cwt_summaries,
)
from sspe_core.config import STANDARD_10_20, SignalConfig
from sspe_core.preprocessing import fast_block_max_sieve


def test_extract_window_features_batch_bit_exact_parity(
    synthetic_eeg_19ch: dict[str, object],
    signal_cfg: SignalConfig,
) -> None:
    clean = synthetic_eeg_19ch["clean"]
    assert isinstance(clean, np.ndarray)

    cwt = precompute_recording_cwt_summaries(clean, cfg=signal_cfg)
    starts = fast_block_max_sieve(clean, window_samples=signal_cfg.window_samples, step_samples=signal_cfg.step_samples)
    assert len(starts) >= 4
    picked = starts[:4]

    res_a = extract_window_features_batch(clean, picked, cwt, cfg=signal_cfg, baseline_p2p_uv=20.0)
    res_b = extract_window_features_batch(clean, picked, cwt, cfg=signal_cfg, baseline_p2p_uv=20.0)

    # Single-window calls must be bit-exact with batched extraction
    res_single_2 = extract_window_features_batch(
        clean, [int(picked[2])], cwt, cfg=signal_cfg, baseline_p2p_uv=20.0
    )

    for key in (
        "norm_wins",
        "raw_wins",
        "good_mask",
        "physics_8d",
        "bsi",
        "suppression_ratio_sr",
        "background_index",
        "peak_sample_idx",
        "true_burst_time_sec",
        "burst_peak_to_peak_uv",
    ):
        assert np.array_equal(res_a[key], res_b[key]), f"Non-deterministic output for {key}"
        assert np.array_equal(res_a[key][2:3], res_single_2[key]), f"Batch vs single drift for {key}"

    # Verify spectral entropy (index 3) is strictly normalized in [0, 1]
    spec_entropy = res_a["physics_8d"][:, 3]
    assert np.all(np.isfinite(spec_entropy))
    assert np.all((spec_entropy >= 0.0) & (spec_entropy <= 1.0))

    # Verify Double-Banana homologous BSI is strictly reference-invariant under Average Reference
    clean_ar = clean - np.mean(clean, axis=0, keepdims=True)
    cwt_ar = precompute_recording_cwt_summaries(clean_ar, cfg=signal_cfg)
    res_ar = extract_window_features_batch(clean_ar, picked, cwt_ar, cfg=signal_cfg, baseline_p2p_uv=20.0)
    assert np.allclose(res_a["bsi"], res_ar["bsi"], atol=1e-4)

    # Pure Average-Reference white noise must have BSI near 0 (not algebraic -0.75!)
    rng_n = np.random.default_rng(123)
    w_noise = rng_n.normal(0.0, 30.0, size=(19, signal_cfg.window_samples * 2)).astype(np.float64)
    w_noise -= np.mean(w_noise, axis=0, keepdims=True)
    cwt_n = precompute_recording_cwt_summaries(w_noise, cfg=signal_cfg)
    res_n = extract_window_features_batch(w_noise, [0], cwt_n, cfg=signal_cfg)
    assert abs(float(res_n["bsi"][0])) < 0.15


def test_contiguous_fwhm_ignores_distant_secondary_peaks() -> None:
    # Two separate peaks above half-max separated by a zero valley at sample 100
    env = np.zeros(256, dtype=np.float64)
    env[40:60] = 100.0   # primary peak lobe of width 19 samples (40..59)
    env[180:200] = 80.0  # distant secondary peak (> 50 half-max)

    width = _contiguous_fwhm_samples(env, peak_idx=50)
    assert width == 19
    assert width < 30  # Must NOT return 199 - 40 = 159 span


def test_broken_and_flatline_channel_exclusion_in_sr(
    synthetic_eeg_19ch: dict[str, object],
    signal_cfg: SignalConfig,
) -> None:
    clean = synthetic_eeg_19ch["clean"]
    dirty = synthetic_eeg_19ch["dirty"]
    assert isinstance(clean, np.ndarray)
    assert isinstance(dirty, np.ndarray)

    # Window centered on first burst at t=6.0s -> start = 6*256 - 1024 = 512
    starts = np.array([512], dtype=np.int64)
    cwt_clean = precompute_recording_cwt_summaries(clean, cfg=signal_cfg)
    cwt_dirty = precompute_recording_cwt_summaries(dirty, cfg=signal_cfg)

    # Build an EEG where channels 0..16 match dirty[0..16] and channels 17 (flatline), 18 (broken) are marked bad
    out_dirty = extract_window_features_batch(dirty, starts, cwt_dirty, cfg=signal_cfg)
    good_mask = out_dirty["good_mask"][0]
    assert not bool(good_mask[17])  # flatline 0 uV excluded
    assert not bool(good_mask[18])  # broken >2000 uV excluded
    assert int(np.sum(good_mask)) == 17

    # Normalized windows for bad channels must be zeroed
    assert np.all(out_dirty["norm_wins"][0, 17] == 0.0)
    assert np.all(out_dirty["norm_wins"][0, 18] == 0.0)

    # Compare SR directly against manual calculation on the 17 good channels only
    good_raw = dirty[:17, 512 : 512 + 2048]
    expected_sr = float(np.mean(np.abs(good_raw) < 15.0) * 100.0)
    assert np.isclose(float(out_dirty["suppression_ratio_sr"][0]), expected_sr, atol=1e-4)

    # Compare with clean recording where channels 17 & 18 were replaced by flatline in dirty:
    # flatline channel MUST NOT inflate SR toward 100%
    clean_17_equiv = clean.copy()
    clean_17_equiv[17] = dirty[17]
    clean_17_equiv[18] = dirty[18]
    # Make a purely flatline-only test (18 good channels + 1 flatline) vs 18 good channels replicated
    flat_test = clean.copy()
    flat_test[17, :] = 0.0
    out_flat = extract_window_features_batch(flat_test, starts, cwt_clean, cfg=signal_cfg)
    assert not bool(out_flat["good_mask"][0, 17])
    expected_18 = float(np.mean(np.abs(flat_test[out_flat["good_mask"][0], 512 : 512 + 2048]) < 15.0) * 100.0)
    assert np.isclose(float(out_flat["suppression_ratio_sr"][0]), expected_18, atol=1e-4)


def test_extract_centered_waveforms_edge_padding_no_roll_wrap() -> None:
    rng = np.random.default_rng(7)
    wave = rng.normal(0.0, 0.5, size=(19, 2048)).astype(np.float32)
    cz_idx = STANDARD_10_20.index("Cz")

    # Place Cz peak early at sample 700 (shift = 1024 - 700 = +324 right, edge-pad left)
    wave[:, 700] = 250.0
    wave[:, 0] = 12.5     # distinct left edge value to verify edge-padding
    wave[:, -1] = -99.0   # distinct right edge value that np.roll would wrap to left!

    centered, valid_ids = extract_centered_waveforms({"b1": wave}, ["b1"], cz_idx=cz_idx, target_samples=2048)
    assert valid_ids == ["b1"]
    assert centered.shape == (1, 19, 2048)
    assert int(np.argmax(np.abs(centered[0, cz_idx]))) == 1024
    # Left padded region must equal original left edge (12.5), NOT wrapped right edge (-99.0)
    assert np.allclose(centered[0, :, :324], 12.5)

    # Place Cz peak late at sample 1324 (shift = 1024 - 1324 = -300 left, edge-pad right)
    wave2 = rng.normal(0.0, 0.5, size=(19, 2048)).astype(np.float32)
    wave2[:, 1324] = -260.0
    wave2[:, 0] = 88.0    # distinct left edge that np.roll would wrap to right!
    wave2[:, -1] = -7.25  # distinct right edge

    centered2, _ = extract_centered_waveforms({"b2": wave2}, ["b2"], cz_idx=cz_idx, target_samples=2048)
    assert int(np.argmax(np.abs(centered2[0, cz_idx]))) == 1024
    assert np.allclose(centered2[0, :, 2048 - 300 :], -7.25)


def test_align_burst_polarities_recovers_template_similarity(
    synthetic_radermecker_bursts: dict[str, object],
) -> None:
    waves_dict = synthetic_radermecker_bursts["waveforms_by_id"]
    bids = synthetic_radermecker_bursts["burst_ids"]
    cz_idx = STANDARD_10_20.index("Cz")

    centered, valid_ids = extract_centered_waveforms(waves_dict, bids, cz_idx=cz_idx, target_samples=2048)  # type: ignore[arg-type]
    assert len(valid_ids) == 12

    aligned = align_burst_polarities(centered, cz_idx=cz_idx)
    assert aligned.shape == centered.shape

    # All Cz peaks after alignment should share the same sign at center sample 1024
    center_vals = aligned[:, cz_idx, 1024]
    assert np.all(center_vals > 0) or np.all(center_vals < 0)

    # Canonical template similarity should be high (> 0.90) despite original mixed +/- polarity
    tmpl = np.median(aligned, axis=0)
    tmpl_norm = tmpl.ravel() / (np.linalg.norm(tmpl.ravel()) + 1e-8)
    flat = aligned.reshape(len(aligned), -1)
    sims = (flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)) @ tmpl_norm
    assert float(np.median(sims)) > 0.90


def test_compute_sample_entropy_numba_finite_and_antialiased() -> None:
    rng = np.random.default_rng(99)
    t = np.arange(2048, dtype=np.float64) / 256.0
    # Smooth 2 Hz delta sine wave vs broadband white noise vs high-freq 80 Hz tone (above decimate=8 Nyquist 16 Hz)
    smooth = np.sin(2.0 * np.pi * 2.0 * t)
    noise = rng.normal(0.0, 1.0, size=2048)
    # 2 Hz + strong 80 Hz tone: anti-aliasing filter in decimate(..., 8) attenuates 80 Hz before SampEn
    smooth_plus_hf = smooth + 2.0 * np.sin(2.0 * np.pi * 80.0 * t)
    flat = np.zeros(2048, dtype=np.float64)

    batch = np.stack([smooth, noise, smooth_plus_hf, flat], axis=0)
    sampen = compute_sample_entropy_numba(batch, m=2, r_factor=0.2, decimate_factor=8)

    assert sampen.shape == (4,)
    assert sampen.dtype == np.float32
    assert np.all(np.isfinite(sampen))
    assert sampen[0] < sampen[1]          # smooth sine lower entropy than broadband noise
    assert abs(float(sampen[2]) - float(sampen[0])) < 0.25  # 80 Hz attenuated by anti-aliasing
    assert sampen[3] == 0.0               # flat signal guarded


def test_compute_tort_pac_with_surrogates_and_wpli_nmf(
    synthetic_radermecker_bursts: dict[str, object],
) -> None:
    waves_dict = synthetic_radermecker_bursts["waveforms_by_id"]
    bids = synthetic_radermecker_bursts["burst_ids"]
    pats = synthetic_radermecker_bursts["patient_ids"]
    cz_idx = STANDARD_10_20.index("Cz")

    centered, valid_ids = extract_centered_waveforms(waves_dict, bids, cz_idx=cz_idx, target_samples=2048)  # type: ignore[arg-type]
    aligned = align_burst_polarities(centered, cz_idx=cz_idx)

    pac = compute_tort_pac_with_surrogates(aligned, patient_ids=pats, fs=256, n_surrogates=30, seed=42)  # type: ignore[arg-type]
    assert set(pac.keys()) == {
        "per_burst_mi",
        "per_burst_surrogate_z",
        "patient_pooled_mi",
        "patient_surrogate_z",
    }
    assert pac["per_burst_mi"].shape == (12,)
    assert pac["per_burst_surrogate_z"].shape == (12,)
    assert np.all(np.isfinite(pac["per_burst_mi"]))
    assert np.all(np.isfinite(pac["per_burst_surrogate_z"]))
    assert set(pac["patient_surrogate_z"].keys()) == {"SUB_1", "SUB_2", "SUB_3"}
    assert all(z > 0.0 for z in pac["patient_surrogate_z"].values())

    # Delta wPLI + NMF convergence and dynamic archetype names
    wpli = compute_delta_wpli_nmf(aligned, fs=256, n_components=4, channel_names=STANDARD_10_20, seed=42)
    assert wpli["scores"].shape == (12, 4)
    assert wpli["components"].shape == (4, 171)
    assert wpli["converged"] is True
    assert len(wpli["archetype_names"]) == 4
    assert all("Delta wPLI (A" in name for name in wpli["archetype_names"])

    # End-to-end compute_cross_patient_features populates PAC_Surrogate_Z, Aperiodic 1/f & Template_Similarity
    df_in = pd.DataFrame(
        {
            "Burst_ID": valid_ids,
            "Patient_ID": pats,
        }
    )
    df_out = compute_cross_patient_features(df_in, waves_dict, fs=256, export_grammar=False, seed=42)  # type: ignore[arg-type]
    assert "PAC_Surrogate_Z" in df_out.columns
    assert "PAC_Patient_Pooled_MI" in df_out.columns
    assert "Aperiodic_1f_Exponent" in df_out.columns
    assert "Beta_Excess_Over_1f_dB" in df_out.columns
    assert "Template_Similarity" in df_out.columns
    assert np.all(np.isfinite(df_out["Aperiodic_1f_Exponent"]))
    assert np.all(np.isfinite(df_out["Beta_Excess_Over_1f_dB"]))
    assert float(df_out["Template_Similarity"].median()) > 0.90
    assert df_out.attrs.get("delta_wpli_converged") is True

    # Streaming parity check (streaming_threshold=5 forces chunked path)
    df_stream = compute_cross_patient_features(
        df_in, waves_dict, fs=256, export_grammar=False, seed=42, streaming_threshold=5  # type: ignore[arg-type]
    )
    assert np.allclose(
        df_out["Aperiodic_1f_Exponent"].to_numpy(),
        df_stream["Aperiodic_1f_Exponent"].to_numpy(),
        atol=1e-4,
    )
    assert np.allclose(
        df_out["Beta_Excess_Over_1f_dB"].to_numpy(),
        df_stream["Beta_Excess_Over_1f_dB"].to_numpy(),
        atol=1e-4,
    )
