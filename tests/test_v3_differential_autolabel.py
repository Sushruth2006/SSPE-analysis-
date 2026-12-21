"""Tests for v3 14D biophysics, 4-stage autolabeller, mimic benchmarks, differential verification, and UI/CLI helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import compneuro
import gendash
from sspe_core.autolabel import (
    AutoLabelConfig,
    autolabel_array,
    generate_background_intervals,
)
from sspe_core.biophysics import (
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.config import FEATURE_SCHEMA_14D, SignalConfig
from sspe_core.mimic_benchmarks import (
    build_mimic_suite,
    generate_absence_3hz_eeg,
    generate_artifact_battery_eeg,
    generate_cjd_gpd_eeg,
)
from sspe_core.model import FlattenedTransformer, RadermeckerTransformer
from sspe_core.staging import verify_recording_sspe_differential


def _make_synthetic_radermecker_eeg(
    duration_sec: float = 96.0,
    fs: int = 256,
    ibi_sec: float = 6.0,
    seed: int = 123,
) -> np.ndarray:
    """Create a 19-channel synthetic EEG with stereotypical generalized Radermecker complexes."""
    rng = np.random.default_rng(seed)
    n_ch = 19
    n_samples = int(round(duration_sec * fs))
    t = np.arange(n_samples, dtype=np.float64) / float(fs)

    # Quiet 1/f-weighted EEG background (~7 uV std)
    white = rng.normal(0.0, 1.0, size=(n_ch, n_samples))
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(fs))
    scale = np.where((freqs >= 0.5) & (freqs <= 30.0), 1.0 / np.sqrt(np.maximum(freqs, 0.5)), 0.0)
    bg = np.fft.irfft(np.fft.rfft(white, axis=1) * scale[None, :], n=n_samples, axis=1)
    bg *= 7.0 / max(float(np.std(bg)), 1e-6)
    data = bg.copy()

    # Generalized spatial weights across all 19 channels (central-frontal emphasis, strong posterior too)
    spatial = np.array(
        [
            0.85, 0.85,
            0.90, 0.95, 1.00, 0.95, 0.90,
            0.85, 0.95, 1.00, 0.95, 0.85,
            0.80, 0.88, 0.92, 0.88, 0.80,
            0.75, 0.75,
        ],
        dtype=np.float64,
    )

    burst_times = np.arange(8.0, duration_sec - 8.0, ibi_sec)
    half = int(round(1.0 * fs))
    tau = np.arange(-half, half + 1, dtype=np.float64) / float(fs)
    # Stereotyped biphasic ~1.2 Hz slow Radermecker waveform (~300 uV p2p at Cz)
    complex_wave = 190.0 * (
        np.exp(-0.5 * (tau / 0.18) ** 2) * np.sin(2.0 * np.pi * 1.15 * tau + 0.5)
        + 0.45 * np.exp(-0.5 * ((tau - 0.15) / 0.24) ** 2)
    )

    for bt in burst_times:
        c_idx = int(round(float(bt) * fs))
        s0 = c_idx - half
        s1 = c_idx + half + 1
        if s0 >= 0 and s1 <= n_samples:
            amp_jitter = float(rng.uniform(0.95, 1.05))
            data[:, s0:s1] += amp_jitter * spatial[:, None] * complex_wave[None, :]

    _ = t
    return data.astype(np.float32)


def test_14d_context_extraction_and_4class_flattened_parity() -> None:
    sig_cfg = SignalConfig()
    data_uv = _make_synthetic_radermecker_eeg(duration_sec=72.0, fs=sig_cfg.fs, ibi_sec=6.0, seed=7)

    cwt = precompute_recording_cwt_summaries(data_uv, cfg=sig_cfg)
    ctx = precompute_recording_context_features(data_uv, cfg=sig_cfg)
    assert "macro_16hz" in ctx and "fast_16hz" in ctx and "emg_hf_ratio_16hz" in ctx

    starts = np.array([int((bt - 4.0) * sig_cfg.fs) for bt in (14.0, 20.0, 26.0, 32.0)], dtype=np.int64)
    feats = extract_window_features_batch(
        data_uv,
        starts,
        cwt,
        cfg=sig_cfg,
        context_summaries=ctx,
    )

    assert feats["physics_14d"].shape == (4, 14)
    assert feats["physics_8d"].shape == (4, 8)
    assert np.allclose(feats["physics_14d"][:, :8], feats["physics_8d"], atol=1e-6)
    assert np.all(np.isfinite(feats["physics_14d"]))

    # Verify semantic ranges for new 6 features (indices 8..13)
    idx = {name: i for i, name in enumerate(FEATURE_SCHEMA_14D)}
    assert np.all((feats["physics_14d"][:, idx["spatial_generality"]] >= 0.7))
    assert np.all((feats["physics_14d"][:, idx["emg_hf_ratio"]] >= 0.0) & (feats["physics_14d"][:, idx["emg_hf_ratio"]] <= 1.0))
    assert float(np.mean(feats["physics_14d"][:, idx["macro_periodicity_4_16s"]])) > float(
        np.mean(feats["physics_14d"][:, idx["fast_rhythmicity_05_35hz"]])
    )

    # Feed extracted 14D windows into 4-class RadermeckerTransformer vs FlattenedTransformer
    torch.manual_seed(99)
    model = RadermeckerTransformer(
        num_channels=19,
        d_model=64,
        nhead=4,
        num_layers=3,
        num_clinical_classes=4,
        num_patients=6,
        cond_dim=14,
        norm_mode="zscore",
    )
    model.film_gating.set_physics_stats(torch.from_numpy(feats["physics_14d"]))
    model.eval()
    flat = FlattenedTransformer(model).eval()

    x_t = torch.from_numpy(feats["norm_wins"])
    p_t = torch.from_numpy(feats["physics_14d"])
    with torch.no_grad():
        c_orig, _, l_orig, _ = model(x_t, p_t, alpha=0.0, return_attention=False)
        c_flat, l_flat = flat(x_t, p_t)

    assert c_orig.shape == (4, 4)
    assert torch.allclose(c_orig, c_flat, atol=1e-5, rtol=1e-5)
    assert torch.allclose(l_orig, l_flat, atol=1e-5, rtol=1e-5)


def test_autolabel_array_detects_sspe_rejects_mimics_and_isolates_ambiguous() -> None:
    sig_cfg = SignalConfig()

    # 1. Synthetic Radermecker EEG -> detects SSPE bursts cleanly
    sspe_eeg = _make_synthetic_radermecker_eeg(duration_sec=96.0, fs=sig_cfg.fs, ibi_sec=6.0, seed=55)
    df_sspe, sum_sspe = autolabel_array(sspe_eeg, sig_cfg=sig_cfg)
    assert sum_sspe["n_sspe"] >= 6
    assert (df_sspe["trial_type"] == "SSPE").sum() >= 6

    # Verify AMBIGUOUS_SKIP and BACKGROUND never overlap anywhere
    amb_rows = df_sspe[df_sspe["trial_type"] == "AMBIGUOUS_SKIP"]
    bg_rows = df_sspe[df_sspe["trial_type"] == "BACKGROUND"]
    for _, ar in amb_rows.iterrows():
        a0, a1 = float(ar["onset"]), float(ar["onset"]) + float(ar["duration"])
        for _, br in bg_rows.iterrows():
            b0, b1 = float(br["onset"]), float(br["onset"]) + float(br["duration"])
            assert not (a0 < b1 and a1 > b0)

    # Explicit zero-contamination test on generate_background_intervals with AMBIGUOUS_SKIP
    ctx = precompute_recording_context_features(sspe_eeg, cfg=sig_cfg)
    forbidden = [{"onset": 20.0, "duration": 2.0, "trial_type": "AMBIGUOUS_SKIP"}]
    bg_only = generate_background_intervals(
        duration_sec=60.0,
        context_summaries=ctx,
        forbidden_events=forbidden,
        stage1_bg_candidates=[],
        cfg=AutoLabelConfig(),
    )
    for bg in bg_only:
        b0 = float(bg["onset"])
        b1 = b0 + float(bg["duration"])
        # Must respect bg_clear_margin_sec (3.0s) around [20.0, 22.0] -> [17.0, 25.0]
        assert (b1 <= 17.0 + 1e-6) or (b0 >= 25.0 - 1e-6)

    # 2. CJD 1 Hz GPD, 3 Hz Absence, and Artifact Battery -> zero false SSPE detections
    cjd_eeg, _ = generate_cjd_gpd_eeg(duration_sec=60.0, fs=sig_cfg.fs, seed=201)
    _, sum_cjd = autolabel_array(cjd_eeg, sig_cfg=sig_cfg)
    assert sum_cjd["n_sspe"] == 0

    abs_eeg, _ = generate_absence_3hz_eeg(duration_sec=60.0, fs=sig_cfg.fs, seed=202)
    _, sum_abs = autolabel_array(abs_eeg, sig_cfg=sig_cfg)
    assert sum_abs["n_sspe"] == 0

    art_eeg, _ = generate_artifact_battery_eeg(duration_sec=60.0, fs=sig_cfg.fs, seed=203)
    df_art, sum_art = autolabel_array(art_eeg, sig_cfg=sig_cfg)
    assert sum_art["n_sspe"] == 0
    assert sum_art["n_stage2_art"] >= 2
    assert any(
        tt in set(df_art["trial_type"].astype(str))
        for tt in ("EYE_BLINK", "ELECT_POP", "MOVEMENT_DRIFT", "EMG_MUSCLE")
    )


def test_build_mimic_suite_disjoint_seeds_and_finite_shapes() -> None:
    fs = 256
    dur = 30.0
    train_suite = build_mimic_suite(split="train", fs=fs, duration_sec=dur)
    test_suite = build_mimic_suite(split="test", fs=fs, duration_sec=dur)

    assert len(train_suite) == 6
    assert len(test_suite) == 6

    expected_n = int(round(dur * fs))
    for (tr_name, (tr_arr, tr_df)), (te_name, (te_arr, te_df)) in zip(
        sorted(train_suite.items()), sorted(test_suite.items())
    ):
        assert tr_name.startswith("train_")
        assert te_name.startswith("test_")
        assert tr_arr.shape == (19, expected_n)
        assert te_arr.shape == (19, expected_n)
        assert tr_arr.dtype == np.float32 and te_arr.dtype == np.float32
        assert np.all(np.isfinite(tr_arr)) and np.all(np.isfinite(te_arr))
        assert not np.allclose(tr_arr, te_arr)
        assert {"onset", "duration", "trial_type"}.issubset(tr_df.columns)
        assert {"onset", "duration", "trial_type"}.issubset(te_df.columns)
        assert len(tr_df) > 0 and len(te_df) > 0


def test_verify_recording_sspe_differential_verdicts() -> None:
    rng = np.random.default_rng(17)
    t_ax = np.linspace(-1.0, 1.0, 2048, dtype=np.float32)
    base_wave = np.tile(np.exp(-0.5 * (t_ax / 0.20) ** 2) * np.sin(2.0 * np.pi * 1.1 * t_ax), (19, 1))

    # 1. CONFIRMED_SSPE
    sspe_waves = {f"B_{i}": (base_wave * (1.0 + 0.02 * i)).astype(np.float32) for i in range(5)}
    sspe_rows = [
        {
            "Burst_ID": f"B_{i}",
            "Timestamp_s": 10.0 + i * 6.0,
            "Confidence": 0.92,
            "P_Artifact": 0.03,
            "P_NonSSPE_Neuro": 0.02,
            "Macro_Periodicity_4_16s": 0.78,
            "Fast_Rhythmicity_05_35Hz": 0.05,
        }
        for i in range(5)
    ]
    res_sspe = verify_recording_sspe_differential(
        sspe_rows,
        waveforms_by_id=sspe_waves,
        all_window_probs=np.tile([0.85, 0.03, 0.10, 0.02], (20, 1)),
    )
    assert res_sspe["verdict"] == "CONFIRMED_SSPE"
    assert res_sspe["recording_stereotypy_r"] > 0.85
    assert bool(np.all(res_sspe["keep_burst_mask"])) is True

    # 2. NON_SSPE_EPILEPTIFORM_MIMIC
    mimic_waves = {
        f"M_{i}": rng.normal(0.0, 20.0, size=(19, 2048)).astype(np.float32) for i in range(4)
    }
    mimic_rows = [
        {
            "Burst_ID": f"M_{i}",
            "Timestamp_s": 5.0 + i * 2.0,
            "Confidence": 0.25,
            "P_Artifact": 0.05,
            "P_NonSSPE_Neuro": 0.65,
            "Macro_Periodicity_4_16s": 0.08,
            "Fast_Rhythmicity_05_35Hz": 0.72,
        }
        for i in range(4)
    ]
    res_mimic = verify_recording_sspe_differential(
        mimic_rows,
        waveforms_by_id=mimic_waves,
        all_window_probs=np.tile([0.10, 0.05, 0.15, 0.70], (20, 1)),
    )
    assert res_mimic["verdict"] == "NON_SSPE_EPILEPTIFORM_MIMIC"
    assert bool(np.any(res_mimic["keep_burst_mask"])) is False

    # 3. ARTIFACT_DOMINATED
    art_rows = [
        {
            "Burst_ID": f"A_{i}",
            "Timestamp_s": 10.0 + i * 8.0,
            "Confidence": 0.20,
            "P_Artifact": 0.72,
            "P_NonSSPE_Neuro": 0.03,
            "Macro_Periodicity_4_16s": 0.05,
            "Fast_Rhythmicity_05_35Hz": 0.10,
        }
        for i in range(3)
    ]
    res_art = verify_recording_sspe_differential(
        art_rows,
        all_window_probs=np.tile([0.10, 0.75, 0.12, 0.03], (16, 1)),
    )
    assert res_art["verdict"] == "ARTIFACT_DOMINATED"
    assert bool(np.any(res_art["keep_burst_mask"])) is False

    # 4. NORMAL_OR_NONSPECIFIC
    res_norm = verify_recording_sspe_differential(
        [],
        all_window_probs=np.tile([0.02, 0.05, 0.90, 0.03], (20, 1)),
    )
    assert res_norm["verdict"] == "NORMAL_OR_NONSPECIFIC"
    assert len(res_norm["keep_burst_mask"]) == 0


def test_compneuro_resume_checkpoint_roundtrip(tmp_path: Path) -> None:
    meta_dir = str(tmp_path / "_patient_meta")
    rows = [
        {"Burst_ID": "SUB_1_12.500", "Patient_ID": "SUB_1", "Confidence": 0.91},
        {"Burst_ID": "SUB_1_18.750", "Patient_ID": "SUB_1", "Confidence": 0.87},
    ]
    latents = {
        "SUB_1_12.500": np.ones(64, dtype=np.float32) * 0.5,
        "SUB_1_18.750": np.ones(64, dtype=np.float32) * -0.25,
    }

    compneuro._save_recording_checkpoint(
        meta_dir=meta_dir,
        recording_id="SUB_1",
        edf_path="data/test/SUB_1.edf",
        weights_basename="sspe_transformer_v3.pth",
        pat_rows=rows,
        pat_latents=latents,
    )

    loaded = compneuro._load_recording_checkpoint(
        meta_dir=meta_dir,
        recording_id="SUB_1",
        weights_basename="sspe_transformer_v3.pth",
    )
    assert loaded is not None
    loaded_rows, loaded_latents = loaded
    assert loaded_rows == rows
    assert set(loaded_latents.keys()) == {"SUB_1_12.500", "SUB_1_18.750"}
    assert np.allclose(loaded_latents["SUB_1_12.500"], latents["SUB_1_12.500"])

    # Mismatched weights must invalidate cached checkpoint
    assert (
        compneuro._load_recording_checkpoint(
            meta_dir=meta_dir,
            recording_id="SUB_1",
            weights_basename="sspe_transformer_v2.pth",
        )
        is None
    )

    # Empty recording (0 bursts) round-trips without needing a latents NPZ
    compneuro._save_recording_checkpoint(
        meta_dir=meta_dir,
        recording_id="CTRL_01",
        edf_path="data/test/CTRL_01.edf",
        weights_basename="sspe_transformer_v3.pth",
        pat_rows=[],
        pat_latents={},
    )
    loaded_empty = compneuro._load_recording_checkpoint(
        meta_dir=meta_dir,
        recording_id="CTRL_01",
        weights_basename="sspe_transformer_v3.pth",
    )
    assert loaded_empty == ([], {})


def test_gendash_scaling_helpers() -> None:
    # _robust_bounds: empty / NaN fallback & outlier resistance + hard clamping
    assert gendash._robust_bounds([], hard_min=0.0, hard_max=100.0) == [0.0, 100.0]
    assert gendash._robust_bounds([np.nan, np.inf], hard_min=-5.0, hard_max=5.0) == [-5.0, 5.0]

    vals = np.concatenate([np.linspace(10.0, 20.0, 100), [10000.0]])
    lo, hi = gendash._robust_bounds(vals, lo_q=0.01, hi_q=0.99, hard_min=0.0, hard_max=100.0)
    assert 0.0 <= lo < 10.5
    assert 19.5 < hi <= 100.0  # outlier 10000.0 does not blow up upper bound beyond clamp

    # _scaled_marker_size: empty, constant, NaNs, strict clamping in [out_min, out_max]
    assert gendash._scaled_marker_size([]).size == 0
    const_sizes = gendash._scaled_marker_size([5.0, 5.0, 5.0], out_min=2.0, out_max=18.0)
    assert np.allclose(const_sizes, 10.0)

    mixed = np.array([np.nan, 1.0, 5.0, 10.0, 5000.0], dtype=np.float64)
    sizes = gendash._scaled_marker_size(mixed, lo_q=0.05, hi_q=0.95, out_min=2.0, out_max=18.0)
    assert sizes.shape == (5,)
    assert np.all(np.isfinite(sizes))
    assert float(np.min(sizes)) >= 2.0
    assert float(np.max(sizes)) <= 18.0
    assert sizes[3] >= sizes[2] >= sizes[1]
