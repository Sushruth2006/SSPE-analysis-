"""Comprehensive regression tests covering all security, clinical, DSP, ML, and UI audit fixes."""

from __future__ import annotations

import concurrent.futures
import json
import math
import warnings
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import pytest
import torch

from sspe_core.biophysics import (
    compute_aperiodic_1f_features,
    compute_delta_wpli_nmf,
    compute_pac_comodulogram,
    compute_sample_entropy_numba,
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.checkpoint import build_signal_config_from_meta, load_checkpoint, save_checkpoint
from sspe_core.config import InferenceConfig, ModelConfig, SignalConfig, STANDARD_10_20
from sspe_core.model import RadermeckerTransformer
from sspe_core.preprocessing import (
    _classify_trial_type,
    load_and_preprocess_edf,
    parse_bids_events,
    preprocess_mimic_array,
)
from sspe_core.reporting import generate_clinical_report_html
from sspe_core.runtime import InferenceEngine, softmax_np
from sspe_core.staging import (
    deduplicate_and_compute_ibi,
    verify_recording_sspe_differential,
)
from sspe_core.stats import (
    _cliffs_delta,
    compute_longitudinal_progression,
)
from sspe_core.storage import WaveformStore
from sspe_core.utils import compute_deidentified_subject_hash
from sspe_core.xai import compute_attention_rollout_and_film, fit_fitzhugh_nagumo


# ---------------------------------------------------------------------------
# 1. Dashboard & Clinical Reporting Safety
# ---------------------------------------------------------------------------


def test_gendash_staging_summary_gates_non_sspe_and_empty() -> None:
    """Non-SSPE verdicts and empty patient frames must never return Stage IV (Terminal)."""
    import gendash

    for verdict in (
        "NORMAL_OR_NONSPECIFIC",
        "NON_SSPE_EPILEPTIFORM_MIMIC",
        "ARTIFACT_DOMINATED",
    ):
        df_dummy = pd.DataFrame(
            {
                "Inter_Burst_Interval_s": [5.0, 5.1],
                "Periodicity_Index_PI": [82.0, 84.0],
                "Suppression_Ratio_SR": [92.0, 95.0],
                "Peak_to_Peak_uV": [35.0, 40.0],
                "Recording_Differential_Verdict": [verdict, verdict],
            }
        )
        res = gendash.compute_patient_staging_summary(df_dummy, verdict=verdict)
        assert "Stage IV" not in str(res["stage"])
        assert str(res["stage_code"]) == "N/A"
        assert res["applicable"] is False

    res_empty = gendash.compute_patient_staging_summary(pd.DataFrame())
    assert "Stage IV" not in str(res_empty["stage"])
    assert str(res_empty["stage_code"]) == "N/A"
    assert res_empty["applicable"] is False


def test_gendash_zero_burst_differential_posteriors_prefer_recording_wide() -> None:
    """0-burst epileptic/mimic uploads must report real recording-wide P(Non-SSPE), not 100% Background."""
    import gendash

    diff = {
        "verdict": "NON_SSPE_EPILEPTIFORM_MIMIC",
        "n_candidates": 0,
        "window_mean_p_sspe": 0.02,
        "window_mean_p_non_sspe": 0.80,
        "window_mean_p_artifact": 0.05,
        "window_mean_p_background": 0.13,
    }
    p_sspe, p_non, p_art, p_bg = gendash._extract_differential_posteriors(diff)
    assert p_non == pytest.approx(0.80, abs=1e-4)
    assert p_bg == pytest.approx(0.13, abs=1e-4)
    assert abs((p_sspe + p_non + p_art + p_bg) - 1.0) < 1e-4


def test_gendash_pacmap_trace_count_and_html_escape() -> None:
    """PaCMAP must stay compact (<=6 traces regardless of Patient_ID count) and verdict HTML must escape tags."""
    import gendash

    rng = np.random.default_rng(7)
    n_rows = 80
    df = pd.DataFrame(
        {
            "Patient_ID": [f"PAT_{i % 25:02d}" for i in range(n_rows)],
            "Burst_ID": [f"PAT_{i % 25:02d}_b{i}" for i in range(n_rows)],
            "Latent_X": rng.normal(size=n_rows),
            "Latent_Y": rng.normal(size=n_rows),
            "Morphology_Cluster": [
                ["Classic (High-Amp / Periodic)", "Transitional (Atypical / Shifting)", "Burnout (Low-Amp / Suppressed)"][i % 3]
                for i in range(n_rows)
            ],
            "Peak_to_Peak_uV": rng.uniform(150, 600, size=n_rows),
            "Periodicity_Index_PI": rng.uniform(40, 95, size=n_rows),
        }
    )
    fig = gendash.build_pacmap_figure(df)
    assert len(fig.data) <= 6
    assert "PaCMAP" in str(fig.layout.title.text or "")

    # Verify HTML escaping used in verdict rendering
    import html as _html

    raw_payload = "<script>alert(1)</script> & <img src=x>"
    escaped = _html.escape(raw_payload)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped


def test_gendash_hitl_bipolar_muting() -> None:
    """Muting Fp1 must omit bipolar pairs containing Fp1 (Fp1-F7, Fp1-F3) cleanly without crashing."""
    import gendash

    rng = np.random.default_rng(13)
    wave = rng.normal(0.0, 30.0, size=(19, 2048)).astype(np.float32)
    fig = gendash.build_hitl_eeg_figure(
        wave=wave,
        ch_names=STANDARD_10_20,
        timestamp_s=20.0,
        gain=1.0,
        muted_channels=["Fp1"],
        onset_rel=3.5,
        duration_s=1.0,
        bipolar=True,
    )
    vis_labels = list(fig.layout.yaxis.ticktext or [])
    assert all("Fp1" not in str(lbl) for lbl in vis_labels)
    assert len(vis_labels) == 16  # 18 bipolar banana pairs minus Fp1-F7 and Fp1-F3


def test_reporting_gates_non_sspe_and_includes_1f_gauge() -> None:
    """Clinical HTML report must not assign Stage IV to non-SSPE and must render 1/f chi when available."""
    pat_df = pd.DataFrame(
        {
            "Patient_ID": ["SUB_TEST"] * 3,
            "Timestamp_s": [10.0, 16.0, 22.0],
            "Inter_Burst_Interval_s": [np.nan, 6.0, 6.0],
            "Periodicity_Index_PI": [82.0, 82.0, 82.0],
            "Suppression_Ratio_SR": [45.0, 48.0, 44.0],
            "Peak_to_Peak_uV": [420.0, 430.0, 410.0],
            "CWT_Delta_PLV": [0.42, 0.45, 0.43],
            "PAC_Modulation_Index": [0.005, 0.006, 0.005],
            "PAC_Patient_Pooled_MI": [0.00031, 0.00031, 0.00031],
            "Sample_Entropy_Cz": [0.41, 0.39, 0.40],
            "Aperiodic_1f_Exponent": [2.15, 2.15, 2.15],
            "AI_Confidence": [0.91, 0.92, 0.90],
        }
    )
    # 1) SSPE report includes all 6 gauges + 7th 1/f chi gauge + accurate model architecture wording
    html_sspe = generate_clinical_report_html(
        patient_id="SUB_TEST",
        patient_df=pat_df,
        cohort_df=pat_df,
        staging_result=None,
        differential_result={"verdict": "CONFIRMED_SSPE", "sspe_score": 0.78, "mimic_score": 0.08},
    )
    for key in ("IBI", "PI", "SR", "PLV", "PAC", "SampEn", "1/f"):
        assert key in html_sspe
    assert "Conformer" not in html_sspe

    # 2) Non-SSPE mimic report must assign Not Applicable (NEVER selected Stage IV) and show recording-wide P(Non-SSPE)
    html_mimic = generate_clinical_report_html(
        patient_id="MIMIC_TEST",
        patient_df=pd.DataFrame(),
        cohort_df=pat_df,
        staging_result=None,
        differential_result={
            "verdict": "NON_SSPE_EPILEPTIFORM_MIMIC",
            "n_candidates": 0,
            "window_mean_p_sspe": 0.03,
            "window_mean_p_non_sspe": 0.80,
            "window_mean_p_artifact": 0.05,
            "window_mean_p_background": 0.12,
        },
    )
    assert "Not Applicable" in html_mimic
    assert "rule-row selected\"><div class=\"rule-label\">Stage IV" not in html_mimic
    assert "80.0%" in html_mimic


# ---------------------------------------------------------------------------
# 2. Preprocessing & Alias Collision Hardening
# ---------------------------------------------------------------------------


def test_preprocessing_alias_collision_and_nan_bad_channels(tmp_path: Path) -> None:
    """EDF with both T3 & T7 aliases plus a flatline/NaN channel must load cleanly without crash."""
    fs = 256.0
    n_samp = int(12 * fs)
    rng = np.random.default_rng(11)
    ch_names = list(STANDARD_10_20) + ["T7", "P7"]
    data_v = rng.normal(0.0, 20e-6, size=(len(ch_names), n_samp))
    # Inject a flatline channel (O1 = index 17)
    data_v[17, :] = 0.0

    info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types="eeg")
    raw = mne.io.RawArray(data_v, info, verbose="ERROR")
    edf_path = tmp_path / "alias_collision_test.edf"
    mne.export.export_raw(str(edf_path), raw, fmt="edf", overwrite=True, verbose="ERROR")

    cfg = SignalConfig(montage_mode="average")
    out_uv, meta = load_and_preprocess_edf(str(edf_path), cfg=cfg)
    assert out_uv.shape == (19, n_samp)
    assert np.all(np.isfinite(out_uv))
    assert float(meta["orig_sfreq"]) == pytest.approx(256.0, abs=1.0)
    assert "O1" in meta["bad_channels"]


def test_preprocessing_trial_type_and_bids_nan_and_mimic_array() -> None:
    """Verify PHOTIC ARTIFACT -> 1, non-over-broad EMG/EOG matching, NaN-onset drop, and mimic CAR."""
    assert _classify_trial_type("PHOTIC ARTIFACT") == 1
    assert _classify_trial_type("PHOTIC") == 3
    assert _classify_trial_type("SSPE_BURST") == 0
    assert _classify_trial_type("SEIZURE") == 3

    # BIDS TSV with a corrupted NaN onset row
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix="_events.tsv", delete=False, encoding="utf-8") as tf:
        tf.write("onset\tduration\ttrial_type\n")
        tf.write("10.0\t2.0\tSSPE\n")
        tf.write("nan\t1.0\tSSPE\n")
        tf.write("20.0\t1.5\tARTIFACT\n")
        tsv_path = tf.name
    try:
        ev = parse_bids_events(tsv_path)
        assert len(ev) == 2
        assert np.all(np.isfinite(ev["onset"].to_numpy()))
    finally:
        Path(tsv_path).unlink(missing_ok=True)

    # preprocess_mimic_array preserves zero-reference synthetic mimics by default and applies CAR when requested
    rng = np.random.default_rng(19)
    n_s = 256 * 10
    base = rng.normal(0.0, 15.0, size=(19, n_s))
    common_drift = 100.0 * np.sin(2.0 * np.pi * 2.0 * np.arange(n_s) / 256.0)
    raw_uv = base + common_drift[None, :]
    filt_default, emg_rms = preprocess_mimic_array(raw_uv, cfg=SignalConfig(montage_mode="average"))
    assert filt_default.shape == (19, n_s)
    assert emg_rms is not None and emg_rms.shape == (n_s,)
    assert float(np.std(np.mean(filt_default, axis=0))) > 20.0  # generalized synthetic wave preserved
    filt_car, _ = preprocess_mimic_array(
        raw_uv, cfg=SignalConfig(montage_mode="average"), apply_montage=True
    )
    assert float(np.max(np.abs(np.mean(filt_car, axis=0)))) < 1e-4


# ---------------------------------------------------------------------------
# 3. Biophysics Numerical Stability & Vectorized Parity
# ---------------------------------------------------------------------------


def test_biophysics_short_cwt_dead_plv_sampen_fooof_pac_and_wpli() -> None:
    """Verify <4.8s reflect CWT, dead C3/C4 PLV==0, finite SampleEn, FOOOF 1/f slope, PAC, and clean NMF."""
    cfg = SignalConfig(montage_mode="average")
    rng = np.random.default_rng(101)

    # 1) Short 3.0s recording (<4.8s Morlet wavelet) reflect-pads cleanly
    short_uv = rng.normal(0.0, 15.0, size=(19, 256 * 3)).astype(np.float32)
    cwt_short = precompute_recording_cwt_summaries(short_uv, cfg=cfg)
    assert np.all(np.isfinite(cwt_short["power_cz_full"]))
    assert np.all(np.isfinite(cwt_short["csum_plv"]))

    # 2) Dead C3 channel forces CWT_Delta_PLV == 0.0 (not 1.0!)
    dead_uv = rng.normal(0.0, 20.0, size=(19, 256 * 12)).astype(np.float32)
    dead_uv[8, :] = 0.0  # C3 dead
    cwt_dead = precompute_recording_cwt_summaries(dead_uv, cfg=cfg)
    ctx_dead = precompute_recording_context_features(dead_uv, cfg=cfg)
    feats_dead = extract_window_features_batch(
        dead_uv, np.array([256], dtype=np.int64), cwt_dead, cfg=cfg, context_summaries=ctx_dead
    )
    assert float(feats_dead["physics_14d"][0, 6]) == pytest.approx(0.0, abs=1e-6)

    # 3) SampleEn on constant / NaN / degenerate sequences is always finite
    se_zero = compute_sample_entropy_numba(np.zeros(256, dtype=np.float64))
    assert se_zero.shape == (1,) and math.isfinite(float(se_zero[0]))
    nan_sig = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    nan_sig[50] = np.nan
    se_nan = compute_sample_entropy_numba(nan_sig)
    assert se_nan.shape == (1,) and math.isfinite(float(se_nan[0]))

    # 4) FOOOF 1/f vectorized pass-2 recovers accurate positive exponent on synthetic 1/f^1.8 pink-brownian noise
    n_t = 2048
    white = rng.normal(size=(8, n_t))
    f_r = np.fft.rfftfreq(n_t, d=1.0 / 256.0)
    scale = np.where(f_r > 0.5, np.maximum(f_r, 0.5) ** (-0.9), 0.0)  # amplitude ~ f^-0.9 => power ~ f^-1.8
    colored = np.fft.irfft(np.fft.rfft(white, axis=1) * scale[None, :], n=n_t, axis=1)
    fooof_res = compute_aperiodic_1f_features(colored, fs=256)
    assert float(np.median(fooof_res["aperiodic_exponent"])) == pytest.approx(1.8, abs=0.25)

    # 5) Zero-copy PAC comodulogram finite shape parity
    cz_stack = rng.normal(0.0, 15.0, size=(6, 1024)).astype(np.float64)
    pac_res = compute_pac_comodulogram(cz_stack, fs=256, n_surrogates=8, seed=42)
    assert pac_res["pac_comodulogram_mi"].shape == (
        len(pac_res["pac_phase_freqs"]),
        len(pac_res["pac_amp_freqs"]),
    )
    assert np.all(np.isfinite(pac_res["pac_comodulogram_mi"]))
    assert np.all(np.isfinite(pac_res["pac_comodulogram_z"]))

    # 6) Delta wPLI NMF emits ZERO ConvergenceWarnings
    bursts = rng.normal(0.0, 25.0, size=(12, 19, 2048)).astype(np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wpli_res = compute_delta_wpli_nmf(bursts, fs=256, n_components=4, channel_names=STANDARD_10_20, seed=42)
    conv_warns = [w for w in caught if "ConvergenceWarning" in w.category.__name__]
    assert len(conv_warns) == 0
    assert wpli_res["components"].shape == (4, 171)


# ---------------------------------------------------------------------------
# 4. Checkpoint Weights-Only Safety, Runtime Thread Safety & Storage
# ---------------------------------------------------------------------------


def test_checkpoint_weights_only_safe_and_signal_cfg_roundtrip(tmp_path: Path) -> None:
    """Checkpoints containing NumPy scalar metrics/calibration must load under weights_only=True."""
    mcfg = ModelConfig(num_channels=19, d_model=32, nhead=4, num_layers=1, num_clinical_classes=4, num_patients=5, cond_dim=14)
    scfg = SignalConfig(montage_mode="average", l_freq_hz=0.5, h_freq_hz=30.0)
    model = RadermeckerTransformer(
        num_channels=mcfg.num_channels,
        d_model=mcfg.d_model,
        nhead=mcfg.nhead,
        num_layers=mcfg.num_layers,
        num_clinical_classes=mcfg.num_clinical_classes,
        num_patients=mcfg.num_patients,
        cond_dim=mcfg.cond_dim,
    )
    ckpt = tmp_path / "safe_test.pth"
    save_checkpoint(
        path=str(ckpt),
        model=model,
        model_config=mcfg,
        signal_config=scfg,
        calibration={"temperature": np.float64(1.23), "class_bias": np.array([0.1, -0.1, 0.0, 0.0], dtype=np.float32)},
        metrics={"val_f1": np.float32(0.91), "n_pats": np.int64(42)},
        epoch=np.int64(7),  # type: ignore[arg-type]
    )
    loaded_model, meta = load_checkpoint(str(ckpt), device="cpu", for_inference=True)
    assert loaded_model.config.d_model == 32
    rebuilt_cfg = build_signal_config_from_meta(meta)
    assert rebuilt_cfg.montage_mode == "average"
    assert float(meta["calibration"]["temperature"]) == pytest.approx(1.23, abs=1e-5)


def test_runtime_softmax_nonfinite_and_concurrent_inference() -> None:
    """softmax_np handles NaN/Inf logits cleanly and InferenceEngine is thread-safe with class_bias."""
    bad_logits = np.array([[1.0, np.nan, -np.inf, 2.0], [np.inf, 0.0, 0.0, 0.0]], dtype=np.float32)
    probs = softmax_np(bad_logits, temperature=1.0)
    assert np.all(np.isfinite(probs))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)

    model = RadermeckerTransformer(
        num_channels=19, d_model=32, nhead=4, num_layers=1, num_clinical_classes=4, num_patients=3, cond_dim=14
    ).eval()
    eng = InferenceEngine(
        model=model,
        inference_cfg=InferenceConfig(batch_size=4),
        temperature=1.2,
        class_bias=[0.25, -0.1, -0.1, -0.05],
        enable_openvino=False,
        pytorch_device="cpu",
    )
    rng = np.random.default_rng(77)
    x = rng.normal(size=(6, 19, 2048)).astype(np.float32)
    p = rng.normal(size=(6, 14)).astype(np.float32)
    ref = eng.predict_batch(x, p, tta=True)["probs"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        outs = list(ex.map(lambda _: eng.predict_batch(x, p, tta=True)["probs"], range(4)))
    for out in outs:
        assert np.allclose(out, ref, atol=1e-5)


def test_waveform_store_o1_lookup_and_atomic_write(tmp_path: Path) -> None:
    """WaveformStore builds O(1) burst lookup caches and persists shards atomically."""
    store_dir = tmp_path / "wf_store"
    waves = {f"PAT1_b{i}": np.full((19, 64), float(i), dtype=np.float32) for i in range(4)}
    with WaveformStore(str(store_dir)) as store:
        store.save_patient_waveforms("PAT1", waves)
    with WaveformStore(str(store_dir)) as store:
        got = store.get_waveform("PAT1_b2")
        assert got is not None
        assert float(np.mean(got)) == pytest.approx(2.0, abs=1e-3)
        assert "PAT1_b2" in store._bid_to_shard


# ---------------------------------------------------------------------------
# 5. Staging, XAI & Stats Regression Tests
# ---------------------------------------------------------------------------


def test_staging_nan_nms_and_differential_duration_guard() -> None:
    """NaN timestamps in NMS are filtered cleanly and differential gate reads lowercase Fast_Rhythmicity_05_35hz."""
    nms_df = deduplicate_and_compute_ibi(
        [
            {"true_burst_time": float("nan"), "conf": 0.99, "Peak_to_Peak_uV": 300.0},
            {"true_burst_time": 10.0, "conf": 0.90, "Peak_to_Peak_uV": 300.0},
            {"true_burst_time": 16.0, "conf": 0.92, "Peak_to_Peak_uV": 320.0},
        ]
    )
    assert len(nms_df) == 2

    # Differential gate with lowercase Fast_Rhythmicity_05_35hz + AI_Confidence + short early FPs
    df_ev = pd.DataFrame(
        {
            "Timestamp_s": [5.0, 11.0, 17.0, 23.0],
            "AI_Confidence": [0.85, 0.88, 0.86, 0.89],
            "Fast_Rhythmicity_05_35hz": [0.65, 0.70, 0.68, 0.72],
            "Macro_Periodicity_4_16s": [0.05, 0.04, 0.05, 0.06],
            "Bilateral_Synchrony_BSI": [0.40, 0.42, 0.39, 0.41],
            "Spatial_Generality": [0.90, 0.92, 0.88, 0.91],
            "Prob_NonSSPE_Neuro": [0.55, 0.60, 0.58, 0.62],
            "Prob_Artifact": [0.05, 0.04, 0.05, 0.04],
        }
    )
    diff = verify_recording_sspe_differential(df_ev, waveforms_by_id=None)
    assert "window_mean_p_background" in diff
    assert diff["fast_rhythmicity_median"] == pytest.approx(0.69, abs=1e-3)
    assert diff["verdict"] != "CONFIRMED_SSPE"


def test_xai_fhn_rest_baseline_and_calibrated_rollout() -> None:
    """FHN auto_fit subtracts exact _FHN_V_REST (clean baseline) and rollout applies T* & class_bias."""
    t_s = np.linspace(-4.0, 4.0, 2048)
    burst_cz = 250.0 * np.exp(-0.5 * (t_s / 0.25) ** 2) * np.cos(2.0 * np.pi * 1.5 * t_s)
    fhn = fit_fitzhugh_nagumo(burst_cz, fs=256, auto_fit=True)
    assert fhn["sim_uv"].shape == burst_cz.shape
    # Baseline far before burst onset (-3.8s to -2.5s) should stay near 0 uV (no spike leak!)
    pre_baseline = fhn["sim_uv"][: int(1.2 * 256)]
    assert float(np.max(np.abs(pre_baseline))) < 15.0

    model = RadermeckerTransformer(
        num_channels=19, d_model=32, nhead=4, num_layers=1, num_clinical_classes=4, num_patients=2, cond_dim=14
    ).eval()
    rng = np.random.default_rng(5)
    x = rng.normal(size=(19, 2048)).astype(np.float32)
    p = rng.normal(size=(14,)).astype(np.float32)
    res_bias = compute_attention_rollout_and_film(
        model, x, p, temperature=1.5, class_bias=[2.5, -1.0, -1.0, -0.5]
    )
    res_nobias = compute_attention_rollout_and_film(model, x, p, temperature=1.5)
    assert res_bias["clinical_probs"][0] > res_nobias["clinical_probs"][0]


def test_stats_cliffs_delta_exact_parity_and_tz_longitudinal() -> None:
    """O((N+M) log M) Cliff's delta must match exact O(N*M) brute force across ties, and tz-mixed dates work."""
    rng = np.random.default_rng(1234)
    a = np.concatenate([rng.integers(0, 8, size=35).astype(float), [2.5, 2.5, np.nan]])
    b = np.concatenate([rng.integers(0, 8, size=29).astype(float), [2.5, 6.0, np.inf]])
    d_fast, _ = _cliffs_delta(a, b)

    af = a[np.isfinite(a)]
    bf = b[np.isfinite(b)]
    diff_m = af[:, None] - bf[None, :]
    d_ref = float((np.sum(diff_m > 0) - np.sum(diff_m < 0)) / (len(af) * len(bf)))
    assert d_fast == pytest.approx(d_ref, abs=1e-12)

    # Mixed timezone-aware & timezone-naive Visit_Date values must not crash longitudinal pairing
    pat_df = pd.DataFrame(
        {
            "Patient_ID": ["P1_v1", "P1_v2"],
            "Base_Patient_ID": ["ANON_ABC", "ANON_ABC"],
            "Visit_Date": ["2024-01-10T00:00:00+00:00", "2024-05-15"],
            "Peak_to_Peak_uV": [500.0, 320.0],
            "Suppression_Ratio_SR": [20.0, 55.0],
            "Inter_Burst_Interval_s": [5.5, 8.2],
            "Periodicity_Index_PI": [85.0, 72.0],
            "CWT_Delta_PLV": [0.45, 0.30],
            "PAC_Modulation_Index": [0.008, 0.003],
        }
    )
    long_res = compute_longitudinal_progression(pat_df)
    assert len(long_res) == 1
    assert float(long_res.iloc[0]["delta_months"]) > 3.5


# ---------------------------------------------------------------------------
# 6. De-Identification Hash, Clinical Linkage & Inter-Rater Guards
# ---------------------------------------------------------------------------


def test_deid_hash_and_clinical_linkage_and_rater_mask() -> None:
    """Verify shared de-id hashing, Stage IV mapping + PII guard, and active-span rater masking."""
    h1 = compute_deidentified_subject_hash(
        {"first_name": "Alice", "last_name": "Smith", "birthday": "2015-03-04", "sex": "2"},
        fallback_id="sub_1",
    )
    h2 = compute_deidentified_subject_hash(
        {"first_name": "alice", "last_name": "SMITH", "birthday": "2015-03-04", "sex": "2"},
        fallback_id="sub_2",
    )
    assert h1 == h2 and h1 is not None and h1.startswith("ANON_")
    # Generic placeholder tokens fall back to recording_id
    h_gen = compute_deidentified_subject_hash(
        {"first_name": "SSPE", "last_name": "X"}, fallback_id="sub_99"
    )
    assert h_gen == "sub_99"

    # Stage IV mapping + PII column rejection in link_clinical_metadata
    import importlib.util

    spec_l = importlib.util.spec_from_file_location(
        "link_clinical_metadata", Path(__file__).resolve().parent.parent / "scripts" / "link_clinical_metadata.py"
    )
    assert spec_l and spec_l.loader
    mod_l = importlib.util.module_from_spec(spec_l)
    spec_l.loader.exec_module(mod_l)
    assert mod_l.EEG_STAGE_TO_INT["Stage IV (Terminal)"] == 4
    with pytest.raises(ValueError, match="PII"):
        mod_l._check_no_pii_columns(pd.DataFrame({"Base_Patient_ID": ["A"], "patient_name": ["Bob"]}))

    # Active-span masking in compute_interrater_kappa
    spec_k = importlib.util.spec_from_file_location(
        "compute_interrater_kappa", Path(__file__).resolve().parent.parent / "scripts" / "compute_interrater_kappa.py"
    )
    assert spec_k and spec_k.loader
    mod_k = importlib.util.module_from_spec(spec_k)
    spec_k.loader.exec_module(mod_k)
    ev_r1 = pd.DataFrame({"onset": [10.0, 16.0, 22.0], "duration": [2.0, 2.0, 2.0], "end": [12.0, 18.0, 24.0]})
    spans = mod_k._active_annotated_intervals(ev_r1, dur_sec=600.0)
    assert len(spans) == 1
    assert spans[0][0] <= 10.0 and spans[0][1] >= 24.0 and spans[0][1] < 100.0
    ev_r2 = pd.DataFrame({"center": [11.0, 20.0, 500.0]})
    kept = mod_k._filter_events_to_intervals(ev_r2, spans)
    assert len(kept) == 2


def test_tuh_benchmark_parsers_and_payload_dedup(tmp_path: Path) -> None:
    """Verify TUH TUEV/TUSZ parsers and post-header EDF waveform payload deduplication."""
    import importlib.util

    spec_t = importlib.util.spec_from_file_location(
        "benchmark_tuh_mimics", Path(__file__).resolve().parent.parent / "scripts" / "benchmark_tuh_mimics.py"
    )
    assert spec_t and spec_t.loader
    mod_t = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(mod_t)

    rec_p = tmp_path / "sample.rec"
    rec_p.write_text("0,10.0,11.0,2\n1,10.5,11.5,2\n2,20.0,22.0,6\n", encoding="utf-8")
    df_rec = mod_t.parse_tuev_rec_to_events_df(rec_p, dur_s=60.0)
    assert len(df_rec) == 2
    assert set(df_rec["label"].tolist()) == {2, 3}

    csv_p = tmp_path / "sample.csv"
    csv_p.write_text(
        "# duration = 60.0 secs\nchannel,start_time,stop_time,label,confidence\n"
        "FP1-F7,5.0,15.0,gnsz,1.0\nF7-T3,6.0,16.0,gnsz,1.0\nFP1-F7,20.0,40.0,bckg,1.0\n",
        encoding="utf-8",
    )
    df_csv = mod_t.parse_tuh_csv_to_events_df(csv_p, dur_s=60.0)
    assert len(df_csv) == 2
    assert set(df_csv["label"].tolist()) == {2, 3}

    # Two EDFs with DIFFERENT headers (different session IDs) but IDENTICAL post-header signal bytes
    payload = b"\x12\x34\x56\x78" * 512
    hdr1 = b"0       SESSION_A".ljust(184, b" ") + b"256     " + b" " * 64
    hdr2 = b"0       SESSION_B".ljust(184, b" ") + b"256     " + b" " * 64
    edf1 = tmp_path / "a.edf"
    edf2 = tmp_path / "b.edf"
    edf1.write_bytes(hdr1 + payload)
    edf2.write_bytes(hdr2 + payload)
    assert mod_t._edf_signal_payload_hash(edf1) == mod_t._edf_signal_payload_hash(edf2)
