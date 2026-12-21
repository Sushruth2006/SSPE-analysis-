"""Tests for sspe_core.staging (NMS, IBI, PI, Jabbour staging, GMM+HMM+PaCMAP)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sspe_core.config import CLUSTER_ORDER
from sspe_core.staging import (
    classify_jabbour_stage,
    compute_ibi_cov,
    compute_periodicity_index,
    deduplicate_and_compute_ibi,
    fit_cohort_clustering_and_hmm,
)


def test_deduplicate_and_compute_ibi_eliminates_zero_negative_and_60m_bpm() -> None:
    # Unsorted candidates with overlapping detections around 10s, 18s, 26s
    candidates = [
        {"Burst_ID": "P1_10.000", "true_burst_time": 10.10, "conf": 0.72},
        {"Burst_ID": "P1_10.000", "true_burst_time": 10.10, "conf": 0.91},  # exact duplicate
        {"Burst_ID": "P1_11.200", "true_burst_time": 11.20, "conf": 0.80},  # within refractory 2.5s
        {"Burst_ID": "P1_12.800", "true_burst_time": 12.80, "conf": 0.85},  # within stitch 3.0s of 10.10
        {"Burst_ID": "P1_18.500", "true_burst_time": 18.50, "conf": 0.95},
        {"Burst_ID": "P1_26.200", "true_burst_time": 26.20, "conf": 0.88},
        {"Burst_ID": "P1_25.000", "true_burst_time": 25.00, "conf": 0.65},  # within 2.5s of 26.20
    ]

    kept = deduplicate_and_compute_ibi(candidates, refractory_sec=2.5, stitch_sec=3.0)
    times = [float(item["true_burst_time"]) for item in kept]
    assert times == sorted(times)
    assert len(times) == len(set(times))
    assert times == [10.10, 18.50, 26.20]

    assert kept[0]["ibi"] is None
    ibis = [float(item["ibi"]) for item in kept[1:]]
    assert all(ibi > 2.5 for ibi in ibis)
    bpms = [60.0 / ibi for ibi in ibis]
    assert all(0.0 < bpm < 60.0 for bpm in bpms)


def test_compute_periodicity_index_120_cov_and_outlier_cap() -> None:
    assert compute_periodicity_index(0.0, multiplier=120.0, is_cov=True) == 100.0
    assert compute_periodicity_index(0.5, multiplier=120.0, is_cov=True) == 40.0
    assert compute_periodicity_index(1.2, multiplier=120.0, is_cov=True) == 0.0

    # Regular ~8s IBI series with one missed-burst double interval (16s > 1.75 * 8s)
    ibis = pd.Series([8.0, 8.1, 7.9, 8.0, 16.0, 8.0, 7.9, 8.1, 8.0, 8.0])
    cov = compute_ibi_cov(ibis)
    assert float(cov.iloc[-1]) < 0.05

    pi_series = compute_periodicity_index(ibis, multiplier=120.0, is_cov=False)
    assert isinstance(pi_series, pd.Series)
    assert float(pi_series.iloc[-1]) > 90.0

    # Two missed-burst gaps + one split-burst outlier still resisted by robust MAD
    ibis_2gap = pd.Series([8.0, 8.1, 16.0, 7.9, 8.0, 3.2, 8.1, 16.2, 8.0, 7.9, 8.0])
    pi_2gap = compute_periodicity_index(ibis_2gap, multiplier=120.0, is_cov=False)
    assert float(pi_2gap.median()) > 85.0

    # Wildly irregular/chaotic series MUST still yield low PI (< 45)
    ibis_chaotic = pd.Series([3.5, 14.5, 4.0, 17.0, 3.8, 15.2, 4.2, 16.5, 3.6, 13.8])
    pi_chaotic = compute_periodicity_index(ibis_chaotic, multiplier=120.0, is_cov=False)
    assert float(pi_chaotic.median()) < 45.0


def test_classify_jabbour_all_4_stages_and_clinical_boundaries() -> None:
    # Stage I (Early): moderate/irregular PI, intact background
    s1 = classify_jabbour_stage(amp_uv=180.0, pi=30.0, sr=10.0, bg=0.90, ibi=10.0, cov=0.58)
    assert s1["stage"] == "Stage I (Early)"

    # Stage II (Classic): high PI >= 70, regular 3..20s IBI, low CoV < 0.25, high amp > 150
    s2 = classify_jabbour_stage(amp_uv=320.0, pi=88.0, sr=12.0, bg=0.88, ibi=7.5, cov=0.10)
    assert s2["stage"] == "Stage II (Classic)"

    # Stage III (Severe): high suppression ratio (> 40%) or low background (< 0.5)
    s3 = classify_jabbour_stage(amp_uv=140.0, pi=55.0, sr=55.0, bg=0.45, ibi=12.0, cov=0.35)
    assert s3["stage"] == "Stage III (Severe)"

    # Stage IV (Terminal): low amplitude + low PI / burnt-out background
    s4 = classify_jabbour_stage(amp_uv=8.0, pi=5.0, sr=88.0, bg=0.12, ibi=25.0, cov=0.80)
    assert s4["stage"] == "Stage IV (Terminal)"

    # Boundary check 1: High-amp low-PI MUST NOT be classified as Stage II Classic
    high_amp_low_pi = classify_jabbour_stage(amp_uv=350.0, pi=25.0, sr=10.0, bg=0.90, ibi=8.0, cov=0.60)
    assert high_amp_low_pi["stage"] != "Stage II (Classic)"

    # Boundary check 2: High-amp irregular (healthy background, low PI < 10) MUST NOT be Stage IV Terminal
    high_amp_irregular = classify_jabbour_stage(amp_uv=350.0, pi=5.0, sr=10.0, bg=0.90, ibi=12.0, cov=0.85)
    assert high_amp_irregular["stage"] != "Stage IV (Terminal)"

    # Transparent rule scores bounded [0, 1] and normalized_weights sum to 1
    for res in (s1, s2, s3, s4):
        assert all(0.0 <= v <= 1.0 for v in res["rule_scores"].values())
        assert np.isclose(sum(res["normalized_weights"].values()), 1.0, atol=1e-6)


def test_fit_cohort_clustering_and_hmm_guards_and_smoothing() -> None:
    rng = np.random.default_rng(42)

    # 1. Small-N (< 15) triggers PCA fallback instead of PaCMAP crash, and <3 cluster guard works
    n_small = 9
    df_small = pd.DataFrame(
        {
            "Patient_ID": ["P1"] * 5 + ["P2"] * 4,
            "Timestamp_s": [10.0, 20.0, 30.0, 40.0, 50.0, 10.0, 20.0, 30.0, 40.0],
            "Peak_to_Peak_uV": [300, 310, 295, 160, 155, 40, 35, 30, 32],
            "Scaled_Absolute_V": [0.30, 0.31, 0.295, 0.16, 0.155, 0.04, 0.035, 0.03, 0.032],
            "Relative_Amplitude_SNR": [15, 16, 14, 8, 7, 2, 2, 1.5, 1.8],
            "Relative_Delta_Ratio": [0.8, 0.82, 0.78, 0.6, 0.58, 0.3, 0.28, 0.25, 0.27],
            "Spectral_Entropy": [0.3, 0.31, 0.32, 0.5, 0.52, 0.8, 0.82, 0.85, 0.81],
            "Burst_Width_sec": [0.4, 0.42, 0.39, 0.5, 0.52, 0.7, 0.72, 0.75, 0.71],
            "Sharpness": [5.0, 5.2, 4.9, 3.0, 2.9, 1.0, 0.9, 0.8, 0.85],
            "Suppression_Ratio_SR": [10, 12, 11, 45, 48, 85, 88, 90, 87],
            "Background_Index": [0.90, 0.88, 0.89, 0.55, 0.52, 0.15, 0.12, 0.10, 0.13],
            "Bilateral_Synchrony_BSI": [0.9, 0.88, 0.91, 0.6, 0.58, 0.2, 0.18, 0.15, 0.19],
            "Periodicity_Index_PI": [90, 92, 89, 55, 52, 15, 12, 10, 14],
            "Rolling_Median_IBI_s": [6.0, 6.0, 6.1, 10.0, 10.2, 18.0, 18.5, 19.0, 18.2],
            "IBI_Periodicity_CoV": [0.08, 0.07, 0.09, 0.35, 0.38, 0.70, 0.72, 0.75, 0.71],
            "CWT_Delta_PLV": [0.85, 0.86, 0.84, 0.55, 0.52, 0.25, 0.22, 0.20, 0.24],
            "CWT_Suppression_dB": [-1.0, -1.1, -0.9, -4.0, -4.2, -9.0, -9.5, -10.0, -9.2],
        }
    )
    latent_small = rng.normal(0.0, 1.0, size=(n_small, 64)).astype(np.float32)

    out_small, models_small = fit_cohort_clustering_and_hmm(df_small, latent_small, seed=42)
    assert "Background_Index" not in models_small["phys_cols"]
    assert models_small["pacmap_model"] is None  # PCA fallback used for N < 15
    assert set(out_small["Morphology_Cluster"]).issubset(set(CLUSTER_ORDER))
    assert "HMM_Morphology_Cluster" in out_small.columns
    assert "Clinical_Jabbour_Stage" in out_small.columns
    assert out_small["Latent_X"].notna().all() and out_small["Latent_Y"].notna().all()

    # 2. Larger N (>= 15) exercises full PaCMAP + 3-cluster GMM + sticky HMM Viterbi smoothing
    n_large = 30
    blocks = []
    latents = []
    for cl_idx, (amp, sr, pi, ibi, cov) in enumerate(
        [(320.0, 10.0, 90.0, 6.5, 0.08), (150.0, 48.0, 55.0, 11.0, 0.36), (35.0, 86.0, 14.0, 19.0, 0.72)]
    ):
        for j in range(10):
            blocks.append(
                {
                    "Patient_ID": f"PAT_{cl_idx}",
                    "Timestamp_s": float(j * 10.0),
                    "Peak_to_Peak_uV": amp + rng.normal(0.0, 5.0),
                    "Scaled_Absolute_V": (amp + rng.normal(0.0, 5.0)) / 1000.0,
                    "Relative_Amplitude_SNR": amp / 20.0,
                    "Relative_Delta_Ratio": 0.8 - 0.25 * cl_idx,
                    "Spectral_Entropy": 0.3 + 0.25 * cl_idx,
                    "Burst_Width_sec": 0.4 + 0.15 * cl_idx,
                    "Sharpness": 5.0 - 1.8 * cl_idx,
                    "Suppression_Ratio_SR": sr + rng.normal(0.0, 1.5),
                    "Background_Index": 1.0 - sr / 100.0,
                    "Bilateral_Synchrony_BSI": 0.9 - 0.3 * cl_idx,
                    "Periodicity_Index_PI": pi + rng.normal(0.0, 1.5),
                    "Rolling_Median_IBI_s": ibi,
                    "IBI_Periodicity_CoV": cov,
                    "CWT_Delta_PLV": 0.85 - 0.3 * cl_idx,
                    "CWT_Suppression_dB": -1.0 - 4.0 * cl_idx,
                }
            )
            latents.append(rng.normal(loc=cl_idx * 2.5, scale=0.2, size=64))

    df_large = pd.DataFrame(blocks)
    latent_large = np.asarray(latents, dtype=np.float32)

    out_large, models_large = fit_cohort_clustering_and_hmm(df_large, latent_large, seed=42)
    assert models_large["pacmap_model"] is not None
    assert models_large["hmm"] is not None
    assert len(models_large["rank_map"]) == 3
    assert set(out_large["HMM_Morphology_Cluster"]) == set(CLUSTER_ORDER)

    # 3. <3 bursts raises explicit ValueError
    with pytest.raises(ValueError, match="at least 3 bursts"):
        fit_cohort_clustering_and_hmm(df_small.iloc[:2], latent_small[:2])
