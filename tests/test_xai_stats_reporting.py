"""Tests for Wave 3 Pillar E modules: sspe_core.xai, sspe_core.stats, and sspe_core.reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from sspe_core.config import CLUSTER_ORDER, FEATURE_SCHEMA, FEATURE_SCHEMA_8D
from sspe_core.model import RadermeckerTransformer
from sspe_core.reporting import generate_clinical_report_html, try_export_pdf_bytes
from sspe_core.staging import classify_jabbour_stage
from sspe_core.stats import (
    aggregate_patient_level,
    compute_longitudinal_progression,
    export_latex_table1,
    run_cohort_hypothesis_tests,
)
from sspe_core.xai import (
    _integrate_fhn,
    compute_attention_rollout_and_film,
    fit_fitzhugh_nagumo,
)


def test_compute_attention_rollout_and_film_normalized_and_restores_mode() -> None:
    torch.manual_seed(42)
    model = RadermeckerTransformer(
        num_channels=19,
        d_model=64,
        nhead=4,
        num_layers=3,
        num_clinical_classes=4,
        num_patients=5,
        cond_dim=14,
        norm_mode="zscore",
    )
    model.film_gating.set_physics_stats(torch.rand(16, 14) * 5.0 + 0.1)
    model.train()  # Verify function switches to eval() safely and restores train()

    rng = np.random.default_rng(7)
    x_norm = rng.normal(0.0, 1.0, size=(19, 2048)).astype(np.float32)
    phys_vec = np.array(
        [0.32, 14.0, 0.78, 0.41, 0.45, 4.2, 0.85, -3.5, 0.90, 0.40, 0.55, 0.08, 0.72, 0.06],
        dtype=np.float32,
    )

    out = compute_attention_rollout_and_film(model, x_norm, phys_vec, fs=256)
    assert model.training is True

    saliency = out["saliency_1d"]
    assert saliency.shape == (2048,)
    assert saliency.dtype == np.float32
    assert np.all(np.isfinite(saliency))
    assert float(np.min(saliency)) >= 0.0
    assert float(np.max(saliency)) <= 1.0
    assert out["token_rollout"].shape == (256,)
    assert out["time_sec"].shape == (2048,)

    film_imp = out["film_importance"]
    assert tuple(film_imp.keys()) == FEATURE_SCHEMA
    assert all(v >= 0.0 for v in film_imp.values())
    assert np.isclose(sum(film_imp.values()), 1.0, atol=1e-6)
    assert tuple(out["film_standardized"].keys()) == FEATURE_SCHEMA
    assert len(out["clinical_probs"]) == 4
    assert np.isclose(float(np.sum(out["clinical_probs"])), 1.0, atol=1e-5)

    # Backward-compatible 8D/3-class check
    model_8d = RadermeckerTransformer(
        num_channels=19,
        d_model=64,
        nhead=4,
        num_layers=3,
        num_clinical_classes=3,
        num_patients=5,
        cond_dim=8,
        norm_mode="zscore",
    )
    model_8d.film_gating.set_physics_stats(torch.rand(16, 8) * 5.0 + 0.1)
    out_8d = compute_attention_rollout_and_film(model_8d, x_norm, phys_vec[:8], fs=256)
    assert tuple(out_8d["film_importance"].keys()) == FEATURE_SCHEMA_8D
    assert len(out_8d["clinical_probs"]) == 3


@pytest.mark.parametrize("polarity", [1.0, -1.0])
@pytest.mark.parametrize("n_samples", [1024, 1536])
def test_fit_fitzhugh_nagumo_polarity_and_arbitrary_length(
    polarity: float,
    n_samples: int,
) -> None:
    fs = 256
    t_sec = np.arange(n_samples, dtype=np.float64) / float(fs)
    t_drive = 0.5 * float(t_sec[-1]) - 0.025
    base_n = max(1, min(n_samples // 8, fs))

    # Ground-truth FHN waveform with non-default parameters + mild noise
    v_true = _integrate_fhn(t_sec, t_drive=t_drive, w_ei=1.45, time_scale=1.25, baseline_samples=base_n)
    rng = np.random.default_rng(100 + int(polarity > 0) + n_samples)
    erp_cz = polarity * 240.0 * v_true + 12.0 + rng.normal(0.0, 3.0, size=n_samples)

    res = fit_fitzhugh_nagumo(erp_cz, fs=fs, auto_fit=True)
    assert res["t_sec"].shape == (n_samples,)
    assert res["sim_uv"].shape == (n_samples,)
    assert res["polarity"] == int(polarity)
    assert np.isfinite(res["rmse"])
    assert res["r2"] > 0.80


def test_fit_fitzhugh_nagumo_flat_erp_guard() -> None:
    flat = np.zeros(512, dtype=np.float64)
    res = fit_fitzhugh_nagumo(flat, fs=256, auto_fit=True)
    assert res["sim_uv"].shape == (512,)
    assert res["amp_scale"] == 0.0
    assert res["r2"] == 0.0


def _make_synthetic_cohort_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    # 12 patients (4 per cluster), 5 bursts each -> 60 rows total
    specs = [
        (CLUSTER_ORDER[0], "Stage II (Classic)", 310.0, 90.0, 6.0, 10.0, 0.86, 0.14, 0.045),
        (CLUSTER_ORDER[1], "Stage III (Severe)", 150.0, 54.0, 10.5, 48.0, 0.54, 0.34, 0.020),
        (CLUSTER_ORDER[2], "Stage IV (Terminal)", 35.0, 14.0, 18.0, 86.0, 0.22, 0.68, 0.005),
    ]
    pat_counter = 1
    for cluster, j_stage, amp, pi, ibi, sr, plv, sampen, pac in specs:
        for _ in range(4):
            pid = f"SUB_{pat_counter}"
            pat_counter += 1
            for b in range(5):
                rows.append(
                    {
                        "Burst_ID": f"{pid}_{10.0 + b * ibi:.3f}",
                        "Patient_ID": pid,
                        "Timestamp_s": 10.0 + b * ibi,
                        "Morphology_Cluster": cluster,
                        "HMM_Morphology_Cluster": cluster,
                        "Clinical_Jabbour_Stage": j_stage,
                        "Peak_to_Peak_uV": amp + rng.normal(0.0, 8.0),
                        "Periodicity_Index_PI": pi + rng.normal(0.0, 2.0),
                        "Inter_Burst_Interval_s": ibi + rng.normal(0.0, 0.4),
                        "Rolling_Median_IBI_s": ibi,
                        "Suppression_Ratio_SR": sr + rng.normal(0.0, 2.0),
                        "Bilateral_Synchrony_BSI": 0.9 - 0.3 * CLUSTER_ORDER.index(cluster),
                        "CWT_Delta_PLV": plv + rng.normal(0.0, 0.02),
                        "CWT_Suppression_dB": -1.5 - 3.5 * CLUSTER_ORDER.index(cluster),
                        "Sample_Entropy_Cz": sampen + rng.normal(0.0, 0.02),
                        "Tort_PAC_MI": pac + rng.normal(0.0, 0.002),
                        "Template_Similarity": 0.92 - 0.15 * CLUSTER_ORDER.index(cluster),
                        "PAZ_Warning": bool(b == 0 and cluster == CLUSTER_ORDER[1]),
                    }
                )
    return pd.DataFrame(rows)


def test_stats_aggregation_fdr_cliffs_delta_and_latex() -> None:
    cohort_df = _make_synthetic_cohort_df()

    pat_df = aggregate_patient_level(cohort_df)
    assert len(pat_df) == 12
    assert set(pat_df["Patient_ID"]) == {f"SUB_{i}" for i in range(1, 13)}
    assert (pat_df["Burst_Count"] == 5).all()

    # Exact median verification for SUB_1
    expected_sub1_amp = float(cohort_df.loc[cohort_df["Patient_ID"] == "SUB_1", "Peak_to_Peak_uV"].median())
    actual_sub1_amp = float(pat_df.loc[pat_df["Patient_ID"] == "SUB_1", "Peak_to_Peak_uV"].iloc[0])
    assert np.isclose(actual_sub1_amp, expected_sub1_amp)

    stats_res = run_cohort_hypothesis_tests(cohort_df, group_col="Morphology_Cluster", patient_level=True)
    assert stats_res["n_patients"] == 12
    omni = stats_res["omnibus"]
    pair = stats_res["pairwise"]

    assert not omni.empty
    assert {"kw_stat", "p_value", "q_value", "significant_fdr"}.issubset(omni.columns)
    assert np.all((omni["q_value"] >= omni["p_value"] - 1e-12) & (omni["q_value"] <= 1.0))
    assert bool(omni.loc[omni["metric"] == "Peak_to_Peak_uV", "significant_fdr"].iloc[0]) is True

    assert not pair.empty
    assert {"group_1", "group_2", "u_stat", "p_value", "q_value", "delta", "magnitude"}.issubset(pair.columns)
    assert np.all((pair["delta"] >= -1.0) & (pair["delta"] <= 1.0))
    assert set(pair["magnitude"]).issubset({"negligible", "small", "medium", "large"})

    latex = export_latex_table1(pat_df, group_col="Morphology_Cluster")
    assert "\\begin{tabular}" in latex
    assert "\\end{tabular}" in latex
    assert "KW p-value" in latex
    assert "FDR q-value" in latex
    assert "Peak-to-Peak Amplitude (uV)" in latex


def test_compute_longitudinal_progression_multi_visit() -> None:
    df_visits = pd.DataFrame(
        [
            # Patient 1 via BIDS sub-<ID>_ses-<YYYYMMDD> (60.875 days = 2.0 months apart)
            {
                "Patient_ID": "sub-01_ses-20250101",
                "Inter_Burst_Interval_s": 6.0,
                "CWT_Delta_PLV": 0.85,
                "Suppression_Ratio_SR": 15.0,
                "Clinical_Jabbour_Stage": "Stage II (Classic)",
            },
            {
                "Patient_ID": "sub-01_ses-20250101",
                "Inter_Burst_Interval_s": 6.0,
                "CWT_Delta_PLV": 0.85,
                "Suppression_Ratio_SR": 15.0,
                "Clinical_Jabbour_Stage": "Stage II (Classic)",
            },
            {
                "Patient_ID": "sub-01_ses-20250303",
                "Inter_Burst_Interval_s": 12.0,
                "CWT_Delta_PLV": 0.55,
                "Suppression_Ratio_SR": 55.0,
                "Clinical_Jabbour_Stage": "Stage III (Severe)",
            },
            # Patient 2 via explicit Visit_Date + Base_Patient_ID
            {
                "Patient_ID": "SUB_9_v1",
                "Base_Patient_ID": "SUB_9",
                "Visit_Date": "2025-01-10",
                "Inter_Burst_Interval_s": 5.0,
                "CWT_Delta_PLV": 0.90,
                "Suppression_Ratio_SR": 10.0,
                "Clinical_Jabbour_Stage": "Stage II (Classic)",
            },
            {
                "Patient_ID": "SUB_9_v2",
                "Base_Patient_ID": "SUB_9",
                "Visit_Date": "2025-02-10",
                "Inter_Burst_Interval_s": 8.0,
                "CWT_Delta_PLV": 0.70,
                "Suppression_Ratio_SR": 30.0,
                "Clinical_Jabbour_Stage": "Stage II (Classic)",
            },
        ]
    )

    prog = compute_longitudinal_progression(df_visits)
    assert len(prog) == 2

    p1 = prog.loc[prog["base_patient_id"] == "sub-01"].iloc[0]
    assert p1["delta_ibi_s"] == pytest.approx(6.0)
    assert p1["delta_plv"] == pytest.approx(-0.30)
    assert p1["delta_sr"] == pytest.approx(40.0)
    assert p1["delta_months"] > 1.9
    assert p1["delta_ibi_per_month"] > 2.5
    assert p1["delta_plv_per_month"] < -0.1
    assert p1["delta_sr_per_month"] > 15.0
    assert bool(p1["stage_changed"]) is True

    p2 = prog.loc[prog["base_patient_id"] == "SUB_9"].iloc[0]
    assert p2["delta_ibi_s"] == pytest.approx(3.0)
    assert bool(p2["stage_changed"]) is False


def test_generate_clinical_report_html_and_pdf_fallback() -> None:
    cohort_df = _make_synthetic_cohort_df()
    patient_df = cohort_df[cohort_df["Patient_ID"] == "SUB_1"].copy()
    staging = classify_jabbour_stage(amp_uv=310.0, pi=90.0, sr=10.0, bg=0.90, ibi=6.0, cov=0.08)

    html_out = generate_clinical_report_html(
        patient_id="SUB_1",
        patient_df=patient_df,
        cohort_df=cohort_df,
        staging_result=staging,
        figures_html={"Attention Rollout": "<svg width='100' height='20'></svg>"},
        visit_meta={"visit_date": "2025-03-15", "recording_id": "SUB_1_ses-20250315", "fs": 256},
        model_meta={"version": "sspe_core v3.0", "checkpoint_hash": "abc123", "temperature": "1.05"},
    )

    assert html_out.startswith("<!DOCTYPE html>")
    assert "SUB_1" in html_out
    assert "Stage II (Classic)" in html_out
    assert "@media print" in html_out
    assert "<svg " in html_out
    for gauge_key in ("IBI", "PI", "SR", "PLV", "PAC", "SampEn"):
        assert f">{gauge_key}<" in html_out
    assert "Attention Rollout" in html_out
    assert "sspe_core v3.0" in html_out

    pdf_res = try_export_pdf_bytes(html_out)
    assert pdf_res is None or isinstance(pdf_res, bytes)


def test_streaming_cross_patient_features_parity(tmp_path) -> None:
    from sspe_core.biophysics import compute_cross_patient_features

    rng = np.random.default_rng(7)
    n_bursts = 12
    t = np.linspace(-4.0, 4.0, 2048, endpoint=False, dtype=np.float32)
    waveforms = {}
    rows = []
    for i in range(n_bursts):
        bid = f"P{i % 3}_{i:02d}"
        sign = -1.0 if i % 2 else 1.0
        base = sign * 180.0 * np.exp(-0.5 * (t / 0.25) ** 2) * np.cos(2 * np.pi * 1.5 * t)
        w = np.tile(base, (19, 1)) + rng.normal(0.0, 8.0, size=(19, 2048)).astype(np.float32)
        waveforms[bid] = w.astype(np.float32)
        rows.append({"Burst_ID": bid, "Patient_ID": f"P{i % 3}", "Timestamp_s": float(i * 6.0)})
    df = pd.DataFrame(rows)

    df_mem = compute_cross_patient_features(
        df, waveforms, fs=256, grammar_out_path=str(tmp_path / "g1.npz"), streaming_threshold=100
    )
    df_str = compute_cross_patient_features(
        df, waveforms, fs=256, grammar_out_path=str(tmp_path / "g2.npz"), streaming_threshold=5
    )

    assert "PreBurst_Vigilance_Ratio" in df_mem.columns
    assert "PreBurst_Vigilance_Ratio" in df_str.columns
    for col in ("Template_Similarity", "PAC_Modulation_Index", "Sample_Entropy_Cz", "PreBurst_Vigilance_Ratio"):
        np.testing.assert_allclose(
            df_mem[col].to_numpy(dtype=np.float64),
            df_str[col].to_numpy(dtype=np.float64),
            rtol=1e-4,
            atol=1e-4,
        )


def test_hmm_switching_clinical_metadata_and_diff_atlas(tmp_path) -> None:
    import json
    from sspe_core.stats import (
        analyze_hmm_state_switching_mechanisms,
        build_clinical_metadata_template,
        build_differential_biomarker_atlas,
        correlate_clinical_metadata,
    )

    cohort = _make_synthetic_cohort_df()
    # Add HMM states with within-patient transitions & demographic fields
    rng = np.random.default_rng(11)
    hmm_states = []
    for pid, grp in cohort.groupby("Patient_ID", sort=False):
        n = len(grp)
        for i in range(n):
            hmm_states.append(
                "Cluster Stage 1 (Classic)" if i < n // 2 else "Cluster Stage 3 (Burnout)"
            )
    cohort["HMM_Morphology_Cluster"] = hmm_states
    cohort["Timestamp_s"] = cohort.groupby("Patient_ID").cumcount() * 6.0
    cohort["PreBurst_Vigilance_Ratio"] = np.where(
        cohort["HMM_Morphology_Cluster"] == "Cluster Stage 1 (Classic)", 0.85, 0.30
    ) + rng.normal(0.0, 0.05, size=len(cohort))
    cohort["Background_Index"] = np.where(
        cohort["HMM_Morphology_Cluster"] == "Cluster Stage 1 (Classic)", 0.90, 0.65
    )
    cohort["EMG_HF_Ratio"] = 0.05
    cohort["Frontal_EOG_Ratio"] = 0.10
    cohort["Spectral_Entropy"] = 0.40
    cohort["PAC_Modulation_Index"] = cohort["Tort_PAC_MI"]
    cohort["CWT_Suppression_dB"] = -3.0

    audit = analyze_hmm_state_switching_mechanisms(cohort)
    assert audit["patients_multistate"] == cohort["Patient_ID"].nunique()
    assert audit["transition_matrix"].to_numpy().sum() > 0
    assert not audit["arousal_tests"].empty
    assert not audit["fatigue_tests"].empty

    # Built-in demographic + external clinical metadata correlation
    pats = sorted(cohort["Patient_ID"].unique())
    age_map = {p: 6.0 + 1.5 * i for i, p in enumerate(pats)}
    sex_map = {p: ("M" if i % 2 == 0 else "F") for i, p in enumerate(pats)}
    cohort["Age_Years"] = cohort["Patient_ID"].map(age_map)
    cohort["Sex"] = cohort["Patient_ID"].map(sex_map)

    tmpl = build_clinical_metadata_template(cohort)
    assert "NDI_Score" in tmpl.columns
    assert len(tmpl) == len(pats)

    ext = pd.DataFrame({"Patient_ID": pats, "NDI_Score": [10.0 + 5.0 * i for i in range(len(pats))]})
    clin = correlate_clinical_metadata(cohort, metadata_df=ext)
    assert not clin["numeric_correlations"].empty
    assert "NDI_Score" in set(clin["numeric_correlations"]["clinical_variable"])
    assert not clin["group_comparisons"].empty

    # Differential biomarker atlas
    bm_path = tmp_path / "bench.json"
    bm_payload = {
        "held_out_sspe": {
            "recordings": [
                {"recording_id": "S1", "verdict": "CONFIRMED_SSPE", "sspe_score": 0.78, "mimic_score": 0.05, "recording_stereotypy_r": 0.75},
                {"recording_id": "S2", "verdict": "CONFIRMED_SSPE", "sspe_score": 0.65, "mimic_score": 0.10, "recording_stereotypy_r": 0.62},
                {"recording_id": "S3", "verdict": "POSSIBLE_ATYPICAL_SSPE", "sspe_score": 0.52, "mimic_score": 0.15, "recording_stereotypy_r": 0.45},
            ]
        },
        "held_out_non_sspe": {
            "recordings": [
                {"recording_id": "PN12-3", "group": "test_epilepsy", "verdict": "NON_SSPE_EPILEPTIFORM_MIMIC", "sspe_score": 0.25, "mimic_score": 0.62, "recording_stereotypy_r": 0.12, "window_specificity": 1.0, "fpr_per_hr": 5.0},
                {"recording_id": "S006R01", "group": "test_control", "verdict": "NORMAL_OR_NONSPECIFIC", "sspe_score": 0.08, "mimic_score": 0.10, "recording_stereotypy_r": 0.0, "window_specificity": 1.0, "fpr_per_hr": 0.0},
                {"recording_id": "s07", "group": "test_control", "verdict": "NORMAL_OR_NONSPECIFIC", "sspe_score": 0.06, "mimic_score": 0.18, "recording_stereotypy_r": 0.0, "window_specificity": 1.0, "fpr_per_hr": 0.0},
                {"recording_id": "test_cjd_gpd", "group": "mimic_test", "verdict": "NON_SSPE_EPILEPTIFORM_MIMIC", "sspe_score": 0.07, "mimic_score": 0.78, "recording_stereotypy_r": 0.0, "window_specificity": 1.0, "fpr_per_hr": 0.0},
            ]
        },
        "summary": {"overall_sspe_vs_non_sspe_accuracy": 1.0},
    }
    bm_path.write_text(json.dumps(bm_payload), encoding="utf-8")
    atlas = build_differential_biomarker_atlas(benchmark_report_path=str(bm_path), cohort_df=cohort)
    assert len(atlas["recordings_df"]) == 7
    assert not atlas["boundary_table_df"].empty
    sspe_row = atlas["boundary_table_df"].loc[atlas["boundary_table_df"]["Column"] == "SSPE_Score"].iloc[0]
    assert sspe_row["ROC_AUC"] == pytest.approx(1.0)
