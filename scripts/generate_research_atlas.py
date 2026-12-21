"""Generate a publication-ready Quantitative Research Discoveries & Differential Atlas Report.

Synthesizes:
1. Full-cohort unsupervised endophenotype separation (Kruskal-Wallis + BH FDR + Cliff's delta)
2. Cross-patient biophysical discoveries (PAC collapse, synchrony vs periodicity decoupling)
3. Within-recording HMM state-switching confounder audit (Arousal/Sleep vs Excitability Fatigue)
4. De-identified demographic & optional external clinical metadata correlations
5. Quantitative SSPE vs Non-SSPE Differential Biomarker Boundary Atlas (41+ held-out clinical EEGs)

Outputs:
- `eval_results/research_discoveries_report.json`
- `eval_results/research_discoveries_report.md`
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.stats import (
    _partial_spearman_rank,
    aggregate_patient_level,
    analyze_hmm_state_switching_mechanisms,
    build_differential_biomarker_atlas,
    compute_longitudinal_progression,
    correlate_clinical_metadata,
    export_latex_table1,
    run_cohort_hypothesis_tests,
)


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    clean = df.replace([np.inf, -np.inf], np.nan)
    recs: list[dict[str, Any]] = []
    for row in clean.to_dict(orient="records"):
        recs.append(
            {
                k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                for k, v in row.items()
            }
        )
    return recs


def _md_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or df.empty:
        return "_No rows available._"
    sub = df.head(max_rows).copy()
    cols = list(sub.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in sub.iterrows():
        cells: list[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("N/A" if not np.isfinite(v) else f"{v:.4g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generate_report(
    cohort_csv: str = "sspe_cohort_analysis.csv",
    benchmark_json: str = "eval_results/benchmark_neuro_report.json",
    grammar_npz: str = "universal_sspe_grammar.npz",
    clinical_meta_csv: str | None = None,
    out_json: str = "eval_results/research_discoveries_report.json",
    out_md: str = "eval_results/research_discoveries_report.md",
) -> dict[str, Any]:
    """Build and write JSON + Markdown research discovery & differential atlas reports."""
    if not os.path.exists(cohort_csv):
        raise FileNotFoundError(f"Cohort CSV not found: {cohort_csv}")

    df = pd.read_csv(cohort_csv)
    pat_all = aggregate_patient_level(df)
    # Deduplicate to strictly unique subjects (`Base_Patient_ID`) for cross-sectional inference
    if "Base_Patient_ID" in pat_all.columns:
        sort_c = ["Base_Patient_ID", "Visit_Date", "Patient_ID"] if "Visit_Date" in pat_all.columns else ["Base_Patient_ID", "Patient_ID"]
        pat_df = (
            pat_all.sort_values(sort_c, na_position="last")
            .drop_duplicates(subset=["Base_Patient_ID"], keep="first")
            .reset_index(drop=True)
        )
    else:
        pat_df = pat_all.copy()

    # 1. Patient-level non-circular Jabbour Stage & descriptive GMM cluster tests (unique subjects!)
    cluster_tests = run_cohort_hypothesis_tests(pat_df, group_col="Morphology_Cluster", patient_level=False)
    stage_tests = run_cohort_hypothesis_tests(pat_df, group_col="Clinical_Jabbour_Stage", patient_level=False)
    latex_table1 = export_latex_table1(pat_df, group_col="Clinical_Jabbour_Stage")

    # 1b. Non-circular PAC validation (Unbiased Patient-Pooled PAC + single-burst check + Sharpness harmonic check)
    pac_validation: dict[str, Any] = {}
    if {"PAC_Modulation_Index", "PAC_Patient_Pooled_MI", "Sharpness", "Peak_to_Peak_uV", "Suppression_Ratio_SR"}.issubset(pat_df.columns):
        psub = pat_df[["PAC_Modulation_Index", "PAC_Patient_Pooled_MI", "PAC_Surrogate_Z", "Sharpness", "Peak_to_Peak_uV", "Suppression_Ratio_SR"]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        if len(psub) >= 10:
            r_sh, p_sh = spearmanr(psub["PAC_Patient_Pooled_MI"], psub["Sharpness"])
            r_sr_raw, p_sr_raw = spearmanr(psub["PAC_Patient_Pooled_MI"], psub["Suppression_Ratio_SR"])
            r_sr_ctrl, p_sr_ctrl = _partial_spearman_rank(
                psub["PAC_Patient_Pooled_MI"].to_numpy(),
                psub["Suppression_Ratio_SR"].to_numpy(),
                psub[["Sharpness", "Peak_to_Peak_uV"]].to_numpy(),
            )
            r_sb_ctrl, p_sb_ctrl = _partial_spearman_rank(
                psub["PAC_Modulation_Index"].to_numpy(),
                psub["Suppression_Ratio_SR"].to_numpy(),
                psub[["Sharpness", "Peak_to_Peak_uV"]].to_numpy(),
            )
            pac_validation = {
                "n_unique_subjects": int(len(psub)),
                "pooled_pac_vs_sharpness_rho": round(float(r_sh), 4),
                "pooled_pac_vs_sharpness_p": float(p_sh),
                "pooled_pac_vs_sr_raw_rho": round(float(r_sr_raw), 4),
                "pooled_pac_vs_sr_raw_p": float(p_sr_raw),
                "pooled_pac_vs_sr_ctrl_sharpness_amp_rho": round(float(r_sr_ctrl), 4),
                "pooled_pac_vs_sr_ctrl_sharpness_amp_p": float(p_sr_ctrl),
                "single_burst_pac_vs_sr_ctrl_sharpness_amp_rho": round(float(r_sb_ctrl), 4),
                "single_burst_pac_vs_sr_ctrl_sharpness_amp_p": float(p_sb_ctrl),
                "note": "Use PAC_Patient_Pooled_MI (zero finite-sample bias); 8s single-burst MI carries finite-sample noise floor ~0.0028.",
            }

    # 1c. Real longitudinal multi-visit trajectories (Base_Patient_ID across distinct dates)
    long_df = compute_longitudinal_progression(df)

    # 2. Key biophysical coupling discoveries
    bio_pairs = [
        ("CWT_Delta_PLV", "Bilateral_Synchrony_BSI"),
        ("PAC_Modulation_Index", "Peak_to_Peak_uV"),
        ("PAC_Surrogate_Z", "Peak_to_Peak_uV"),
        ("Periodicity_Index_PI", "Recording_Stereotypy_R"),
        ("Suppression_Ratio_SR", "Peak_to_Peak_uV"),
        ("HMM_Burnout_Fraction", "CWT_Delta_PLV"),
        ("HMM_Burnout_Fraction", "PAC_Surrogate_Z"),
    ]
    coupling_rows: list[dict[str, Any]] = []
    for a, b in bio_pairs:
        if a in pat_df.columns and b in pat_df.columns:
            sub = pat_df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) >= 5 and sub[a].nunique() >= 2 and sub[b].nunique() >= 2:
                rho, p_v = spearmanr(sub[a], sub[b])
                coupling_rows.append(
                    {
                        "biomarker_a": a,
                        "biomarker_b": b,
                        "n_patients": int(len(sub)),
                        "spearman_rho": round(float(rho), 4),
                        "p_value": float(p_v),
                    }
                )
    coupling_df = pd.DataFrame(coupling_rows)

    # 3. HMM state-switching arousal vs fatigue audit
    hmm_audit = analyze_hmm_state_switching_mechanisms(df)

    # 4. De-identified demographic + optional clinical metadata correlations
    ext_meta = pd.read_csv(clinical_meta_csv) if (clinical_meta_csv and os.path.exists(clinical_meta_csv)) else None
    clin_res = correlate_clinical_metadata(df, metadata_df=ext_meta)

    # 5. Quantitative SSPE vs Non-SSPE Differential Biomarker Atlas
    atlas = build_differential_biomarker_atlas(benchmark_report_path=benchmark_json, cohort_df=df)

    # 6. Universal grammar variance summary
    grammar_summary: dict[str, Any] = {}
    if os.path.exists(grammar_npz):
        g = np.load(grammar_npz, allow_pickle=True)
        if "explained_variance" in g:
            ev = [round(float(x), 3) for x in np.asarray(g["explained_variance"]).ravel()]
            grammar_summary["eigenburst_pc_variance_pct"] = ev

    pac_z_sig_bursts = int((pd.to_numeric(df.get("PAC_Surrogate_Z"), errors="coerce") > 2.0).sum()) if "PAC_Surrogate_Z" in df.columns else 0
    pac_z_sig_pats = int((pd.to_numeric(pat_df.get("PAC_Surrogate_Z"), errors="coerce") > 2.0).sum()) if "PAC_Surrogate_Z" in pat_df.columns else 0
    verdict_counts = (
        pat_df["Recording_Differential_Verdict"].value_counts().to_dict()
        if "Recording_Differential_Verdict" in pat_df.columns
        else {}
    )
    stage_counts = (
        pat_df["Clinical_Jabbour_Stage"].value_counts().to_dict()
        if "Clinical_Jabbour_Stage" in pat_df.columns
        else {}
    )
    cluster_counts = (
        df["Morphology_Cluster"].value_counts().to_dict()
        if "Morphology_Cluster" in df.columns
        else {}
    )
    age_valid = pd.to_numeric(pat_df["Age_Years"], errors="coerce").dropna() if "Age_Years" in pat_df.columns else pd.Series(dtype=float)

    report: dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cohort_overview": {
            "n_bursts": int(len(df)),
            "n_recordings": int(len(pat_all)),
            "n_patients": int(len(pat_df)),
            "n_longitudinal_transitions": int(len(long_df)),
            "n_longitudinal_patients": int(long_df["base_patient_id"].nunique()) if not long_df.empty else 0,
            "median_p_sspe": round(float(df["AI_Confidence"].median()), 4) if "AI_Confidence" in df.columns else None,
            "paz_warning_rate_pct": round(float(100.0 * df["PAZ_Warning"].mean()), 2) if "PAZ_Warning" in df.columns else None,
            "verdict_counts": {str(k): int(v) for k, v in verdict_counts.items()},
            "jabbour_stage_counts": {str(k): int(v) for k, v in stage_counts.items()},
            "burst_cluster_counts": {str(k): int(v) for k, v in cluster_counts.items()},
            "pac_surrogate_z_gt2_bursts": pac_z_sig_bursts,
            "pac_surrogate_z_gt2_bursts_pct": round(100.0 * pac_z_sig_bursts / max(len(df), 1), 2),
            "pac_surrogate_z_gt2_patients": pac_z_sig_pats,
            "n_patients_with_age": int(len(age_valid)),
            "median_age_years": round(float(age_valid.median()), 2) if not age_valid.empty else None,
            **grammar_summary,
        },
        "non_circular_pac_validation": pac_validation,
        "longitudinal_progression": _df_to_records(long_df),
        "endophenotype_omnibus_tests_descriptive": _df_to_records(cluster_tests["omnibus"]),
        "jabbour_stage_omnibus_tests": _df_to_records(stage_tests["omnibus"]),
        "biophysical_couplings": _df_to_records(coupling_df),
        "hmm_state_switching_audit": {
            "n_patients": hmm_audit["n_patients"],
            "n_bursts": hmm_audit["n_bursts"],
            "patients_multistate": hmm_audit["patients_multistate"],
            "patients_all3": hmm_audit["patients_all3"],
            "median_transitions": hmm_audit["median_transitions"],
            "max_transitions": hmm_audit.get("max_transitions", 0),
            "time_drift_summary": hmm_audit["time_drift_summary"],
            "mechanism_verdict": hmm_audit["mechanism_verdict"],
            "transition_matrix": hmm_audit["transition_matrix"].to_dict(),
            "arousal_tests": _df_to_records(hmm_audit["arousal_tests"]),
            "fatigue_tests": _df_to_records(hmm_audit["fatigue_tests"]),
            "temporal_continuity": _df_to_records(hmm_audit.get("temporal_continuity")),
        },
        "clinical_metadata_correlations": {
            "numeric_correlations": _df_to_records(clin_res["numeric_correlations"]),
            "group_comparisons": _df_to_records(clin_res["group_comparisons"]),
        },
        "differential_biomarker_atlas": {
            "cohort_sspe_reference": atlas.get("cohort_sspe_reference", {}),
            "group_summary": _df_to_records(atlas["group_summary_df"]),
            "decision_boundaries": _df_to_records(atlas["boundary_table_df"]),
        },
        "latex_table1": latex_table1,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ov = report["cohort_overview"]
    md_sections = [
        "# SSPE Computational Neurology — Quantitative Research Discoveries & Differential Atlas",
        "",
        f"Generated: `{report['generated_utc']}`",
        "",
        "## 1. Cohort Overview (Deduplicated to Unique Subjects)",
        f"- **Unique Subjects:** `{ov['n_patients']}` (across `{ov['n_recordings']}` recordings; `{ov['n_longitudinal_patients']}` longitudinal multi-visit subjects with `{ov['n_longitudinal_transitions']}` visit pairs) | **Total Radermecker Bursts:** `{ov['n_bursts']:,}`",
        f"- **Median Burst Confidence `P(SSPE)`:** `{ov['median_p_sspe']}` | **PAZ Ambiguity Rate:** `{ov['paz_warning_rate_pct']}%`",
        f"- **Surrogate-Validated PAC (`Z > 2.0`):** `{ov['pac_surrogate_z_gt2_bursts']:,}/{ov['n_bursts']:,}` bursts (`{ov['pac_surrogate_z_gt2_bursts_pct']}%`) across `{ov['pac_surrogate_z_gt2_patients']}/{ov['n_patients']}` unique subjects",
        f"- **De-identified Age Coverage:** `{ov['n_patients_with_age']}` unique subjects (median `{ov['median_age_years']}` years)",
        f"- **Verdicts (Unique Subjects):** `{ov['verdict_counts']}`",
        f"- **Jabbour Stages (Unique Subjects):** `{ov['jabbour_stage_counts']}`",
        "",
        "## 2. Non-Circular Clinical Stage & PAC Validation (Unique Subjects)",
        f"- **Unbiased Patient-Pooled PAC Check:** `Pooled_PAC vs Sharpness` $\\rho={pac_validation.get('pooled_pac_vs_sharpness_rho')}$ ($p={pac_validation.get('pooled_pac_vs_sharpness_p')}$) | `Pooled_PAC vs SR (ctrl Sharpness + Voltage)` $\\rho={pac_validation.get('pooled_pac_vs_sr_ctrl_sharpness_amp_rho')}$ ($p={pac_validation.get('pooled_pac_vs_sr_ctrl_sharpness_amp_p')}$) — *note: 8s single-burst MI carries finite-sample bias (~0.0028 null floor); always use `PAC_Patient_Pooled_MI` & `PAC_Surrogate_Z` for mechanistic claims.*",
        "",
        "### Non-Circular Jabbour Stage Omnibus Tests (Kruskal-Wallis + BH FDR)",
        _md_table(stage_tests["omnibus"]),
        "",
        "### Descriptive GMM Cluster Feature Profiles (note: GMM uses these features — descriptive only)",
        _md_table(cluster_tests["omnibus"]),
        "",
        "## 3. Patient-Level Biophysical Couplings (Unique Subjects, Spearman)",
        _md_table(coupling_df),
        "",
        "## 4. Non-Circular Within-Recording HMM & Temporal Continuity Audit",
        f"- **Mechanism Verdict:** {hmm_audit['mechanism_verdict']}",
        f"- **Multi-State Recordings (≥2 states):** `{hmm_audit['patients_multistate']}/{hmm_audit['n_patients']}` | **All 3 States:** `{hmm_audit['patients_all3']}/{hmm_audit['n_patients']}` | **Median Transitions:** `{hmm_audit['median_transitions']:.1f}`",
        "",
        "### Strictly Exogenous Arousal / Artifact Confounders (Never in HMM)",
        _md_table(hmm_audit["arousal_tests"]),
        "",
        "### Strictly Exogenous Timing / Fatigue Confounders (Never in HMM)",
        _md_table(hmm_audit["fatigue_tests"]),
        "",
        "### Pre-HMM Real-Time Continuity vs. Shuffled-Order Null (Lag-1 Autocorrelation)",
        _md_table(hmm_audit.get("temporal_continuity")),
        "",
        "## 5. De-Identified Demographic & Clinical Metadata Correlations (Unique Subjects + Amplitude Control)",
        "### Numeric Correlations (Spearman + BH FDR + Voltage-Controlled Partial Spearman)",
        _md_table(clin_res["numeric_correlations"]),
        "",
        "### Group Comparisons (Mann-Whitney U + Cliff's Delta + BH FDR)",
        _md_table(clin_res["group_comparisons"]),
        "",
        "## 6. Longitudinal Multi-Visit SSPE Trajectories (De-Identified `Base_Patient_ID`)",
        _md_table(long_df, max_rows=35),
        "",
        "## 7. Quantitative SSPE vs. Non-SSPE Differential Biomarker Boundary Atlas",
        "### Cohort Separation Summary",
        _md_table(atlas["group_summary_df"]),
        "",
        "### Optimal Decision Boundaries (ROC-AUC + 1,000x Bootstrap 95% CIs & Youden Cutoffs)",
        _md_table(atlas["boundary_table_df"]),
        "",
    ]
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_sections))

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SSPE Research Discoveries & Differential Atlas Report.")
    parser.add_argument("--cohort-csv", type=str, default="sspe_cohort_analysis.csv")
    parser.add_argument("--benchmark-json", type=str, default="eval_results/benchmark_neuro_report.json")
    parser.add_argument("--grammar-npz", type=str, default="universal_sspe_grammar.npz")
    parser.add_argument("--clinical-meta-csv", type=str, default=None)
    parser.add_argument("--out-json", type=str, default="eval_results/research_discoveries_report.json")
    parser.add_argument("--out-md", type=str, default="eval_results/research_discoveries_report.md")
    args = parser.parse_args()

    rep = generate_report(
        cohort_csv=args.cohort_csv,
        benchmark_json=args.benchmark_json,
        grammar_npz=args.grammar_npz,
        clinical_meta_csv=args.clinical_meta_csv,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    ov = rep["cohort_overview"]
    print(
        f"Generated research atlas: {ov['n_patients']} patients, {ov['n_bursts']} bursts -> "
        f"{args.out_json} & {args.out_md}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
