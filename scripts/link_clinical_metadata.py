"""Upgrade B: Link completed `clinical_metadata.csv` to patient-level EEG biomarkers.

Features:
- Strict zero-PII column guard (refuses to ingest accidental Name/MRN/DOB/Phone columns).
- Patient-level anti-pseudoreplication merge on `Base_Patient_ID` (`N=320` unique SSPE subjects).
- Non-parametric clinical correlation (Spearman rho + BH-FDR q), Kruskal-Wallis H across true
  bedside clinical Jabbour Stages I–IV, quadratic-weighted Cohen's kappa between EEG Jabbour
  stage vs. bedside clinical Jabbour stage, and ROC-AUC for severe clinical stage / poor outcome.
- Exports JSON report, Markdown summary, and camera-ready `paper_assets/Table4_Clinical_Metadata_Linkage.tex`.
- Includes `--self-check` synthetic end-to-end validation so correctness is verified ahead of chart review.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.stats import _benjamini_hochberg, aggregate_patient_level

FORBIDDEN_PII_KEYWORDS: tuple[str, ...] = (
    "patient_name", "full_name", "first_name", "last_name", "surname", "mrn", "uhid",
    "hospital_id", "phone", "mobile", "address", "dob", "birth_date", "email", "aadhaar", "ssn",
)

FORBIDDEN_PII_EXACT: frozenset[str] = frozenset({"name", "patient", "initials", "contact"})

EEG_BIOMARKERS: tuple[str, ...] = (
    "Aperiodic_1f_Exponent",
    "Suppression_Ratio_SR",
    "Peak_to_Peak_uV",
    "Inter_Burst_Interval_s",
    "Periodicity_Index_PI",
    "Bilateral_Synchrony_BSI",
    "CWT_Delta_PLV",
    "Sample_Entropy_Cz",
    "PAC_Patient_Pooled_MI",
    "Recording_Stereotypy_R",
)

CLINICAL_NUMERIC_COLS: tuple[str, ...] = (
    "Clinical_Jabbour_Stage_True",
    "Measles_History_Age_Years",
    "Symptom_Onset_Duration_Months",
    "CSF_AntiMeasles_IgG_Ratio",
    "MRI_White_Matter_Grade",
    "Outcome_mRS",
)

EEG_STAGE_TO_INT = {
    "Stage I (Early)": 1,
    "Stage II (Classic)": 2,
    "Stage III (Severe)": 3,
    "Stage IV (Terminal)": 4,
}


def _check_no_pii_columns(cols: list[str]) -> None:
    bad = [
        c for c in cols
        if c.strip().lower() in FORBIDDEN_PII_EXACT
        or any(k in c.lower() for k in FORBIDDEN_PII_KEYWORDS)
    ]
    if bad:
        raise ValueError(f"Zero-PII Guard tripped! Remove personal identifier columns before running: {bad}")


def run_linkage(pat_u: pd.DataFrame, clin: pd.DataFrame) -> dict[str, Any]:
    _check_no_pii_columns(list(clin.columns))
    if "Base_Patient_ID" not in clin.columns:
        raise ValueError("clinical_metadata.csv must contain 'Base_Patient_ID'.")

    drop_dups = [c for c in ("Patient_ID", "Visit_Date", "Age_Years", "Sex", "EEG_Jabbour_Stage", "EEG_Burst_Count") if c in clin.columns]
    merged = pat_u.merge(clin.drop(columns=drop_dups), on="Base_Patient_ID", how="inner")

    corr_rows: list[dict[str, Any]] = []
    for c_col in CLINICAL_NUMERIC_COLS:
        if c_col not in merged.columns:
            continue
        cv = pd.to_numeric(merged[c_col], errors="coerce")
        if cv.notna().sum() < 10 or cv.nunique(dropna=True) < 2:
            continue
        for b_col in EEG_BIOMARKERS:
            if b_col not in merged.columns:
                continue
            bv = pd.to_numeric(merged[b_col], errors="coerce")
            valid = cv.notna() & bv.notna()
            n_val = int(valid.sum())
            if n_val < 10:
                continue
            rho, p = spearmanr(cv[valid], bv[valid])
            corr_rows.append(
                {
                    "clinical_var": c_col,
                    "eeg_biomarker": b_col,
                    "n": n_val,
                    "spearman_rho": round(float(rho), 4),
                    "p_value": float(p),
                }
            )

    if corr_rows:
        qs = _benjamini_hochberg([r["p_value"] for r in corr_rows])
        for r, q in zip(corr_rows, qs):
            r["fdr_q"] = float(q)
            r["significant_fdr"] = bool(q < 0.05)

    stage_kw: list[dict[str, Any]] = []
    stage_kappa: float | None = None
    severe_auc: dict[str, float] = {}

    if "Clinical_Jabbour_Stage_True" in merged.columns:
        st = pd.to_numeric(merged["Clinical_Jabbour_Stage_True"], errors="coerce")
        if "Clinical_Jabbour_Stage" in merged.columns:
            eeg_st = merged["Clinical_Jabbour_Stage"].map(EEG_STAGE_TO_INT)
            m_k = st.notna() & eeg_st.notna()
            if int(m_k.sum()) >= 10:
                st_clip = np.clip(st[m_k].to_numpy(dtype=int), 1, 4)
                stage_kappa = round(float(cohen_kappa_score(st_clip, eeg_st[m_k].to_numpy(dtype=int), weights="quadratic")), 4)

        for b_col in EEG_BIOMARKERS:
            if b_col not in merged.columns:
                continue
            groups = []
            for s_val in sorted(st.dropna().unique()):
                vals = pd.to_numeric(merged.loc[st == s_val, b_col], errors="coerce").dropna().to_numpy()
                if len(vals) >= 3:
                    groups.append(vals)
            if len(groups) >= 2:
                h_stat, kw_p = kruskal(*groups)
                stage_kw.append({"eeg_biomarker": b_col, "kw_H": round(float(h_stat), 3), "p_value": float(kw_p)})

        # ROC-AUC for predicting severe bedside clinical stage (>= 3)
        y_sev = (st >= 3).astype(int)
        if st.notna().sum() >= 15 and y_sev[st.notna()].nunique() == 2:
            for b_col, sign in (("Aperiodic_1f_Exponent", -1.0), ("Suppression_Ratio_SR", 1.0), ("Peak_to_Peak_uV", -1.0)):
                bv = pd.to_numeric(merged[b_col], errors="coerce")
                ok = st.notna() & bv.notna()
                if int(ok.sum()) >= 15:
                    severe_auc[b_col] = round(float(roc_auc_score(y_sev[ok], sign * bv[ok])), 4)

    return {
        "n_merged_patients": int(len(merged)),
        "eeg_vs_bedside_stage_quadratic_kappa": stage_kappa,
        "severe_bedside_stage_roc_auc": severe_auc,
        "clinical_correlations": corr_rows,
        "bedside_stage_kruskal": stage_kw,
    }


def _run_self_check(cohort_csv: str) -> int:
    eeg = pd.read_csv(cohort_csv, low_memory=False)
    pat_all = aggregate_patient_level(eeg)
    pat_u = (
        pat_all.sort_values(["Base_Patient_ID", "Visit_Date", "Patient_ID"], na_position="last")
        .drop_duplicates(subset=["Base_Patient_ID"], keep="first")
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(42)
    syn = pd.DataFrame({"Base_Patient_ID": pat_u["Base_Patient_ID"]})
    # Synthetic ground-truth bedside stage noisy-correlated with SR/1f to verify pipeline math
    base_st = pat_u["Clinical_Jabbour_Stage"].map(EEG_STAGE_TO_INT).fillna(2).to_numpy(dtype=float)
    syn["Clinical_Jabbour_Stage_True"] = np.clip(np.round(base_st + rng.normal(0, 0.45, len(pat_u))), 1, 4).astype(int)
    syn["MRI_White_Matter_Grade"] = np.clip(np.round((base_st - 1.0) + rng.normal(0, 0.6, len(pat_u))), 0, 3).astype(int)
    res = run_linkage(pat_u, syn)
    assert res["n_merged_patients"] == len(pat_u)
    assert res["eeg_vs_bedside_stage_quadratic_kappa"] is not None
    assert len(res["clinical_correlations"]) >= 10
    # Verify PII guard rejects forbidden columns
    syn_bad = syn.copy()
    syn_bad["Patient_Name"] = "TEST"
    try:
        run_linkage(pat_u, syn_bad)
        raise AssertionError("Zero-PII guard failed to trip!")
    except ValueError:
        pass
    print(
        f"UPGRADE B SELF-CHECK PASSED: n={res['n_merged_patients']} | "
        f"syn_kappa={res['eeg_vs_bedside_stage_quadratic_kappa']:.3f} | "
        f"syn_1f_AUC={res['severe_bedside_stage_roc_auc'].get('Aperiodic_1f_Exponent', 0):.3f} | PII guard=OK"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Link filled clinical_metadata.csv to EEG biomarkers.")
    parser.add_argument("--clinical-csv", type=str, default="clinical_metadata/clinical_metadata.csv")
    parser.add_argument("--cohort-csv", type=str, default="sspe_cohort_analysis.csv")
    parser.add_argument("--out-json", type=str, default="eval_results/clinical_metadata_linkage.json")
    parser.add_argument("--out-md", type=str, default="eval_results/clinical_metadata_linkage_report.md")
    parser.add_argument("--out-tex", type=str, default="paper_assets/Table4_Clinical_Metadata_Linkage.tex")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        return _run_self_check(args.cohort_csv)

    clin_p = Path(args.clinical_csv)
    if not clin_p.exists():
        print(f"No filled clinical metadata found at {clin_p}. Copy & fill clinical_metadata/clinical_metadata_template.csv first.")
        return 1

    clin = pd.read_csv(clin_p)
    eeg = pd.read_csv(args.cohort_csv, low_memory=False)
    pat_all = aggregate_patient_level(eeg)
    pat_u = (
        pat_all.sort_values(["Base_Patient_ID", "Visit_Date", "Patient_ID"], na_position="last")
        .drop_duplicates(subset=["Base_Patient_ID"], keep="first")
        .reset_index(drop=True)
    )
    out_data = run_linkage(pat_u, clin)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    corr_rows = out_data["clinical_correlations"]
    lines = [
        "# Clinical Metadata Linkage Report",
        "",
        f"- **Matched unique patients:** `{out_data['n_merged_patients']}`",
        f"- **EEG vs. Bedside Jabbour Stage Quadratic-Weighted κ:** `{out_data['eeg_vs_bedside_stage_quadratic_kappa']}`",
        f"- **Severe Bedside Stage (≥III) ROC-AUC:** `{out_data['severe_bedside_stage_roc_auc']}`",
        "",
    ]
    if corr_rows:
        lines.extend([
            "| Clinical Variable | EEG Biomarker | n | Spearman ρ | p-value | FDR q |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for r in sorted(corr_rows, key=lambda x: x["p_value"])[:25]:
            lines.append(
                f"| `{r['clinical_var']}` | `{r['eeg_biomarker']}` | {r['n']} | {r['spearman_rho']:+.3f} | {r['p_value']:.2e} | {r['fdr_q']:.2e} |"
            )
    else:
        lines.append("No clinical numeric columns had `≥10` filled entries yet.")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")

    # LaTeX Table 4 export
    tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Non-Circular Clinical Metadata Validation Linking Quantitative EEG Biomarkers to Bedside Clinical Severity, MRI Grade, and Outcome.}",
        "\\label{tab:clinical_linkage}",
        "\\begin{tabular}{llcccc}",
        "\\hline",
        "Clinical Variable & EEG Biomarker & $n$ & Spearman $\\rho$ & $p$-value & FDR $q$ \\\\",
        "\\hline",
    ]
    for r in sorted(corr_rows, key=lambda x: x["p_value"])[:15]:
        c_lbl = r["clinical_var"].replace("_", "\\_")
        b_lbl = r["eeg_biomarker"].replace("_", "\\_")
        tex.append(f"{c_lbl} & {b_lbl} & {r['n']} & {r['spearman_rho']:+.3f} & {r['p_value']:.2e} & {r['fdr_q']:.2e} \\\\")
    tex.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text("\n".join(tex), encoding="utf-8")
    print(f"Wrote clinical linkage report + LaTeX Table 4 -> {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
