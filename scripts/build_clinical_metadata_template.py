"""Upgrade B: Generate a de-identified `clinical_metadata_template.csv` matching the SSPE cohort.

Contains zero patient names/PII — only `Base_Patient_ID`, `Visit_Date`, `Age_Years`, `Sex`,
and blank standardized clinical columns for neurologists to fill from chart review.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main() -> int:
    cohort_csv = _REPO_ROOT / "sspe_cohort_analysis.csv"
    out_dir = _REPO_ROOT / "clinical_metadata"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cohort_csv, low_memory=False)
    rec_meta = (
        df.groupby("Patient_ID", sort=True)
        .agg(
            Base_Patient_ID=("Base_Patient_ID", "first"),
            Visit_Date=("Visit_Date", "first"),
            Age_Years=("Age_Years", "first"),
            Sex=("Sex", "first"),
            EEG_Jabbour_Stage=("Clinical_Jabbour_Stage", lambda s: s.mode().iloc[0] if not s.mode().empty else ""),
            EEG_Burst_Count=("Burst_ID", "count"),
        )
        .reset_index()
    )

    # Unique patient-level template (easier for neurologists to fill once per subject)
    pat_meta = (
        rec_meta.sort_values(["Base_Patient_ID", "Visit_Date", "Patient_ID"], na_position="last")
        .drop_duplicates(subset=["Base_Patient_ID"], keep="first")
        .reset_index(drop=True)
    )

    blank_cols = [
        "Clinical_Jabbour_Stage_True",   # 1, 2, 3, or 4 (bedside neurologist staging)
        "Dyken_Criteria_Met",            # Yes / No / Probable
        "Measles_History_Age_Years",     # Numeric age of acute measles infection
        "Symptom_Onset_Duration_Months", # Months from first symptom to this EEG
        "CSF_AntiMeasles_IgG_Ratio",     # CSF:serum IgG ratio / titer
        "CSF_Pleocytosis_or_Protein",    # Normal / Elevated
        "MRI_White_Matter_Grade",        # 0=Normal, 1=Mild/Focal, 2=Moderate, 3=Severe/Diffuse/Atrophy
        "MRI_Basal_Ganglia_Thalamus",    # 0=No, 1=Yes
        "Treatment_Regimen",             # None / Isoprinosine / Interferon / Combined / Other
        "Followup_Months",               # Numeric months followed after this EEG
        "Outcome_mRS",                   # 0-6 modified Rankin Scale (6 = deceased)
        "Clinical_Notes",                # Short de-identified notes (NO names, phone numbers, MRNs!)
    ]
    for col in blank_cols:
        pat_meta[col] = ""

    template_path = out_dir / "clinical_metadata_template.csv"
    pat_meta.to_csv(template_path, index=False)

    guide_md = f"""# Clinical Metadata Template (De-Identified)

**File:** `clinical_metadata_template.csv` ({len(pat_meta)} unique de-identified SSPE patients)

> **Privacy Rule:** Do **NOT** type patient names, hospital MRNs, phone numbers, or addresses into this file. Keep all rows keyed only by `Base_Patient_ID`.

## Column Dictionary

| Column | Allowed / Recommended Values | Why It Strengthens the Paper |
|---|---|---|
| `Clinical_Jabbour_Stage_True` | `1`, `2`, `3`, or `4` (true bedside stage) | Validates whether EEG biomarkers (`1/f` exponent, `SR`, `BSI`) track **real bedside clinical severity** (non-circular!). |
| `Dyken_Criteria_Met` | `Yes` / `No` / `Probable` | Confirms gold-standard SSPE diagnosis for TRIPOD+AI & STARD compliance. |
| `Measles_History_Age_Years` | Numeric (e.g., `1.5`) | Tests whether earlier measles infection predicts steeper `1/f` flattening. |
| `Symptom_Onset_Duration_Months` | Numeric (e.g., `6`) | Tests true disease-duration progression independent of patient age. |
| `CSF_AntiMeasles_IgG_Ratio` | Numeric titer or ratio | Correlates viral CNS immune burden with Radermecker burst dynamics. |
| `MRI_White_Matter_Grade` | `0`=Normal, `1`=Mild, `2`=Moderate, `3`=Severe | Links EEG `1/f` / `SR` / `BSI` directly to structural white-matter injury. |
| `MRI_Basal_Ganglia_Thalamus` | `0`=No, `1`=Yes | Tests subcortical pacemaker hypothesis (`Cz` dipole + periodic IBI). |
| `Treatment_Regimen` | `None` / `Isoprinosine` / `Interferon` / `Combined` | Controls for medication/treatment effects. |
| `Followup_Months` & `Outcome_mRS` | Numeric (`0–6` mRS) | Enables **prognostic survival/outcome modeling** (huge IEEE TBME / Neurology boost). |

## How to Run the Analysis Once Filled
1. Save your completed spreadsheet as `clinical_metadata/clinical_metadata.csv`.
2. Run:
   ```powershell
   .\\.venv\\Scripts\\python.exe scripts\\link_clinical_metadata.py
   ```
   This automatically validates formatting, merges with patient-level EEG biomarkers, computes Spearman $\\rho$, Kruskal-Wallis $H$, and Benjamini-Hochberg FDR $q$-values, and writes `eval_results/clinical_metadata_linkage_report.md`.
"""
    (out_dir / "README_clinical_metadata.md").write_text(guide_md, encoding="utf-8")
    print(f"Created de-identified clinical metadata template ({len(pat_meta)} patients) -> {template_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
