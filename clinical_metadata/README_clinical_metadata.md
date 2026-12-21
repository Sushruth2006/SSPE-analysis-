# Clinical Metadata Template (De-Identified)

**File:** `clinical_metadata_template.csv` (320 unique de-identified SSPE patients)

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
   .\.venv\Scripts\python.exe scripts\link_clinical_metadata.py
   ```
   This automatically validates formatting, merges with patient-level EEG biomarkers, computes Spearman $\rho$, Kruskal-Wallis $H$, and Benjamini-Hochberg FDR $q$-values, and writes `eval_results/clinical_metadata_linkage_report.md`.
