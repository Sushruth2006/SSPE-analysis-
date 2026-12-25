"""Six-pillar peer-review stress test for SSPE cohort findings.

Audits:
1. Duplicate-patient / pseudoreplication check (de-identified header hash + filename stems)
2. Age-split confounder check (recording year, orig sfreq, montage, skull-thickness voltage partial correlations)
3. PAC circularity & sharp-wave harmonic confounder audit (non-PAC GMM, Jabbour stage, Sharpness/Voltage partial corr)
4. HMM state-switching circularity & temporal autocorrelation / permutation test (real vs shuffled time)
5. Delta wPLI NMF hub split-half reproducibility & diffuse vs focal spatial structure
6. Differential biomarker atlas 2000x bootstrap 95% CIs + audit of the 26 suppressed recordings in data/test
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr, wilcoxon
from sklearn.decomposition import NMF
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.stats import aggregate_patient_level, _benjamini_hochberg, _cliffs_delta
from sspe_core.utils import (
    compute_deidentified_subject_hash,
    deduplicate_edf_paths,
    extract_patient_id,
)


def _partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> tuple[float, float]:
    """Rank-based partial Spearman correlation of x and y controlling for covariates."""
    rx = pd.Series(x).rank().to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64)
    rc = np.column_stack([pd.Series(covariates[:, j]).rank().to_numpy(dtype=np.float64) for j in range(covariates.shape[1])])
    X = np.column_stack([np.ones(len(rx)), rc])
    bx, _, _, _ = np.linalg.lstsq(X, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X, ry, rcond=None)
    res_x = rx - X @ bx
    res_y = ry - X @ by
    rho, p = spearmanr(res_x, res_y)
    return float(rho), float(p)


def main() -> int:
    df = pd.read_csv("sspe_cohort_analysis.csv")
    pat = aggregate_patient_level(df)
    edfs = deduplicate_edf_paths("data/test")

    report: dict[str, Any] = {}

    # ==========================================================================
    # PILLAR 1: DUPLICATE PATIENT / PSEUDOREPLICATION & RECORDING METADATA AUDIT
    # ==========================================================================
    print("\n================ PILLAR 1: DUPLICATE PATIENT & HEADER METADATA AUDIT ================")
    edf_meta_rows = []
    for p in edfs:
        rec_id = extract_patient_id(p)
        try:
            raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
            try:
                md = raw.info.get("meas_date")
                si = raw.info.get("subject_info") or {}
                strict_hash = compute_deidentified_subject_hash(si, fallback_id=None)
                has_real_id = strict_hash is not None
                subj_hash = strict_hash or f"anon_{rec_id}"
                has_ar = any("-ar" in c.lower() for c in raw.ch_names)
                has_ref = any("-ref" in c.lower() for c in raw.ch_names)
                bday = si.get("birthday")
                age = np.nan
                if md is not None and bday is not None:
                    bdate = bday.date() if isinstance(bday, dt.datetime) else (bday if isinstance(bday, dt.date) else dt.date(*bday[:3]))
                    ca = (md.date() - bdate).days / 365.25
                    if 0.5 <= ca <= 85.0:
                        age = round(float(ca), 2)
                orig_sfreq = float(raw.info["sfreq"])
                dur_sec = float(raw.times[-1])
                n_ch = len(raw.ch_names)
            finally:
                raw.close()
            edf_meta_rows.append(
                {
                    "Patient_ID": rec_id,
                    "subj_hash": subj_hash,
                    "has_real_id": has_real_id,
                    "year": int(md.year) if md is not None else np.nan,
                    "orig_sfreq": orig_sfreq,
                    "dur_sec": dur_sec,
                    "ch_style": "AR" if has_ar else ("REF" if has_ref else "PLAIN"),
                    "n_ch": n_ch,
                    "hdr_age": age,
                    "is_sub_c_s": rec_id.lower().startswith("sub_c_s_"),
                }
            )
        except Exception as exc:
            edf_meta_rows.append({"Patient_ID": rec_id, "error": str(exc)})

    hdr_df = pd.DataFrame(edf_meta_rows)
    pat_m = pat.merge(hdr_df, on="Patient_ID", how="left")

    # Check numeric overlap between sub_c_XXX and sub_c_s_XXX
    c_nums = {re.sub(r"^sub_c_", "", pid.lower()) for pid in pat["Patient_ID"] if re.match(r"^sub_c_\d+$", pid.lower())}
    cs_nums = {re.sub(r"^sub_c_s_", "", pid.lower()) for pid in pat["Patient_ID"] if re.match(r"^sub_c_s_\d+$", pid.lower())}
    num_overlap = sorted(c_nums & cs_nums)

    # Check duplicate subject hashes among kept 341 recordings
    hash_counts = pat_m.loc[pat_m["has_real_id"] == True, "subj_hash"].value_counts()
    dup_hashes = hash_counts[hash_counts > 1]
    n_unique_humans_est = int(pat_m["subj_hash"].nunique())
    n_repeat_recs = int(len(pat_m) - n_unique_humans_est)

    print(f"Kept recordings: {len(pat_m)} | Unique subject hashes: {n_unique_humans_est} | Potential repeat recordings: {n_repeat_recs}")
    print(f"Duplicate subject hashes (>1 rec): {len(dup_hashes)} unique subjects accounting for {int(dup_hashes.sum())} recordings")
    print(f"Numeric stem overlap between sub_c_XXX and sub_c_s_XXX: {len(num_overlap)} ({num_overlap[:10]})")
    print(f"Channel naming styles in kept {len(pat_m)}:", pat_m["ch_style"].value_counts().to_dict())
    print("Orig sfreq distribution:", pat_m["orig_sfreq"].round(1).value_counts().to_dict())

    report["pillar1_duplicates"] = {
        "n_kept_recordings": int(len(pat_m)),
        "n_unique_subject_hashes": n_unique_humans_est,
        "n_repeat_recordings": n_repeat_recs,
        "n_subjects_with_repeats": int(len(dup_hashes)),
        "sub_c_vs_sub_c_s_num_overlap": len(num_overlap),
        "ch_style_counts": {str(k): int(v) for k, v in pat_m["ch_style"].value_counts().items()},
        "orig_sfreq_counts": {str(k): int(v) for k, v in pat_m["orig_sfreq"].round(1).value_counts().items()},
    }

    # Check whether the 21 repeat-subject hashes have distinct Visit_Dates (true longitudinal follow-ups!)
    long_pairs_n = 0
    long_day_spans = []
    for h_val in dup_hashes.index:
        sub_h = pat_m.loc[pat_m["subj_hash"] == h_val].dropna(subset=["Visit_Date"]).sort_values("Visit_Date")
        dates_u = pd.to_datetime(sub_h["Visit_Date"], errors="coerce").dropna().drop_duplicates().sort_values()
        if len(dates_u) >= 2:
            span_d = float((dates_u.iloc[-1] - dates_u.iloc[0]).total_seconds() / 86400.0)
            if span_d >= 1.0:
                long_pairs_n += 1
                long_day_spans.append(span_d)
    print(
        f"Repeat subjects with distinct Visit_Dates (>=1 day apart): {long_pairs_n}/{len(dup_hashes)}"
        + (f" (median span={np.median(long_day_spans):.1f} days, max={np.max(long_day_spans):.1f} days)" if long_day_spans else "")
    )
    report["pillar1_duplicates"]["repeat_subjects_distinct_dates"] = long_pairs_n
    report["pillar1_duplicates"]["repeat_span_days_median"] = round(float(np.median(long_day_spans)), 1) if long_day_spans else 0.0

    # Deduplicated 1-row-per-unique-human dataset (earliest recording per subject hash)
    pat_unique = pat_m.sort_values(["subj_hash", "Visit_Date", "Patient_ID"]).drop_duplicates(subset=["subj_hash"], keep="first").reset_index(drop=True)
    print(f"Strictly deduplicated unique-human cohort size: {len(pat_unique)} (with valid age: {int(pat_unique['Age_Years'].notna().sum())})")

    # ==========================================================================
    # PILLAR 2: AGE-SPLIT CONFOUNDER & VOLTAGE-SCALING AUDIT
    # ==========================================================================
    print("\n================ PILLAR 2: AGE-SPLIT CONFOUNDER & SCALE-INVARIANCE AUDIT ================")
    age_sub = pat_unique.dropna(subset=["Age_Years"]).copy()
    print(f"Unique humans with Age_Years: n={len(age_sub)} | Pediatric <12y: {int((age_sub['Age_Years']<12).sum())} | Adol/Adult >=12y: {int((age_sub['Age_Years']>=12).sum())}")
    r_yr, p_yr = spearmanr(age_sub["Age_Years"], age_sub["year"], nan_policy="omit")
    r_sf, p_sf = spearmanr(age_sub["Age_Years"], age_sub["orig_sfreq"], nan_policy="omit")
    print(f"Confounder check -> Age vs Year: rho={r_yr:+.3f} (p={p_yr:.4g}) | Age vs Orig_sfreq: rho={r_sf:+.3f} (p={p_sf:.4g})")
    print("Age group x ch_style crosstab:\n", pd.crosstab(age_sub["Age_Years"] >= 12.0, age_sub["ch_style"]))

    age_audit_rows = []
    pac_col = "PAC_Patient_Pooled_MI" if ("PAC_Patient_Pooled_MI" in pat_unique.columns and pat_unique["PAC_Patient_Pooled_MI"].abs().max() > 1e-9) else "PAC_Modulation_Index"
    age_metrics = [
        ("Peak_to_Peak_uV", "Voltage-dependent"),
        ("Suppression_Ratio_SR", "Fixed-15uV voltage-dependent"),
        ("Aperiodic_1f_Exponent", "SCALE-INVARIANT (log-log slope)"),
        ("HMM_Burnout_Fraction", "Uses Amp + SR"),
        ("Inter_Burst_Interval_s", "SCALE-INVARIANT"),
        (pac_col, "SCALE-INVARIANT (unbiased pooled PAC)"),
        ("Relative_Amplitude_SNR", "SCALE-INVARIANT"),
        ("CWT_Suppression_dB", "SCALE-INVARIANT (dB ratio)"),
        ("CWT_Delta_PLV", "SCALE-INVARIANT (phase)"),
        ("PreBurst_Vigilance_Ratio", "SCALE-INVARIANT (band ratio)"),
        ("Sample_Entropy_Cz", "SCALE-INVARIANT (r=0.2*std)"),
        ("Relative_Delta_Ratio", "SCALE-INVARIANT"),
        ("Bilateral_Synchrony_BSI", "SCALE-INVARIANT (Double-Banana)"),
        ("Periodicity_Index_PI", "SCALE-INVARIANT"),
    ]
    for col, scale_tag in age_metrics:
        if col not in age_sub.columns:
            continue
        need_cols = list(dict.fromkeys(["Age_Years", col, "Peak_to_Peak_uV", "year", "orig_sfreq"]))
        s = age_sub[need_cols].apply(pd.to_numeric, errors="coerce").dropna()
        raw_rho, raw_p = spearmanr(s["Age_Years"], s[col])
        part_tech_rho, part_tech_p = _partial_spearman(
            s["Age_Years"].to_numpy(), s[col].to_numpy(), s[["year", "orig_sfreq"]].to_numpy()
        )
        if col != "Peak_to_Peak_uV":
            part_amp_rho, part_amp_p = _partial_spearman(
                s["Age_Years"].to_numpy(), s[col].to_numpy(), s[["Peak_to_Peak_uV", "year", "orig_sfreq"]].to_numpy()
            )
        else:
            part_amp_rho, part_amp_p = np.nan, np.nan
        age_audit_rows.append(
            {
                "biomarker": col,
                "scale_type": scale_tag,
                "n_unique": int(len(s)),
                "raw_rho": round(float(raw_rho), 3),
                "raw_p": float(raw_p),
                "ctrl_year_fs_rho": round(float(part_tech_rho), 3),
                "ctrl_year_fs_p": float(part_tech_p),
                "ctrl_amp_year_fs_rho": round(float(part_amp_rho), 3) if np.isfinite(part_amp_rho) else None,
                "ctrl_amp_year_fs_p": float(part_amp_p) if np.isfinite(part_amp_p) else None,
            }
        )
    age_audit_df = pd.DataFrame(age_audit_rows)
    print(age_audit_df.to_string(index=False))
    report["pillar2_age_confounders"] = {
        "n_unique_with_age": int(len(age_sub)),
        "age_vs_year_rho": round(float(r_yr), 4),
        "age_vs_year_p": float(p_yr),
        "age_vs_sfreq_rho": round(float(r_sf), 4),
        "age_vs_sfreq_p": float(p_sf),
        "biomarker_tests": age_audit_rows,
    }

    # ==========================================================================
    # PILLAR 3: PAC CIRCULARITY & SHARP-WAVE HARMONIC LEAKAGE AUDIT
    # ==========================================================================
    print("\n================ PILLAR 3: PAC CIRCULARITY & SHARP-WAVE HARMONIC AUDIT ================")
    # 3a. PAC vs NON-CIRCULAR Jabbour Stage (which never uses PAC!) on unique humans (unbiased pooled PAC)
    grp_vals = [
        pat_unique.loc[pat_unique["Clinical_Jabbour_Stage"] == st, pac_col].dropna().to_numpy()
        for st in ("Stage I (Early)", "Stage II (Classic)", "Stage III (Severe)")
    ]
    kw_jab, p_jab = kruskal(*[g for g in grp_vals if len(g) > 0])
    jab_meds = {
        st: round(float(np.median(v)), 5)
        for st, v in zip(("Stage I (Early)", "Stage II (Classic)", "Stage III (Severe)"), grp_vals)
        if len(v) > 0
    }
    print(f"NON-CIRCULAR Jabbour Stage vs {pac_col} (unique n={len(pat_unique)}): KW={kw_jab:.2f}, p={p_jab:.4g}, medians={jab_meds}")

    # 3b. Fit a strictly PAC-FREE GMM (only Voltage, IBI, PI, SR, BSI) and test PAC across those independent clusters
    pac_free_cols = ["Peak_to_Peak_uV", "Inter_Burst_Interval_s", "Periodicity_Index_PI", "Suppression_Ratio_SR", "Bilateral_Synchrony_BSI"]
    pf_sub = pat_unique[pac_free_cols + [pac_col, "PAC_Surrogate_Z", "Sharpness"]].apply(pd.to_numeric, errors="coerce").dropna()
    X_pf = (pf_sub[pac_free_cols].to_numpy() - pf_sub[pac_free_cols].mean().to_numpy()) / (pf_sub[pac_free_cols].std().to_numpy() + 1e-8)
    gmm_pf = GaussianMixture(n_components=3, random_state=42, n_init=10).fit_predict(X_pf)
    pf_groups = [pf_sub[pac_col].to_numpy()[gmm_pf == k] for k in range(3)]
    kw_pf, p_pf = kruskal(*pf_groups)
    print(f"STRICTLY PAC-FREE GMM (3 clusters on Amp/IBI/PI/SR/BSI) vs {pac_col}: KW={kw_pf:.2f}, p={p_pf:.4g}, meds={[round(float(np.median(g)),5) for g in pf_groups]}")

    # 3c. Sharp-Wave Harmonic Confounder Check (Kramer 2008 / Jensen 2016)
    pac_sub = pat_unique[[pac_col, "PAC_Surrogate_Z", "Sharpness", "Peak_to_Peak_uV", "Suppression_Ratio_SR", "CWT_Delta_PLV", "Relative_Delta_Ratio"]].apply(pd.to_numeric, errors="coerce").dropna()
    r_sh, p_sh = spearmanr(pac_sub[pac_col], pac_sub["Sharpness"])
    r_amp, p_amp = spearmanr(pac_sub[pac_col], pac_sub["Peak_to_Peak_uV"])
    r_sr, p_sr = spearmanr(pac_sub[pac_col], pac_sub["Suppression_Ratio_SR"])
    r_sr_ctrl, p_sr_ctrl = _partial_spearman(
        pac_sub[pac_col].to_numpy(),
        pac_sub["Suppression_Ratio_SR"].to_numpy(),
        pac_sub[["Sharpness", "Peak_to_Peak_uV"]].to_numpy(),
    )
    r_sh_z, p_sh_z = spearmanr(pac_sub["PAC_Surrogate_Z"], pac_sub["Sharpness"])
    # Also check Age vs PAC controlling for Sharpness + Peak_to_Peak_uV!
    age_pac = age_sub[["Age_Years", pac_col, "Sharpness", "Peak_to_Peak_uV"]].apply(pd.to_numeric, errors="coerce").dropna()
    r_age_pac_ctrl, p_age_pac_ctrl = _partial_spearman(
        age_pac["Age_Years"].to_numpy(),
        age_pac[pac_col].to_numpy(),
        age_pac[["Sharpness", "Peak_to_Peak_uV"]].to_numpy(),
    )
    print(f"Sharp-wave harmonic check -> PAC_MI vs Sharpness: rho={r_sh:+.3f} (p={p_sh:.4g}) | PAC_Z vs Sharpness: rho={r_sh_z:+.3f} (p={p_sh_z:.4g})")
    print(f"  PAC_MI vs Peak_to_Peak_uV: rho={r_amp:+.3f} (p={p_amp:.4g})")
    print(f"  PAC_MI vs SR: raw rho={r_sr:+.3f} (p={p_sr:.4g}) | controlling for Sharpness+Amp: rho={r_sr_ctrl:+.3f} (p={p_sr_ctrl:.4g})")
    print(f"  Age vs PAC_MI controlling for Sharpness+Amp: rho={r_age_pac_ctrl:+.3f} (p={p_age_pac_ctrl:.4g})")

    report["pillar3_pac_audit"] = {
        "non_circular_jabbour_kw": round(float(kw_jab), 3),
        "non_circular_jabbour_p": float(p_jab),
        "jabbour_pac_medians": jab_meds,
        "pac_free_gmm_kw": round(float(kw_pf), 3),
        "pac_free_gmm_p": float(p_pf),
        "pac_mi_vs_sharpness_rho": round(float(r_sh), 4),
        "pac_mi_vs_sharpness_p": float(p_sh),
        "pac_z_vs_sharpness_rho": round(float(r_sh_z), 4),
        "pac_z_vs_sharpness_p": float(p_sh_z),
        "pac_mi_vs_sr_raw_rho": round(float(r_sr), 4),
        "pac_mi_vs_sr_ctrl_sharp_amp_rho": round(float(r_sr_ctrl), 4),
        "pac_mi_vs_sr_ctrl_sharp_amp_p": float(p_sr_ctrl),
        "age_vs_pac_ctrl_sharp_amp_rho": round(float(r_age_pac_ctrl), 4),
        "age_vs_pac_ctrl_sharp_amp_p": float(p_age_pac_ctrl),
    }

    # ==========================================================================
    # PILLAR 4: HMM STATE-SWITCHING CIRCULARITY & TEMPORAL PERMUTATION TEST
    # ==========================================================================
    print("\n================ PILLAR 4: HMM CIRCULARITY & TEMPORAL PERMUTATION AUDIT ================")
    # Check lag-1 & lag-3 autocorrelation of raw burst amplitude, SR, PAC, and GMM Ordinal_Rank vs shuffled null!
    rng = np.random.default_rng(42)
    lag1_real: dict[str, list[float]] = {c: [] for c in ("Ordinal_Rank", "Peak_to_Peak_uV", "Suppression_Ratio_SR", "PAC_Modulation_Index", "PreBurst_Vigilance_Ratio")}
    lag1_shuf: dict[str, list[float]] = {c: [] for c in lag1_real}
    same_next_real: list[float] = []
    same_next_shuf: list[float] = []

    for pid, grp in df.sort_values(["Patient_ID", "Timestamp_s"]).groupby("Patient_ID", sort=False):
        if len(grp) < 15:
            continue
        # Raw GMM Ordinal_Rank (BEFORE sticky HMM smoothing!) temporal persistence
        ord_seq = grp["Ordinal_Rank"].to_numpy(dtype=np.int64)
        if len(np.unique(ord_seq)) >= 2:
            same_next_real.append(float(np.mean(ord_seq[1:] == ord_seq[:-1])))
            shuf_rates = []
            for _ in range(50):
                perm = rng.permutation(ord_seq)
                shuf_rates.append(float(np.mean(perm[1:] == perm[:-1])))
            same_next_shuf.append(float(np.mean(shuf_rates)))
        for col in lag1_real:
            v = pd.to_numeric(grp[col], errors="coerce").to_numpy(dtype=np.float64)
            v = v[np.isfinite(v)]
            if len(v) >= 15 and np.std(v[:-1]) > 1e-8 and np.std(v[1:]) > 1e-8:
                r1 = float(np.corrcoef(v[:-1], v[1:])[0, 1])
                if np.isfinite(r1):
                    shuf_rs = []
                    for _ in range(25):
                        perm_v = rng.permutation(v)
                        if np.std(perm_v[:-1]) > 1e-8 and np.std(perm_v[1:]) > 1e-8:
                            rs = float(np.corrcoef(perm_v[:-1], perm_v[1:])[0, 1])
                            if np.isfinite(rs):
                                shuf_rs.append(rs)
                    if shuf_rs:
                        lag1_real[col].append(r1)
                        lag1_shuf[col].append(float(np.mean(shuf_rs)))

    _, p_persist = wilcoxon(np.asarray(same_next_real) - np.asarray(same_next_shuf), alternative="greater", zero_method="wilcox")
    print(f"RAW GMM (pre-HMM!) same-state-next-burst rate across {len(same_next_real)} multi-state patients:")
    print(f"  Real chronological order: median={np.median(same_next_real):.3f} vs Shuffled null: median={np.median(same_next_shuf):.3f} (paired Wilcoxon p={p_persist:.4g})")
    lag_summary = {}
    for col in lag1_real:
        med_r = float(np.median(lag1_real[col]))
        med_s = float(np.median(lag1_shuf[col]))
        _, p_l = wilcoxon(np.asarray(lag1_real[col]) - np.asarray(lag1_shuf[col]), alternative="greater", zero_method="wilcox")
        lag_summary[col] = {"n_pats": len(lag1_real[col]), "real_lag1_r": round(med_r, 3), "shuf_lag1_r": round(med_s, 3), "p": float(p_l)}
        print(f"  Lag-1 autocorr {col:25s}: real={med_r:+.3f} vs null={med_s:+.3f} (paired p={p_l:.4g})")

    # Strictly EXOGENOUS (non-HMM!) features comparing Classic vs Burnout within multi-state patients
    exog_cols = ["PreBurst_Vigilance_Ratio", "EMG_HF_Ratio", "Frontal_EOG_Ratio", "Spatial_Generality", "Electrode_Pop_Ratio", "Macro_Periodicity_4_16s", "Fast_Rhythmicity_05_35hz"]
    exog_rows = []
    for col in exog_cols:
        if col not in df.columns:
            continue
        diffs = []
        for pid, grp in df.groupby("Patient_ID"):
            c_v = pd.to_numeric(grp.loc[grp["HMM_Ordinal_Rank"] == 0, col], errors="coerce").dropna()
            d_v = pd.to_numeric(grp.loc[grp["HMM_Ordinal_Rank"] >= 1, col], errors="coerce").dropna()
            if len(c_v) >= 3 and len(d_v) >= 3:
                diffs.append((float(c_v.median()), float(d_v.median())))
        if len(diffs) >= 10:
            c_arr = np.array([x[0] for x in diffs])
            d_arr = np.array([x[1] for x in diffs])
            delta, mag = _cliffs_delta(d_arr, c_arr)
            _, p_e = wilcoxon(d_arr - c_arr, alternative="two-sided", zero_method="wilcox")
            exog_rows.append({"exog_feature": col, "n_paired_pats": len(diffs), "classic_med": round(float(np.median(c_arr)), 4), "degraded_med": round(float(np.median(d_arr)), 4), "cliffs_delta": round(float(delta), 3), "mag": mag, "p": float(p_e)})
    print("\nStrictly EXOGENOUS (non-HMM!) patient-paired shifts (Degraded vs Classic):")
    print(pd.DataFrame(exog_rows).to_string(index=False))

    report["pillar4_hmm_audit"] = {
        "raw_gmm_persistence_real_median": round(float(np.median(same_next_real)), 4),
        "raw_gmm_persistence_null_median": round(float(np.median(same_next_shuf)), 4),
        "raw_gmm_persistence_p": float(p_persist),
        "lag1_autocorrelations": lag_summary,
        "exogenous_patient_paired_tests": exog_rows,
    }

    # ==========================================================================
    # PILLAR 5: DELTA wPLI HUB SPLIT-HALF REPRODUCIBILITY AUDIT
    # ==========================================================================
    print("\n================ PILLAR 5: DELTA wPLI SPLIT-HALF REPRODUCIBILITY ================")
    # Test NMF component stability on Delta_Connectivity_A1..A4 patient distributions across split halves
    # AND direct split-half NMF on 171-pair wPLI from stratified waveforms across 100 patients (50 vs 50)
    from sspe_core.storage import WaveformStore
    from sspe_core.biophysics import compute_delta_wpli_nmf, extract_centered_waveforms, align_burst_polarities

    uniq_pids = sorted(pat_unique["Patient_ID"].tolist())
    rng_sp = np.random.default_rng(123)
    perm_pids = rng_sp.permutation(uniq_pids)
    half_a_pids = set(perm_pids[:80].tolist())
    half_b_pids = set(perm_pids[80:160].tolist())

    def _sample_wpli_nmf(target_pids: set[str]) -> dict[str, Any]:
        sub_df = df[df["Patient_ID"].isin(target_pids)].groupby("Patient_ID").head(4)
        bids = sub_df["Burst_ID"].tolist()
        waves = {}
        with WaveformStore("waveforms") as st:
            for pid, g in sub_df.groupby("Patient_ID"):
                got = st.get_patient_waveforms(str(pid), burst_ids=g["Burst_ID"].tolist())
                waves.update(got)
        cent, vids = extract_centered_waveforms(waves, bids, cz_idx=9, target_samples=2048)
        aln = align_burst_polarities(cent, cz_idx=9)
        return compute_delta_wpli_nmf(aln, fs=256, n_components=4, seed=42)

    nmf_a = _sample_wpli_nmf(half_a_pids)
    nmf_b = _sample_wpli_nmf(half_b_pids)
    comp_a = nmf_a["components"]
    comp_b = nmf_b["components"]
    # Cosine similarity matrix between Split A (4x171) and Split B (4x171)
    na = comp_a / (np.linalg.norm(comp_a, axis=1, keepdims=True) + 1e-8)
    nb = comp_b / (np.linalg.norm(comp_b, axis=1, keepdims=True) + 1e-8)
    cos_mat = na @ nb.T
    best_match_cos = [round(float(np.max(cos_mat[i])), 4) for i in range(cos_mat.shape[0])]
    # Sparsity / peak-to-mean ratio of components (check if localized hub vs broad global network)
    peak_to_med_a = [round(float(np.max(comp_a[i]) / (np.median(comp_a[i]) + 1e-8)), 2) for i in range(comp_a.shape[0])]
    print("Split-Half A (80 patients) archetypes:", nmf_a["archetype_names"])
    print("Split-Half B (80 patients) archetypes:", nmf_b["archetype_names"])
    print("Best-match cosine similarity (Split A vs Split B components):", best_match_cos)
    print("Component peak-to-median weight ratio (hub localization):", peak_to_med_a)
    report["pillar5_wpli_reproducibility"] = {
        "split_a_archetypes": nmf_a["archetype_names"],
        "split_b_archetypes": nmf_b["archetype_names"],
        "best_match_cosine_sim": best_match_cos,
        "peak_to_median_ratio": peak_to_med_a,
    }

    # ==========================================================================
    # PILLAR 6: DIFFERENTIAL ATLAS 2000x BOOTSTRAP 95% CIs & SUPPRESSED EDF AUDIT
    # ==========================================================================
    print("\n================ PILLAR 6: BOOTSTRAP CIs & SUPPRESSED-EDF AUDIT ================")
    with open("eval_results/benchmark_neuro_report.json", "r", encoding="utf-8") as f:
        bm = json.load(f)
    sspe_recs = bm["held_out_sspe"]["recordings"]
    non_recs = bm["held_out_non_sspe"]["recordings"]
    y_all = np.array([1] * len(sspe_recs) + [0] * len(non_recs))

    boot_rows = []
    for feat, higher in [("sspe_score", True), ("recording_stereotypy_r", True), ("mimic_score", False)]:
        vals = np.array(
            [float(r.get(feat, np.nan)) for r in sspe_recs] + [float(r.get(feat, np.nan)) for r in non_recs],
            dtype=np.float64,
        )
        score = vals if higher else -vals
        auc_obs = float(roc_auc_score(y_all, score))
        aucs = []
        for _ in range(2000):
            idx_b = rng.integers(0, len(y_all), size=len(y_all))
            if len(np.unique(y_all[idx_b])) < 2:
                continue
            aucs.append(float(roc_auc_score(y_all[idx_b], score[idx_b])))
        lo, hi = float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))
        boot_rows.append({"feature": feat, "roc_auc": round(auc_obs, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)})
        print(f"  {feat:25s}: ROC-AUC = {auc_obs:.4f} [95% CI: {lo:.4f}, {hi:.4f}]")

    # Audit the recordings in data/test that were NOT in the 341 kept cohort
    kept_set = set(pat["Patient_ID"].tolist())
    meta_dir = Path("waveforms/_patient_meta")
    missing_from_341 = [extract_patient_id(p) for p in edfs if extract_patient_id(p) not in kept_set]
    suppressed_has_meta = [rid for rid in missing_from_341 if (meta_dir / f"{rid}.json").exists()]
    skipped_no_meta = [rid for rid in missing_from_341 if not (meta_dir / f"{rid}.json").exists()]
    print(f"\nMissing from {len(pat)} kept cohort: {len(missing_from_341)} total")
    print(f"  Skipped due to missing 10-20 channels (no meta): {len(skipped_no_meta)} -> {skipped_no_meta}")
    print(f"  Suppressed by differential gate / 0 bursts (has meta): {len(suppressed_has_meta)} -> {suppressed_has_meta[:15]}")

    report["pillar6_bootstrap_and_suppressed"] = {
        "bootstrap_roc_auc_ci95": boot_rows,
        "n_skipped_incomplete_montage": len(skipped_no_meta),
        "skipped_incomplete_files": skipped_no_meta,
        "n_suppressed_by_gate_or_empty": len(suppressed_has_meta),
        "suppressed_files": suppressed_has_meta,
    }

    out_path = Path("eval_results/validation_stress_test.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full stress-test audit to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
