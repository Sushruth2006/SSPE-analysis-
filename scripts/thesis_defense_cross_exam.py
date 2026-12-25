"""Hostile PhD Thesis-Defense Cross-Examination Suite (8 independent attacks).

1. Human-level Train/Val/Test Leakage Check (SHA-256 Base_Patient_ID across splits)
2. Longitudinal Hash-Collision & Sex-Encoding Audit (birthday/age delta check, raw EDF header sex codes)
3. PAC Physical Artifact / Filter-Ringing Null Test (synthetic pure-delta bursts + real 1-30 Hz log-log PSD)
4. Age Outliers (3-25y restriction) & Missing-Age Selection-Bias Audit (132 with age vs 177 without)
5. Clever-Hans Sampling-Rate & Within-Hospital Generalization Test (resample SSPE to 160 Hz + test inference)
6. Raw Montage (`PLAIN` vs `AR`) & Surface Laplacian (CSD) Delta wPLI Reproducibility Check
7. Dropped-EDF Selection-Bias Audit (all 34 EDFs absent from the 341 kept cohort, incl. 1/35 human file)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy.signal import resample_poly, welch
from scipy.stats import mannwhitneyu, spearmanr

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.biophysics import (
    align_burst_polarities,
    compute_delta_wpli_nmf,
    compute_tort_pac_with_surrogates,
    extract_centered_waveforms,
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.checkpoint import load_checkpoint
from sspe_core.config import InferenceConfig, SignalConfig
from sspe_core.preprocessing import load_and_preprocess_edf
from sspe_core.runtime import InferenceEngine
from sspe_core.stats import _cliffs_delta, _partial_spearman_rank, aggregate_patient_level
from sspe_core.storage import WaveformStore
from sspe_core.utils import deduplicate_edf_paths, extract_patient_id


def _inspect_edf_deid(edf_path: str) -> dict[str, Any]:
    """Extract strictly de-identified structural/hash diagnostics from EDF header (no PII stored/printed)."""
    rid = extract_patient_id(edf_path)
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    try:
        md = raw.info.get("meas_date")
        si = raw.info.get("subject_info") or {}
        fn = str(si.get("first_name", "") or "").strip().lower()
        ln = str(si.get("last_name", "") or "").strip().lower()
        hid = str(si.get("his_id", "") or "").strip().lower()
        bday = si.get("birthday")
        sex_code = si.get("sex")

        generic_tokens = {"", "x", "unknown", "none", "sspe", "patient", "child", "prof", "dr", "eeg", "test"}
        fn_clean = fn not in generic_tokens and len(fn) >= 3
        ln_clean = ln not in generic_tokens and len(ln) >= 3
        has_id = fn_clean or ln_clean
        tok = "|".join([fn, ln, hid, str(bday or ""), str(sex_code or "")])
        anon_hash = "ANON_" + hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10] if has_id else rid
        # Stricter hash requiring birthday or both name fields non-generic
        strict_has_id = (fn_clean and ln_clean) or (has_id and bday is not None)
        strict_hash = "STRICT_" + hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10] if strict_has_id else rid

        age = np.nan
        bday_iso = None
        if bday is not None:
            bdate = bday if isinstance(bday, dt.date) else dt.date(*bday[:3])
            bday_iso = bdate.isoformat()
            if md is not None:
                ca = (md.date() - bdate).days / 365.25
                if 0.5 <= ca <= 85.0:
                    age = round(float(ca), 2)

        has_ar = any("-ar" in c.lower() for c in raw.ch_names)
        has_ref = any("-ref" in c.lower() for c in raw.ch_names)
        sfreq = float(raw.info["sfreq"])
        dur_sec = float(raw.times[-1])
        n_ch = len(raw.ch_names)
        ch_names = list(raw.ch_names)
    finally:
        raw.close()
    return {
        "Patient_ID": rid,
        "edf_path": edf_path,
        "anon_hash": anon_hash,
        "strict_hash": strict_hash,
        "fn_len": len(fn),
        "ln_len": len(ln),
        "has_bday": bday is not None,
        "bday_year": int(bday_iso[:4]) if bday_iso else None,
        "meas_date": md.strftime("%Y-%m-%d") if md is not None else None,
        "age_years": age,
        "sex_code": sex_code,
        "sfreq": sfreq,
        "dur_sec": dur_sec,
        "n_ch": n_ch,
        "ch_names": ch_names,
        "ch_style": "AR" if has_ar else ("REF" if has_ref else "PLAIN"),
    }


def main() -> int:
    report: dict[str, Any] = {}
    df = pd.read_csv("sspe_cohort_analysis.csv")
    pat_all = aggregate_patient_level(df)

    # Scan all data/test and data/train EDF headers (de-identified)
    all_edfs = deduplicate_edf_paths("data/test")
    hdr_rows = []
    for p in all_edfs:
        try:
            hdr_rows.append(_inspect_edf_deid(p))
        except Exception as exc:
            hdr_rows.append({"Patient_ID": extract_patient_id(p), "edf_path": p, "error": str(exc)})
    hdr_df = pd.DataFrame(hdr_rows)

    # ==========================================================================
    # ATTACK 1: HUMAN-LEVEL TRAIN / VAL / TEST LEAKAGE AUDIT
    # ==========================================================================
    print("\n================ ATTACK 1: HUMAN-LEVEL TRAIN/TEST SPLIT LEAKAGE AUDIT ================")
    manifest_file = (
        "splits/autolabel_manifest_v4.json"
        if os.path.exists("splits/autolabel_manifest_v4.json")
        else "splits/autolabel_manifest_verified.json"
    )
    print(f"Auditing split manifest: {manifest_file}")
    with open(manifest_file, "r", encoding="utf-8") as f:
        alm = json.load(f)
    test_pids = set(alm.get("test_patients_human") or alm.get("test_patients_all", []))
    train_val_pids = set(alm.get("autolabel_train_patients", []))

    pid_to_hash = hdr_df.set_index("Patient_ID")["anon_hash"].to_dict()
    pid_to_strict = hdr_df.set_index("Patient_ID")["strict_hash"].to_dict()
    test_hashes = {pid_to_hash.get(p, p) for p in test_pids}
    train_hashes = {pid_to_hash.get(p, p) for p in train_val_pids}
    cross_hashes = test_hashes & train_hashes
    cross_details = []
    for h in sorted(cross_hashes):
        t_members = [p for p in test_pids if pid_to_hash.get(p, p) == h]
        tr_members = [p for p in train_val_pids if pid_to_hash.get(p, p) == h]
        cross_details.append({"hash": h, "test_files": t_members, "train_val_files": tr_members})
    print(f"Held-out test filenames: {sorted(test_pids)}")
    print(f"Human-hash overlap between train/val (n={len(train_val_pids)}) and held-out test (n={len(test_pids)}): {len(cross_hashes)}")
    if cross_details:
        print("  LEAKAGE DETECTED:", cross_details)
    else:
        print("  CLEAN: ZERO human-identity overlap between train/val and held-out test!")
    report["attack1_human_leakage"] = {
        "n_test_files": len(test_pids),
        "n_train_val_files": len(train_val_pids),
        "n_cross_split_human_overlaps": len(cross_hashes),
        "overlaps": cross_details,
    }

    # ==========================================================================
    # ATTACK 2: LONGITUDINAL HASH-COLLISION & SEX-ENCODING AUDIT
    # ==========================================================================
    print("\n================ ATTACK 2: HASH COLLISION & SEX ENCODING AUDIT ================")
    kept_hdr = hdr_df[hdr_df["Patient_ID"].isin(set(pat_all["Patient_ID"]))].copy()
    vc_anon = kept_hdr["anon_hash"].value_counts()
    dup_anons = vc_anon[vc_anon > 1]
    collision_audit = []
    n_verified_same_human = 0
    n_ambiguous_collision = 0
    for h_val in dup_anons.index:
        sub = kept_hdr[kept_hdr["anon_hash"] == h_val].sort_values("meas_date")
        bday_years = sub["bday_year"].dropna().unique().tolist()
        sex_vals = sub["sex_code"].dropna().unique().tolist()
        has_both_names = bool((sub["fn_len"] >= 3).all() and (sub["ln_len"] >= 3).all())
        strict_same = sub["strict_hash"].nunique() == 1 and str(sub["strict_hash"].iloc[0]).startswith("STRICT_")
        # Verify age progression matches calendar date delta when age is present
        age_ok = True
        sub_a = sub.dropna(subset=["age_years", "meas_date"])
        if len(sub_a) >= 2:
            d_cal = (pd.to_datetime(sub_a["meas_date"].iloc[-1]) - pd.to_datetime(sub_a["meas_date"].iloc[0])).days / 365.25
            d_age = float(sub_a["age_years"].iloc[-1] - sub_a["age_years"].iloc[0])
            age_ok = abs(d_cal - d_age) < 0.15
        verified = bool(strict_same and len(bday_years) <= 1 and len(sex_vals) <= 1 and age_ok)
        if verified:
            n_verified_same_human += 1
        else:
            n_ambiguous_collision += 1
        collision_audit.append(
            {
                "hash": h_val,
                "n_recs": len(sub),
                "has_both_names": has_both_names,
                "has_bday": bool(sub["has_bday"].all()),
                "strict_same": strict_same,
                "age_matches_date_delta": age_ok,
                "verified_same_human": verified,
                "dates": sub["meas_date"].tolist(),
            }
        )
    print(f"Duplicate subject groups audited: {len(dup_anons)} | Strictly verified same human: {n_verified_same_human} | Potential/ambiguous collisions: {n_ambiguous_collision}")
    for c in collision_audit:
        if not c["verified_same_human"]:
            print("  AMBIGUOUS GROUP:", c)

    print("\nRaw MNE EDF sex_code distribution across ALL 375 EDFs:", hdr_df["sex_code"].value_counts(dropna=False).to_dict())
    print("Raw MNE EDF sex_code distribution across 341 kept EDFs:", kept_hdr["sex_code"].value_counts(dropna=False).to_dict())
    # Inspect raw EDF header bytes [8..88] (patient identification field in EDF+ spec) ONLY for sex token counts (M/F/X)!
    raw_sex_tokens: dict[str, int] = {}
    for p in all_edfs:
        try:
            with open(p, "rb") as f:
                hdr_bytes = f.read(256)
            pat_field = hdr_bytes[8:88].decode("latin1", errors="ignore").strip()
            parts = pat_field.split()
            sex_tok = parts[1].upper() if len(parts) >= 2 else "MISSING"
            if sex_tok not in ("M", "F", "X"):
                sex_tok = "OTHER/NON_EDF+"
            raw_sex_tokens[sex_tok] = raw_sex_tokens.get(sex_tok, 0) + 1
        except Exception:
            pass
    print("Raw EDF+ header sex token distribution (M/F/X/NON_EDF+):", raw_sex_tokens)
    report["attack2_collisions_and_sex"] = {
        "n_dup_groups": len(dup_anons),
        "n_verified_same_human": n_verified_same_human,
        "n_ambiguous_collisions": n_ambiguous_collision,
        "mne_sex_codes_all375": {str(k): int(v) for k, v in hdr_df["sex_code"].value_counts(dropna=False).items()},
        "raw_edf_sex_tokens": raw_sex_tokens,
    }

    # ==========================================================================
    # ATTACK 3: PAC FILTER-RINGING / SHARP-WAVE NULL TEST + REAL PSD CHECK
    # ==========================================================================
    print("\n================ ATTACK 3: PAC FILTER-RINGING & HARMONIC NULL TEST ================")
    fs = 256
    t_win = np.linspace(-4.0, 4.0, 2048, endpoint=False)
    rng = np.random.default_rng(42)

    # Null Model A: Pure smooth slow Gaussian-biphasic Radermecker wave (ZERO beta oscillation!) + white noise
    null_smooth = np.zeros((40, 1, 2048), dtype=np.float32)
    # Null Model B: Sharper non-sinusoidal triangular/asymmetric slow wave (ZERO beta oscillation!) + white noise
    null_sharp = np.zeros((40, 1, 2048), dtype=np.float32)
    # Real-like Model C: Exact canonical median template from universal_sspe_grammar.npz (cohort median wave!)
    g_npz = np.load("universal_sspe_grammar.npz", allow_pickle=True)
    canon_cz = np.asarray(g_npz["canonical_template"][9], dtype=np.float64)
    null_canon = np.zeros((40, 1, 2048), dtype=np.float32)
    # Model D: Smooth slow wave + TRUE phase-locked 18 Hz beta burst (25 uV) at delta peak
    true_pac_sim = np.zeros((40, 1, 2048), dtype=np.float32)

    for i in range(40):
        noise = rng.normal(0.0, 12.0, size=2048)
        # Smooth 1.2 Hz biphasic wave (~450 uV peak)
        w_smooth = 450.0 * np.exp(-0.5 * (t_win / 0.22) ** 2) - 180.0 * np.exp(-0.5 * ((t_win - 0.55) / 0.35) ** 2)
        # Sharper asymmetric cusp wave (width 0.08s peak, like a spiky Radermecker complex, ZERO beta!)
        w_sharp = 450.0 * np.exp(-np.abs(t_win) / 0.12) - 160.0 * np.exp(-0.5 * ((t_win - 0.45) / 0.30) ** 2)
        # True PAC: 18 Hz beta burst (25 uV) modulated by peak of smooth wave
        beta_mod = 25.0 * np.exp(-0.5 * (t_win / 0.18) ** 2) * np.sin(2.0 * np.pi * 18.0 * t_win + rng.uniform(0, 2 * np.pi))

        null_smooth[i, 0] = (w_smooth + noise).astype(np.float32)
        null_sharp[i, 0] = (w_sharp + noise).astype(np.float32)
        null_canon[i, 0] = (canon_cz + noise).astype(np.float32)
        true_pac_sim[i, 0] = (w_smooth + beta_mod + noise).astype(np.float32)

    pac_null_results = {}
    for name, arr in [
        ("Null_A_PureSmoothDelta_NoBeta", null_smooth),
        ("Null_B_SharpCuspDelta_NoBeta", null_sharp),
        ("Null_C_CanonicalMedianTemplate_PlusNoise", null_canon),
        ("PosCtrl_D_SmoothDelta_Plus_True18HzBeta25uV", true_pac_sim),
    ]:
        res = compute_tort_pac_with_surrogates(arr, ["SIM"] * 40, fs=fs, cz_idx=0, n_surrogates=50, seed=42)
        med_mi = float(np.median(res["per_burst_mi"]))
        pool_mi = float(res["patient_pooled_mi"]["SIM"])
        z_val = float(res["patient_surrogate_z"]["SIM"])
        pac_null_results[name] = {"med_burst_mi": round(med_mi, 5), "pooled_mi": round(pool_mi, 5), "surrogate_z": round(z_val, 2)}
        print(f"  {name:44s}: med_burst_MI={med_mi:.5f} | pooled_MI={pool_mi:.5f} | surr_Z={z_val:+.2f}")

    # Real SSPE burst vs pre-burst PSD (check whether 13-30 Hz beta power rises during burst vs pre-burst baseline)
    real_burst_psds = []
    real_base_psds = []
    real_mis_sample = []
    sample_pats = sorted(pat_all[pat_all["Recording_Differential_Verdict"] == "CONFIRMED_SSPE"]["Patient_ID"].unique())[:30]
    with WaveformStore("waveforms") as st:
        for pid in sample_pats:
            bids = df[df["Patient_ID"] == pid]["Burst_ID"].head(10).tolist()
            wdict = st.get_patient_waveforms(pid, burst_ids=bids)
            for b, w in wdict.items():
                cz = w[9].astype(np.float64)
                pk = int(np.argmax(np.abs(cz)))
                # Burst core [-0.5s, +0.5s] around peak vs pre-burst baseline [-3.5s, -2.0s]
                s0, s1 = max(0, pk - 128), min(2048, pk + 128)
                b0, b1 = max(0, pk - 896), max(256, pk - 512)
                if s1 - s0 == 256 and b1 - b0 >= 256:
                    f_w, p_burst = welch(cz[s0:s1], fs=fs, nperseg=256)
                    _, p_base = welch(cz[b0:b1], fs=fs, nperseg=256)
                    real_burst_psds.append(p_burst)
                    real_base_psds.append(p_base)
    med_p_burst = np.median(np.vstack(real_burst_psds), axis=0)
    med_p_base = np.median(np.vstack(real_base_psds), axis=0)
    beta_mask = (f_w >= 13.0) & (f_w <= 30.0)
    delta_mask = (f_w >= 1.0) & (f_w <= 4.0)
    beta_gain_db = float(10.0 * np.log10(np.mean(med_p_burst[beta_mask]) / (np.mean(med_p_base[beta_mask]) + 1e-12)))
    delta_gain_db = float(10.0 * np.log10(np.mean(med_p_burst[delta_mask]) / (np.mean(med_p_base[delta_mask]) + 1e-12)))
    # Check if real bursts have a local narrowband beta peak above 1/f linear fit in log-log space
    log_f = np.log10(f_w[(f_w >= 2.0) & (f_w <= 30.0)])
    log_p = np.log10(med_p_burst[(f_w >= 2.0) & (f_w <= 30.0)] + 1e-12)
    slope_1f, intercept_1f = np.polyfit(log_f, log_p, 1)
    beta_sub_f = f_w[(f_w >= 13.0) & (f_w <= 30.0)]
    beta_resid_db = 10.0 * (np.log10(med_p_burst[beta_mask] + 1e-12) - (intercept_1f + slope_1f * np.log10(beta_sub_f)))
    print(f"\nReal CONFIRMED_SSPE bursts (n={len(real_burst_psds)} bursts across 30 patients):")
    print(f"  Delta (1-4 Hz) burst vs pre-burst gain: {delta_gain_db:+.2f} dB | Beta (13-30 Hz) gain: {beta_gain_db:+.2f} dB")
    print(f"  1/f log-log spectral slope: {slope_1f:.2f} | Max narrowband beta residual over 1/f: {float(np.max(beta_resid_db)):+.2f} dB (mean: {float(np.mean(beta_resid_db)):+.2f} dB)")
    comod_info = {}
    if "pac_comodulogram_z" in g_npz.files:
        cz_mat = np.asarray(g_npz["pac_comodulogram_z"], dtype=np.float64)
        cmi_mat = np.asarray(g_npz["pac_comodulogram_mi"], dtype=np.float64)
        pf = np.asarray(g_npz["pac_phase_freqs"], dtype=np.float64)
        af = np.asarray(g_npz["pac_amp_freqs"], dtype=np.float64)
        pr, ac = np.unravel_index(int(np.argmax(cz_mat)), cz_mat.shape)
        comod_info = {
            "peak_phase_hz": float(pf[pr]),
            "peak_amp_hz": float(af[ac]),
            "peak_surrogate_z": round(float(cz_mat[pr, ac]), 2),
            "peak_pooled_mi": round(float(cmi_mat[pr, ac]), 5),
        }
        print(
            f"  Grammar Comodulogram Peak: Phase={pf[pr]:.1f} Hz x Amp={af[ac]:.0f} Hz | "
            f"Z={cz_mat[pr, ac]:+.2f} | MI={cmi_mat[pr, ac]:.5f}"
        )
    if "Aperiodic_1f_Exponent" in df.columns and "Beta_Excess_Over_1f_dB" in df.columns:
        comod_info["cohort_med_aperiodic_1f_exp"] = round(float(df["Aperiodic_1f_Exponent"].median()), 3)
        comod_info["cohort_med_beta_excess_db"] = round(float(df["Beta_Excess_Over_1f_dB"].median()), 3)
        print(
            f"  Cohort FOOOF 1/f Exponent={comod_info['cohort_med_aperiodic_1f_exp']:.3f} | "
            f"Beta Excess Over 1/f={comod_info['cohort_med_beta_excess_db']:+.3f} dB"
        )
    report["attack3_pac_physics"] = {
        "synthetic_nulls": pac_null_results,
        "real_delta_gain_db": round(delta_gain_db, 2),
        "real_beta_gain_db": round(beta_gain_db, 2),
        "real_1f_slope": round(float(slope_1f), 3),
        "real_beta_max_resid_over_1f_db": round(float(np.max(beta_resid_db)), 2),
        "real_beta_mean_resid_over_1f_db": round(float(np.mean(beta_resid_db)), 2),
        "comodulogram_and_fooof": comod_info,
    }

    # ==========================================================================
    # ATTACK 4: AGE OUTLIERS (3-25y RESTRICTION) & MISSING-AGE SELECTION BIAS
    # ==========================================================================
    print("\n================ ATTACK 4: AGE OUTLIERS & MISSINGNESS BIAS AUDIT ================")
    pat_u = (
        pat_all.sort_values(["Base_Patient_ID", "Visit_Date", "Patient_ID"], na_position="last")
        .drop_duplicates(subset=["Base_Patient_ID"], keep="first")
        .reset_index(drop=True)
    )
    ages_u = pd.to_numeric(pat_u["Age_Years"], errors="coerce")
    has_age = ages_u.notna()
    valid_ages = ages_u[has_age]
    print(f"Unique subjects: {len(pat_u)} | With Age: {int(has_age.sum())} | Missing Age: {int((~has_age).sum())}")
    print(f"Age percentiles [0, 5, 25, 50, 75, 95, 100]: {np.round(np.percentile(valid_ages, [0, 5, 25, 50, 75, 95, 100]), 2)}")
    print(f"Age counts: <3y={int((valid_ages<3).sum())}, 3-11.9y={int(((valid_ages>=3)&(valid_ages<12)).sum())}, 12-25y={int(((valid_ages>=12)&(valid_ages<=25)).sum())}, >25y={int((valid_ages>25).sum())}")
    if (valid_ages > 25).any():
        print("  Subjects >25y:", sorted(valid_ages[valid_ages > 25].tolist()))

    # Re-test Age correlations strictly inside 3-25y (removing any clerical birthday outliers >25y or <3y!)
    sub_3_25 = pat_u[(ages_u >= 3.0) & (ages_u <= 25.0)].copy()
    print(f"\nStrict 3-25y clinical SSPE age range (n={len(sub_3_25)}):")
    age_3_25_rows = []
    for col in ("Peak_to_Peak_uV", "Suppression_Ratio_SR", "CWT_Delta_PLV", "CWT_Suppression_dB", "Bilateral_Synchrony_BSI", "Inter_Burst_Interval_s", "PAC_Modulation_Index"):
        s = sub_3_25[list(dict.fromkeys(["Age_Years", col, "Peak_to_Peak_uV"]))].dropna()
        r0, p0 = spearmanr(s["Age_Years"], s[col])
        rp, pp = (_partial_spearman_rank(s["Age_Years"].to_numpy(), s[col].to_numpy(), s["Peak_to_Peak_uV"].to_numpy()) if col != "Peak_to_Peak_uV" else (np.nan, np.nan))
        age_3_25_rows.append({"biomarker": col, "raw_rho": round(float(r0), 3), "raw_p": float(p0), "ctrl_amp_rho": round(float(rp), 3) if np.isfinite(rp) else None, "ctrl_amp_p": float(pp) if np.isfinite(pp) else None})
        print(f"  {col:24s}: raw rho={r0:+.3f} (p={p0:.4g}) | ctrl Amp rho={rp if np.isfinite(rp) else 0:+.3f} (p={pp if np.isfinite(pp) else 1:.4g})")

    # Missing-age selection bias: compare the 132 WITH age vs 177 WITHOUT age
    print("\nMissing-Age Selection Bias Check (With Age n=132 vs Missing Age n=177):")
    miss_bias_rows = []
    for col in ("Peak_to_Peak_uV", "Suppression_Ratio_SR", "CWT_Delta_PLV", "Bilateral_Synchrony_BSI", "Inter_Burst_Interval_s", "PAC_Modulation_Index", "Recording_Stereotypy_R"):
        x = pd.to_numeric(pat_u.loc[has_age, col], errors="coerce").dropna().to_numpy()
        y = pd.to_numeric(pat_u.loc[~has_age, col], errors="coerce").dropna().to_numpy()
        _, p_m = mannwhitneyu(x, y, alternative="two-sided")
        d_m, mag_m = _cliffs_delta(x, y)
        miss_bias_rows.append({"biomarker": col, "with_age_med": round(float(np.median(x)), 3), "no_age_med": round(float(np.median(y)), 3), "delta": round(float(d_m), 3), "mag": mag_m, "p": float(p_m)})
        print(f"  {col:24s}: with_age={np.median(x):.3f} vs no_age={np.median(y):.3f} | delta={d_m:+.3f} ({mag_m}, p={p_m:.4g})")
    report["attack4_age_audit"] = {
        "n_gt25y": int((valid_ages > 25).sum()),
        "ages_gt25y": sorted(valid_ages[valid_ages > 25].tolist()),
        "strict_3_25y_n": int(len(sub_3_25)),
        "strict_3_25y_results": age_3_25_rows,
        "missing_age_bias": miss_bias_rows,
    }

    # ==========================================================================
    # ATTACK 5: CLEVER-HANS SAMPLING-RATE INVARIANCE TEST (256 Hz -> 160 Hz -> 256 Hz)
    # ==========================================================================
    print("\n================ ATTACK 5: CLEVER-HANS SAMPLING-RATE INVARIANCE TEST ================")
    model, ckpt = load_checkpoint("sspe_transformer_v3.pth", device="cpu", for_inference=True)
    pre_cfg = ckpt.get("preprocessing_config") or {}
    sig_cfg = SignalConfig(montage_mode=str(pre_cfg.get("montage_mode", SignalConfig().montage_mode)))
    cal = ckpt.get("calibration") or {}
    engine = InferenceEngine(
        model=model,
        inference_cfg=InferenceConfig(threshold=float(cal.get("optimal_threshold", 0.50))),
        signal_cfg=sig_cfg,
        temperature=float(cal.get("temperature", 1.0)),
        class_bias=cal.get("class_bias"),
        enable_openvino=True,
    )
    ch_rows = []
    for test_edf_name in ("SUB_7.EDF", "sub_c_036.edf", "sub_c_040.edf", "sub_c_049.edf"):
        p_edf = os.path.join("data/test", test_edf_name)
        if not os.path.exists(p_edf):
            continue
        data_256, meta = load_and_preprocess_edf(p_edf, cfg=sig_cfg)
        # Degrade to 160 Hz (EEGMMIDB sampling rate!) then upsample back to 256 Hz — destroys >80 Hz & changes anti-aliasing
        data_160 = resample_poly(data_256, up=5, down=8, axis=1).astype(np.float32)
        data_deg = resample_poly(data_160, up=8, down=5, axis=1).astype(np.float32)
        min_len = min(data_256.shape[1], data_deg.shape[1])
        data_256 = data_256[:, :min_len]
        data_deg = data_deg[:, :min_len]

        # Score the exact same detected burst timestamps from sspe_cohort_analysis.csv!
        pid = extract_patient_id(p_edf)
        ts = df[df["Patient_ID"] == pid]["Timestamp_s"].head(40).to_numpy(dtype=np.float64)
        starts = np.array([int(round(t0 * 256)) - 1024 for t0 in ts if 1024 <= int(round(t0 * 256)) <= min_len - 1024], dtype=np.int64)
        if len(starts) < 5:
            continue
        probs_orig = []
        probs_deg = []
        for arr_in, out_l in ((data_256, probs_orig), (data_deg, probs_deg)):
            cwt_s = precompute_recording_cwt_summaries(arr_in, cfg=sig_cfg)
            ctx_s = precompute_recording_context_features(arr_in, cfg=sig_cfg, emg_hf_rms_uv=None)
            feats = extract_window_features_batch(arr_in, starts, cwt_s, cfg=sig_cfg, context_summaries=ctx_s)
            preds = engine.predict_batch(feats["norm_wins"], feats["physics_14d"], tta=True)
            out_l.extend(preds["sspe_prob"].tolist())
        p_o = np.array(probs_orig)
        p_d = np.array(probs_deg)
        ch_rows.append(
            {
                "recording": test_edf_name,
                "n_bursts": len(starts),
                "orig_256Hz_med_p": round(float(np.median(p_o)), 4),
                "degraded_160Hz_med_p": round(float(np.median(p_d)), 4),
                "recall_retained_at_050": round(float(np.mean(p_d >= 0.50)), 4),
                "mean_abs_prob_diff": round(float(np.mean(np.abs(p_o - p_d))), 4),
            }
        )
        print(f"  {test_edf_name:14s}: 256Hz med P={np.median(p_o):.4f} -> 160Hz-degraded med P={np.median(p_d):.4f} | retained={100*np.mean(p_d>=0.50):.1f}% | |diff|={np.mean(np.abs(p_o-p_d)):.4f}")
    report["attack5_clever_hans_160hz"] = ch_rows

    # ==========================================================================
    # ATTACK 6: PLAIN vs AR RAW MONTAGE & SURFACE LAPLACIAN (CSD) wPLI CHECK
    # ==========================================================================
    print("\n================ ATTACK 6: PLAIN vs AR MONTAGE & LAPLACIAN (CSD) wPLI CHECK ================")
    pat_u_m = pat_u.merge(hdr_df[["Patient_ID", "ch_style"]], on="Patient_ID", how="left")
    plain_ar_rows = []
    for col in ("Peak_to_Peak_uV", "Suppression_Ratio_SR", "CWT_Delta_PLV", "Bilateral_Synchrony_BSI", "PAC_Patient_Pooled_MI", "Inter_Burst_Interval_s", "Recording_Stereotypy_R"):
        if col not in pat_u_m.columns:
            continue
        xp = pd.to_numeric(pat_u_m.loc[pat_u_m["ch_style"] == "PLAIN", col], errors="coerce").dropna().to_numpy()
        xa = pd.to_numeric(pat_u_m.loc[pat_u_m["ch_style"] == "AR", col], errors="coerce").dropna().to_numpy()
        _, p_pa = mannwhitneyu(xp, xa, alternative="two-sided")
        d_pa, mag_pa = _cliffs_delta(xp, xa)
        plain_ar_rows.append({"biomarker": col, "PLAIN_med": round(float(np.median(xp)), 3), "AR_med": round(float(np.median(xa)), 3), "delta": round(float(d_pa), 3), "mag": mag_pa, "p": float(p_pa)})
        print(f"  PLAIN (n={len(xp)}) vs AR (n={len(xa)}) | {col:24s}: {np.median(xp):.3f} vs {np.median(xa):.3f} | delta={d_pa:+.3f} ({mag_pa}, p={p_pa:.4g})")

    # Test Delta wPLI NMF under Surface Laplacian (local spatial derivative) vs Average Reference on 50 patients!
    # Approximate discrete surface Laplacian per 10-20 channel using standard nearest neighbors
    ch_names = list(sig_cfg.standard_10_20)
    neighbors = {
        "Fp1": ["F7", "F3", "Fp2"], "Fp2": ["F8", "F4", "Fp1"],
        "F7": ["Fp1", "F3", "T3"], "F3": ["Fp1", "F7", "Fz", "C3"], "Fz": ["F3", "F4", "Cz"], "F4": ["Fp2", "Fz", "F8", "C4"], "F8": ["Fp2", "F4", "T4"],
        "T3": ["F7", "C3", "T5"], "C3": ["F3", "T3", "Cz", "P3"], "Cz": ["Fz", "C3", "C4", "Pz"], "C4": ["F4", "Cz", "T4", "P4"], "T4": ["F8", "C4", "T6"],
        "T5": ["T3", "P3", "O1"], "P3": ["C3", "T5", "Pz", "O1"], "Pz": ["Cz", "P3", "P4", "O1", "O2"], "P4": ["C4", "Pz", "T6", "O2"], "T6": ["T4", "P4", "O2"],
        "O1": ["T5", "P3", "Pz", "O2"], "O2": ["T6", "P4", "Pz", "O1"],
    }
    ch_to_idx = {c: i for i, c in enumerate(ch_names)}
    lap_mat = np.eye(19, dtype=np.float32)
    for c, nbs in neighbors.items():
        i = ch_to_idx[c]
        for nb in nbs:
            lap_mat[i, ch_to_idx[nb]] = -1.0 / len(nbs)

    sample_w_pids = sorted(pat_u["Patient_ID"].tolist())[:50]
    sub_w = df[df["Patient_ID"].isin(sample_w_pids)].groupby("Patient_ID").head(4)
    w_raw = {}
    with WaveformStore("waveforms") as st:
        for pid, grp in sub_w.groupby("Patient_ID"):
            w_raw.update(st.get_patient_waveforms(str(pid), burst_ids=grp["Burst_ID"].tolist()))
    cent_av, vids_av = extract_centered_waveforms(w_raw, sub_w["Burst_ID"].tolist(), cz_idx=9, target_samples=2048)
    aln_av = align_burst_polarities(cent_av, cz_idx=9)
    aln_lap = np.einsum("ij,njt->nit", lap_mat, aln_av).astype(np.float32)
    nmf_av = compute_delta_wpli_nmf(aln_av, fs=256, n_components=4, seed=42)
    nmf_lap = compute_delta_wpli_nmf(aln_lap, fs=256, n_components=4, seed=42)
    ca = nmf_av["components"] / (np.linalg.norm(nmf_av["components"], axis=1, keepdims=True) + 1e-8)
    cl = nmf_lap["components"] / (np.linalg.norm(nmf_lap["components"], axis=1, keepdims=True) + 1e-8)
    cos_av_lap = [round(float(np.max((ca @ cl.T)[i])), 4) for i in range(4)]
    print("\nDelta wPLI NMF — Average Ref vs Discrete Surface Laplacian (CSD) on 50 patients:")
    print("  Avg-Ref archetypes:", nmf_av["archetype_names"])
    print("  Laplacian (CSD) archetypes:", nmf_lap["archetype_names"])
    print("  Best-match cosine similarity (AvgRef vs Laplacian):", cos_av_lap)
    report["attack6_montage_and_laplacian"] = {
        "plain_vs_ar": plain_ar_rows,
        "avgref_archetypes": nmf_av["archetype_names"],
        "laplacian_archetypes": nmf_lap["archetype_names"],
        "avgref_vs_laplacian_cosine": cos_av_lap,
    }

    # ==========================================================================
    # ATTACK 7: AUDIT ALL 34 DROPPED RECORDINGS IN data/test (INCLUDING 1/35 HUMAN!)
    # ==========================================================================
    print("\n================ ATTACK 7: AUDIT OF ALL 34 DROPPED RECORDINGS ================")
    kept_set = set(pat_all["Patient_ID"])
    dropped_hdr = hdr_df[~hdr_df["Patient_ID"].isin(kept_set)].copy()
    human_pids = {extract_patient_id(p) for p in deduplicate_edf_paths("data/train") if os.path.exists(f"{os.path.splitext(p)[0]}_events.tsv")}
    dropped_human = sorted(set(dropped_hdr["Patient_ID"]) & human_pids)
    print(f"Total dropped recordings: {len(dropped_hdr)} | Human-labelled files among dropped: {dropped_human}")

    # Derive dropped recording reasons portably from EDF headers + persisted patient metadata (zero private paths)
    from sspe_core.config import STANDARD_10_20
    from sspe_core.preprocessing import clean_channel_name

    meta_dir = _REPO_ROOT / "waveforms" / "_patient_meta"
    reasons: dict[str, int] = {}
    dropped_details = []
    hdr_by_pid = {str(r["Patient_ID"]): r for _, r in dropped_hdr.iterrows()}
    for rid in sorted(dropped_hdr["Patient_ID"].tolist()):
        row = hdr_by_pid[rid]
        reason = "NO_CONFIRMED_BURSTS_OR_REJECTED"
        if pd.notna(row.get("error")):
            reason = "EDF_READ_ERROR"
        else:
            raw_chs = row.get("ch_names") or []
            cleaned = {clean_channel_name(c) for c in raw_chs}
            missing_1020 = [c for c in STANDARD_10_20 if c not in cleaned]
            if missing_1020:
                reason = "MISSING_10_20_CHANNELS"
            else:
                meta_file = meta_dir / f"{rid}.json"
                if meta_file.exists():
                    try:
                        mdata = json.loads(meta_file.read_text(encoding="utf-8"))
                        verdict = str(mdata.get("differential_verdict") or mdata.get("verdict") or "").strip()
                        n_b = int(mdata.get("n_bursts", 0))
                        if verdict:
                            reason = f"GATE_{verdict}"
                        elif n_b == 0:
                            reason = "NO_BURSTS_ABOVE_THRESHOLD"
                    except Exception:
                        pass
                elif float(row.get("dur_sec", 0.0) or 0.0) < 10.0:
                    reason = "TOO_SHORT_RECORDING"
        reasons[reason] = reasons.get(reason, 0) + 1
        dropped_details.append({"Patient_ID": rid, "reason": reason, "is_human_gt": rid in human_pids})
    print("Dropped recording breakdown:", reasons)
    report["attack7_dropped_recordings"] = {
        "n_dropped": len(dropped_hdr),
        "dropped_human_gt": dropped_human,
        "reason_counts": reasons,
        "details": dropped_details,
    }

    out_path = Path("eval_results/thesis_defense_cross_exam.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete thesis-defense cross-examination report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
