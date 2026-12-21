"""Ground-truth data reliability audit: AI compneuro outputs vs Neurologist TSVs + 32k-burst QC.

Checks:
1. Direct comparison on all 35 human-annotated EDFs (AI compneuro.py vs exact neurologist timestamps):
   - Inter-Burst Interval (median IBI, MAE, relative bias, Spearman rho)
   - Periodicity Index (PI)
   - All core biophysical biomarkers (Peak_to_Peak_uV, SR, BSI, CWT_Delta_PLV, CWT_Suppression_dB,
     Relative_Delta_Ratio, Spectral_Entropy, PAC_Modulation_Index, Sample_Entropy_Cz)
2. Full 32,178-burst QC in sspe_cohort_analysis.csv:
   - NMS 3.0s floor pile-up rate (IBI < 3.5s, < 4.0s)
   - Extreme voltage outliers (> 2500 uV, > 5000 uV)
   - NaNs / Infs / impossible values
   - Why OLS trendlines plunged toward 0 in Tab 1 Disease Progression plot
3. Sensitivity analysis: do all key discoveries replicate strictly on ultra-clean CONFIRMED_SSPE
   unique subjects (excluding all POSSIBLE_ATYPICAL_SSPE)?
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.biophysics import (
    align_burst_polarities,
    compute_sample_entropy_numba,
    compute_tort_pac_with_surrogates,
    extract_centered_waveforms,
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.config import SignalConfig
from sspe_core.preprocessing import load_and_preprocess_edf, parse_bids_events
from sspe_core.staging import compute_periodicity_index
from sspe_core.stats import _partial_spearman_rank, aggregate_patient_level
from sspe_core.utils import deduplicate_edf_paths, extract_patient_id


def main() -> int:
    cfg = SignalConfig()
    df = pd.read_csv("sspe_cohort_analysis.csv")
    pat_all = aggregate_patient_level(df)

    # ==========================================================================
    # PART 1: AI COMPNEURO vs NEUROLOGIST GROUND TRUTH (35 HUMAN-ANNOTATED EDFs)
    # ==========================================================================
    print("\n================ PART 1: AI vs NEUROLOGIST GROUND TRUTH (35 EDFs) ================")
    train_edfs = deduplicate_edf_paths("data/train")
    paired = []
    for edf_path in train_edfs:
        stem = os.path.splitext(edf_path)[0]
        tsv_path = f"{stem}_events.tsv"
        if os.path.exists(tsv_path):
            paired.append((extract_patient_id(edf_path), edf_path, tsv_path))

    gt_rows: list[dict[str, Any]] = []
    for pid, edf_path, tsv_path in paired:
        ev = parse_bids_events(tsv_path)
        sspe_ev = ev[ev["label"] == 0].sort_values("onset")
        if len(sspe_ev) < 2:
            continue
        ai_sub = df[df["Patient_ID"] == pid].sort_values("Timestamp_s")
        if ai_sub.empty:
            continue

        # Human GT timestamps & active-span slice of AI bursts (same time span neurologist reviewed!)
        gt_times = sspe_ev["onset"].to_numpy(dtype=np.float64)
        t_start_span = max(0.0, float(gt_times[0]) - 2.0)
        t_end_span = float(gt_times[-1]) + 2.0

        gt_ibis = np.diff(gt_times)
        # Filter true consecutive IBIs (ignore long unannotated breaks > 30s in partially annotated files)
        gt_ibis_clean = gt_ibis[(gt_ibis >= 1.5) & (gt_ibis <= 30.0)]
        gt_med_ibi = float(np.median(gt_ibis_clean)) if len(gt_ibis_clean) > 0 else np.nan
        gt_pi = (
            float(np.median(compute_periodicity_index(gt_ibis_clean)))
            if len(gt_ibis_clean) >= 2
            else np.nan
        )

        # AI IBI both across full recording AND strictly inside the human-annotated time span
        ai_full_ibis = pd.to_numeric(ai_sub["Inter_Burst_Interval_s"], errors="coerce").dropna().to_numpy()
        ai_full_ibis = ai_full_ibis[(ai_full_ibis >= 1.5) & (ai_full_ibis <= 30.0)]
        ai_full_med_ibi = float(np.median(ai_full_ibis)) if len(ai_full_ibis) > 0 else np.nan
        ai_full_pi = float(pd.to_numeric(ai_sub["Periodicity_Index_PI"], errors="coerce").median())

        ai_span = ai_sub[(ai_sub["Timestamp_s"] >= t_start_span) & (ai_sub["Timestamp_s"] <= t_end_span)]
        ai_span_ibis = np.diff(ai_span["Timestamp_s"].to_numpy(dtype=np.float64)) if len(ai_span) >= 2 else np.array([])
        ai_span_ibis = ai_span_ibis[(ai_span_ibis >= 1.5) & (ai_span_ibis <= 30.0)]
        ai_span_med_ibi = float(np.median(ai_span_ibis)) if len(ai_span_ibis) > 0 else np.nan
        ai_span_pi = (
            float(np.median(compute_periodicity_index(ai_span_ibis)))
            if len(ai_span_ibis) >= 2
            else np.nan
        )

        # Extract exact biomarkers at HUMAN GT burst centers for apples-to-apples comparison
        data_uv, meta = load_and_preprocess_edf(edf_path, cfg=cfg)
        n_samp = data_uv.shape[1]
        win_len = cfg.window_samples
        half_w = win_len // 2
        gt_starts = []
        for t0 in gt_times:
            s_idx = int(round(t0 * cfg.fs)) - half_w
            if 0 <= s_idx and s_idx + win_len <= n_samp:
                gt_starts.append(s_idx)

        gt_feat_meds: dict[str, float] = {}
        if len(gt_starts) >= 2:
            cwt_s = precompute_recording_cwt_summaries(data_uv, cfg=cfg)
            ctx_s = precompute_recording_context_features(data_uv, cfg=cfg, emg_hf_rms_uv=meta.get("emg_hf_rms_uv"))
            feats = extract_window_features_batch(
                data_uv, np.asarray(gt_starts, dtype=np.int64), cwt_s, cfg=cfg, context_summaries=ctx_s
            )
            p14 = feats["physics_14d"]
            gt_feat_meds["Peak_to_Peak_uV"] = float(np.median(feats["burst_peak_to_peak_uv"]))
            gt_feat_meds["Suppression_Ratio_SR"] = float(np.median(feats["suppression_ratio_sr"]))
            gt_feat_meds["Bilateral_Synchrony_BSI"] = float(np.median(feats["bsi"]))
            gt_feat_meds["Relative_Delta_Ratio"] = float(np.median(p14[:, 2]))
            gt_feat_meds["Spectral_Entropy"] = float(np.median(p14[:, 3]))
            gt_feat_meds["CWT_Delta_PLV"] = float(np.median(p14[:, 6]))
            gt_feat_meds["CWT_Suppression_dB"] = float(np.median(p14[:, 7]))
            # PAC & SampleEn directly on human GT waveforms
            w_dict = {f"g_{i}": feats["raw_wins"][i] for i in range(len(gt_starts))}
            cent, vids = extract_centered_waveforms(w_dict, list(w_dict.keys()), cz_idx=9, target_samples=win_len)
            if len(vids) >= 2:
                aln = align_burst_polarities(cent, cz_idx=9)
                pac_r = compute_tort_pac_with_surrogates(aln, [pid] * len(vids), fs=cfg.fs, cz_idx=9, n_surrogates=0)
                se_r = compute_sample_entropy_numba(aln[:, 9, :])
                gt_feat_meds["PAC_Modulation_Index"] = float(np.median(pac_r["per_burst_mi"]))
                gt_feat_meds["Sample_Entropy_Cz"] = float(np.median(se_r))

        row = {
            "Patient_ID": pid,
            "n_gt": len(gt_times),
            "n_ai_span": len(ai_span),
            "n_ai_full": len(ai_sub),
            "gt_med_ibi": gt_med_ibi,
            "ai_span_med_ibi": ai_span_med_ibi,
            "ai_full_med_ibi": ai_full_med_ibi,
            "gt_pi": gt_pi,
            "ai_span_pi": ai_span_pi,
            "ai_full_pi": ai_full_pi,
            "verdict": str(ai_sub["Recording_Differential_Verdict"].iloc[0]),
            "stereo_r": float(ai_sub["Recording_Stereotypy_R"].iloc[0]),
        }
        for k, v in gt_feat_meds.items():
            row[f"gt_{k}"] = v
            row[f"ai_{k}"] = float(pd.to_numeric(ai_sub[k], errors="coerce").median()) if k in ai_sub.columns else np.nan
            row[f"ai_span_{k}"] = float(pd.to_numeric(ai_span[k], errors="coerce").median()) if (k in ai_span.columns and len(ai_span) > 0) else np.nan
        gt_rows.append(row)

    gt_df = pd.DataFrame(gt_rows)
    print(f"Matched {len(gt_df)}/35 human-annotated recordings in sspe_cohort_analysis.csv\n")

    # Summary comparison table across all biomarkers
    comp_rows = []
    # IBI comparisons
    for label, gcol, acol in [
        ("IBI (s) [Active Span]", "gt_med_ibi", "ai_span_med_ibi"),
        ("IBI (s) [Full Rec vs GT]", "gt_med_ibi", "ai_full_med_ibi"),
        ("Periodicity Index (PI) [Active Span]", "gt_pi", "ai_span_pi"),
        ("Periodicity Index (PI) [Full Rec]", "gt_pi", "ai_full_pi"),
        ("Peak_to_Peak_uV", "gt_Peak_to_Peak_uV", "ai_Peak_to_Peak_uV"),
        ("Suppression_Ratio_SR (%)", "gt_Suppression_Ratio_SR", "ai_Suppression_Ratio_SR"),
        ("Bilateral_Synchrony_BSI", "gt_Bilateral_Synchrony_BSI", "ai_Bilateral_Synchrony_BSI"),
        ("CWT_Delta_PLV", "gt_CWT_Delta_PLV", "ai_CWT_Delta_PLV"),
        ("CWT_Suppression_dB", "gt_CWT_Suppression_dB", "ai_CWT_Suppression_dB"),
        ("Relative_Delta_Ratio", "gt_Relative_Delta_Ratio", "ai_Relative_Delta_Ratio"),
        ("Spectral_Entropy", "gt_Spectral_Entropy", "ai_Spectral_Entropy"),
        ("PAC_Modulation_Index", "gt_PAC_Modulation_Index", "ai_PAC_Modulation_Index"),
        ("Sample_Entropy_Cz", "gt_Sample_Entropy_Cz", "ai_Sample_Entropy_Cz"),
    ]:
        s = gt_df[[gcol, acol]].dropna()
        if len(s) < 5:
            continue
        x, y = s[gcol].to_numpy(), s[acol].to_numpy()
        rho, p = spearmanr(x, y)
        mae = float(np.mean(np.abs(y - x)))
        med_err = float(np.median(y - x))
        rel_err_pct = float(np.median(np.abs(y - x) / np.maximum(np.abs(x), 1e-6)) * 100.0)
        comp_rows.append(
            {
                "Biomarker": label,
                "n": len(s),
                "GT_Median": round(float(np.median(x)), 4),
                "AI_Median": round(float(np.median(y)), 4),
                "Bias(AI-GT)": round(med_err, 4),
                "MAE": round(mae, 4),
                "Med_Rel_Err_%": round(rel_err_pct, 1),
                "Spearman_rho": round(float(rho), 3),
                "p_value": float(p),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    print(comp_df.to_string(index=False))

    print("\nPer-patient IBI comparison (first 20 human-annotated files):")
    print(
        gt_df[["Patient_ID", "n_gt", "n_ai_span", "gt_med_ibi", "ai_span_med_ibi", "ai_full_med_ibi", "stereo_r", "verdict"]]
        .round(2)
        .head(20)
        .to_string(index=False)
    )

    # ==========================================================================
    # PART 2: FULL 32,178-BURST QC (NMS FLOOR PILEUP, OUTLIERS, TRENDLINE BUG)
    # ==========================================================================
    print("\n================ PART 2: FULL 32,178-BURST DATA INTEGRITY QC ================")
    ibi_all = pd.to_numeric(df["Inter_Burst_Interval_s"], errors="coerce")
    ibi_valid = ibi_all.dropna()
    amp_all = pd.to_numeric(df["Peak_to_Peak_uV"], errors="coerce")
    sr_all = pd.to_numeric(df["Suppression_Ratio_SR"], errors="coerce")

    print(f"Total bursts: {len(df)} | Valid IBIs: {len(ibi_valid)} (NaN/first-burst={int(ibi_all.isna().sum())})")
    print(f"IBI quantiles [1%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 99%]: {np.round(np.percentile(ibi_valid, [1,5,10,25,50,75,90,95,99]), 2)}")
    print(f"Bursts with IBI < 3.5s (near 3.0s NMS floor): {int((ibi_valid < 3.5).sum())} ({100*(ibi_valid < 3.5).mean():.2f}%)")
    print(f"Bursts with IBI < 4.0s: {int((ibi_valid < 4.0).sum())} ({100*(ibi_valid < 4.0).mean():.2f}%)")
    print(f"Bursts with IBI > 20.0s (gaps/missed bursts): {int((ibi_valid > 20.0).sum())} ({100*(ibi_valid > 20.0).mean():.2f}%)")

    # Check how many patients have >25% of their IBIs below 4.0s (suspicious over-detection / rapid bursts)
    pat_short_ibi_frac = df.groupby("Patient_ID")["Inter_Burst_Interval_s"].apply(
        lambda s: float((s.dropna() < 4.0).mean()) if len(s.dropna()) else 0.0
    )
    print(f"Recordings with >25% IBIs < 4.0s: {int((pat_short_ibi_frac > 0.25).sum())}/{len(pat_short_ibi_frac)}")
    print(f"Recordings with median IBI < 4.5s: {int((pat_all['Inter_Burst_Interval_s'] < 4.5).sum())}/{len(pat_all)}")
    print(f"Recordings with median IBI in classic 4.0-16.0s range: {int(((pat_all['Inter_Burst_Interval_s'] >= 4.0) & (pat_all['Inter_Burst_Interval_s'] <= 16.0)).sum())}/{len(pat_all)}")

    print(f"\nAmplitude quantiles [1%, 5%, 50%, 95%, 99%, max]: {np.round(np.percentile(amp_all.dropna(), [1,5,50,95,99,100]), 1)}")
    print(f"Bursts > 2500 uV: {int((amp_all > 2500).sum())} ({100*(amp_all > 2500).mean():.2f}%) | > 5000 uV: {int((amp_all > 5000).sum())} ({100*(amp_all > 5000).mean():.2f}%)")
    print(f"Recordings with median amp > 2500 uV: {int((pat_all['Peak_to_Peak_uV'] > 2500).sum())}/{len(pat_all)}")

    # Check NaNs / Infs across all core numeric columns
    core_cols = [
        "AI_Confidence", "Peak_to_Peak_uV", "Inter_Burst_Interval_s", "Rolling_Median_IBI_s",
        "Periodicity_Index_PI", "Suppression_Ratio_SR", "Bilateral_Synchrony_BSI",
        "CWT_Delta_PLV", "CWT_Suppression_dB", "PAC_Modulation_Index", "PAC_Surrogate_Z",
        "Sample_Entropy_Cz", "Recording_Stereotypy_R", "PreBurst_Vigilance_Ratio",
    ]
    nan_counts = {c: int(df[c].isna().sum()) for c in core_cols if c in df.columns}
    inf_counts = {c: int(np.isinf(pd.to_numeric(df[c], errors="coerce")).sum()) for c in core_cols if c in df.columns}
    print("NaN counts (note: Inter_Burst_Interval_s has 1 NaN per recording for burst #0):", nan_counts)
    print("Inf counts:", inf_counts)

    # Check which patients caused wild OLS slopes (like yellow line plunging to 0 in user's screenshot!)
    wild_slopes = []
    for pid, grp in df.groupby("Patient_ID"):
        sub = grp[["Timestamp_s", "Rolling_Median_IBI_s"]].dropna()
        if len(sub) >= 2 and sub["Timestamp_s"].nunique() >= 2:
            t_span = float(sub["Timestamp_s"].max() - sub["Timestamp_s"].min())
            slope = float(np.polyfit(sub["Timestamp_s"], sub["Rolling_Median_IBI_s"], 1)[0])
            if abs(slope) * 600.0 > 15.0 or len(sub) < 6 or t_span < 120.0:
                wild_slopes.append((pid, len(sub), round(t_span, 1), round(slope * 600.0, 2)))
    print(f"\nRecordings with wild/unstable OLS trendlines (few bursts or short span): {len(wild_slopes)}")
    print("  Examples (Patient_ID, n_bursts, span_s, delta_IBI_per_10min):", wild_slopes[:10])

    # ==========================================================================
    # PART 3: SENSITIVITY CHECK — ULTRA-CLEAN CONFIRMED_SSPE ONLY (EXCLUDING ATYPICAL!)
    # ==========================================================================
    print("\n================ PART 3: ULTRA-CLEAN CONFIRMED_SSPE SENSITIVITY CHECK ================")
    pat_u = (
        pat_all.sort_values(["Base_Patient_ID", "Visit_Date", "Patient_ID"], na_position="last")
        .drop_duplicates(subset=["Base_Patient_ID"], keep="first")
        .reset_index(drop=True)
    )
    conf_u = pat_u[pat_u["Recording_Differential_Verdict"] == "CONFIRMED_SSPE"].copy()
    print(f"Unique CONFIRMED_SSPE subjects: {len(conf_u)} / {len(pat_u)} (with Age_Years: {int(conf_u['Age_Years'].notna().sum())})")

    # 3a. PAC across Jabbour stages in CONFIRMED_SSPE only
    g_conf = [
        conf_u.loc[conf_u["Clinical_Jabbour_Stage"] == st, "PAC_Modulation_Index"].dropna().to_numpy()
        for st in ("Stage I (Early)", "Stage II (Classic)", "Stage III (Severe)")
    ]
    kw_c, p_c = kruskal(*[g for g in g_conf if len(g) > 0])
    psub_c = conf_u[["PAC_Modulation_Index", "Sharpness", "Peak_to_Peak_uV", "Suppression_Ratio_SR"]].dropna()
    r_pac_sr_c, p_pac_sr_c = _partial_spearman_rank(
        psub_c["PAC_Modulation_Index"].to_numpy(),
        psub_c["Suppression_Ratio_SR"].to_numpy(),
        psub_c[["Sharpness", "Peak_to_Peak_uV"]].to_numpy(),
    )
    print(f"  [CONFIRMED_SSPE only] PAC vs Jabbour Stage: KW={kw_c:.2f}, p={p_c:.4g}")
    print(f"  [CONFIRMED_SSPE only] PAC vs SR (ctrl Sharpness+Amp): rho={r_pac_sr_c:+.3f}, p={p_pac_sr_c:.4g}")

    # 3b. Age effects in CONFIRMED_SSPE only (raw + voltage-controlled!)
    ac = conf_u.dropna(subset=["Age_Years"])
    for col in ("Peak_to_Peak_uV", "Suppression_Ratio_SR", "CWT_Delta_PLV", "CWT_Suppression_dB", "Inter_Burst_Interval_s", "Bilateral_Synchrony_BSI"):
        cols_n = list(dict.fromkeys(["Age_Years", col, "Peak_to_Peak_uV"]))
        s = ac[cols_n].dropna()
        r0, p0 = spearmanr(s["Age_Years"], s[col])
        if col != "Peak_to_Peak_uV":
            rp, pp = _partial_spearman_rank(s["Age_Years"].to_numpy(), s[col].to_numpy(), s["Peak_to_Peak_uV"].to_numpy())
            print(f"  [CONFIRMED_SSPE only, n={len(s)}] Age vs {col:22s}: raw rho={r0:+.3f} (p={p0:.4g}) | ctrl Amp rho={rp:+.3f} (p={pp:.4g})")
        else:
            print(f"  [CONFIRMED_SSPE only, n={len(s)}] Age vs {col:22s}: raw rho={r0:+.3f} (p={p0:.4g})")

    # 3c. Check IBI accuracy split by CONFIRMED_SSPE vs POSSIBLE_ATYPICAL_SSPE in the 35 human files!
    for v_name in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE"):
        gv = gt_df[gt_df["verdict"] == v_name][["gt_med_ibi", "ai_span_med_ibi", "ai_full_med_ibi"]].dropna()
        if len(gv) >= 3:
            r_sp, _ = spearmanr(gv["gt_med_ibi"], gv["ai_span_med_ibi"])
            r_fu, _ = spearmanr(gv["gt_med_ibi"], gv["ai_full_med_ibi"])
            mae_sp = float(np.mean(np.abs(gv["ai_span_med_ibi"] - gv["gt_med_ibi"])))
            mae_fu = float(np.mean(np.abs(gv["ai_full_med_ibi"] - gv["gt_med_ibi"])))
            bias_fu = float(np.median(gv["ai_full_med_ibi"] - gv["gt_med_ibi"]))
            print(f"\n  [Human GT IBI | {v_name:22s}, n={len(gv)}] Span: rho={r_sp:.3f}, MAE={mae_sp:.2f}s | Full: rho={r_fu:.3f}, MAE={mae_fu:.2f}s, medBias={bias_fu:+.2f}s")

    out = {
        "human_gt_biomarker_comparison": comp_rows,
        "n_human_matched": len(gt_df),
        "ibi_pct_under_3_5s": round(float(100 * (ibi_valid < 3.5).mean()), 2),
        "ibi_pct_under_4_0s": round(float(100 * (ibi_valid < 4.0).mean()), 2),
        "n_wild_ols_trendlines": len(wild_slopes),
        "confirmed_only_n": len(conf_u),
        "confirmed_only_pac_jabbour_kw": round(float(kw_c), 3),
        "confirmed_only_pac_jabbour_p": float(p_c),
        "confirmed_only_pac_sr_partial_rho": round(float(r_pac_sr_c), 4),
        "confirmed_only_pac_sr_partial_p": float(p_pac_sr_c),
    }
    Path("eval_results/data_reliability_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved eval_results/data_reliability_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
