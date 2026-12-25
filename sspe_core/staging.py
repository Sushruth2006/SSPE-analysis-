"""Clinical NMS deduplication, Periodicity Index, Jabbour staging, GMM clustering, and sticky HMM smoothing."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from sspe_core.biophysics import align_burst_polarities, extract_centered_waveforms
from sspe_core.config import (
    CLUSTER_COLOR_MAP,
    CLUSTER_ORDER,
    JABBOUR_STAGES,
    StagingConfig,
)


logger = logging.getLogger("sspe_core.staging")


# ==============================================================================
# 1. NMS Deduplication, Stitching & Inter-Burst Interval (IBI)
# ==============================================================================
def deduplicate_and_compute_ibi(
    candidates: Sequence[Mapping[str, Any]],
    refractory_sec: float = 2.5,
    stitch_sec: float = 3.0,
) -> list[dict[str, Any]]:
    """
    Perform confidence-ordered NMS and chronological stitching strictly on `true_burst_time`
    (fixing duplicate Burst_ID / 0-second IBI bugs), then compute sequential IBIs.
    """
    if not candidates:
        return []

    # Copy dicts and discard candidates with non-finite timestamps so NaN cannot wipe out NMS
    pool: list[dict[str, Any]] = []
    for c in candidates:
        t_val = c.get("true_burst_time")
        try:
            tf = float(t_val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(tf):
            item = dict(c)
            item["true_burst_time"] = tf
            pool.append(item)
    if not pool:
        return []
    pool.sort(key=lambda c: float(c.get("conf", 0.0)), reverse=True)

    nms_kept: list[dict[str, Any]] = []
    while pool:
        best = pool.pop(0)
        t_best = float(best["true_burst_time"])
        nms_kept.append(best)
        pool = [
            c
            for c in pool
            if abs(float(c["true_burst_time"]) - t_best) > refractory_sec
        ]

    # Chronological stitching on true_burst_time
    nms_kept.sort(key=lambda c: float(c["true_burst_time"]))
    stitched: list[dict[str, Any]] = [nms_kept[0]]
    for cur in nms_kept[1:]:
        last = stitched[-1]
        if float(cur["true_burst_time"]) - float(last["true_burst_time"]) <= stitch_sec:
            if float(cur.get("conf", 0.0)) > float(last.get("conf", 0.0)):
                stitched[-1] = cur
        else:
            stitched.append(cur)

    # Compute sequential IBIs
    prev_t: float | None = None
    for item in stitched:
        t_cur = float(item["true_burst_time"])
        item["ibi"] = (t_cur - prev_t) if prev_t is not None else None
        prev_t = t_cur

    return stitched


# ==============================================================================
# 2. Periodicity Index & Temporal Metrics
# ==============================================================================
def _robust_mad_cov_window(vals: np.ndarray) -> float:
    """
    Gaussian-calibrated robust IBI CoV (`1.4826 * MAD / median`, with IQR backstop)
    and two-sided outlier guard (`[0.50x, 1.75x]` rolling median) that neutralizes
    isolated missed-burst double intervals and split-burst false positives without
    hiding genuine rhythmic irregularity.
    """
    v = vals[np.isfinite(vals) & (vals > 0.0)]
    if v.size < 3:
        return np.nan
    med = float(np.median(v))
    if med <= 1e-6:
        return np.nan

    inliers = v[(v <= med * 1.75) & (v >= med * 0.50)]
    use_v = inliers if inliers.size >= max(3, int(np.ceil(0.60 * v.size))) else v
    med_u = float(np.median(use_v))
    if med_u <= 1e-6:
        return np.nan

    mad = float(np.median(np.abs(use_v - med_u)))
    if mad <= 1e-9:
        iqr = float(np.percentile(use_v, 75) - np.percentile(use_v, 25))
        sigma_est = 0.7413011 * iqr
    else:
        sigma_est = 1.4826022 * mad
    return float(sigma_est / (med_u + 1e-6))


def compute_ibi_cov(ibi_series: pd.Series) -> pd.Series:
    """
    Compute robust, Gaussian-calibrated rolling IBI dispersion (`1.4826 * MAD / median`)
    preserving biological jitter while resisting missed-burst gaps and split-burst outliers.
    """
    s = pd.to_numeric(ibi_series, errors="coerce")
    cov = s.rolling(window=11, min_periods=3, center=True).apply(
        _robust_mad_cov_window, raw=True
    )
    cov = cov.bfill().ffill()

    # Fallback for short patient series (< 3 IBIs)
    if cov.isna().all():
        valid = s.dropna().to_numpy(dtype=np.float64)
        valid = valid[np.isfinite(valid) & (valid > 0.0)]
        if valid.size >= 2 and float(np.median(valid)) > 0.0:
            med = float(np.median(valid))
            mad = float(np.median(np.abs(valid - med)))
            sigma_est = (
                1.4826022 * mad
                if mad > 1e-9
                else 0.7413011 * float(np.percentile(valid, 75) - np.percentile(valid, 25))
            )
            global_cov = float(sigma_est / (med + 1e-6))
            cov = pd.Series(global_cov, index=s.index, dtype=float)
        else:
            cov = pd.Series(1.0, index=s.index, dtype=float)

    return cov.fillna(1.0)


def compute_periodicity_index(
    ibi_or_cov: pd.Series | np.ndarray | float,
    multiplier: float = 120.0,
    is_cov: bool = False,
) -> pd.Series | np.ndarray | float:
    """
    Compute unified Periodicity Index: `clip(100.0 - CoV * multiplier, 0.0, 100.0)`.
    """
    if is_cov:
        if isinstance(ibi_or_cov, pd.Series):
            return np.clip(100.0 - (ibi_or_cov.astype(float) * multiplier), 0.0, 100.0)
        if isinstance(ibi_or_cov, np.ndarray):
            return np.clip(100.0 - (ibi_or_cov.astype(float) * multiplier), 0.0, 100.0)
        return float(np.clip(100.0 - (float(ibi_or_cov) * multiplier), 0.0, 100.0))

    if isinstance(ibi_or_cov, pd.Series):
        cov = compute_ibi_cov(ibi_or_cov)
        return np.clip(100.0 - (cov * multiplier), 0.0, 100.0)

    arr = np.asarray(ibi_or_cov, dtype=float)
    cov_s = compute_ibi_cov(pd.Series(arr))
    return np.clip(100.0 - (cov_s.to_numpy(dtype=float) * multiplier), 0.0, 100.0)


def add_temporal_staging_metrics(
    df: pd.DataFrame,
    cfg: StagingConfig | None = None,
) -> pd.DataFrame:
    """Compute per-recording Rolling_Median_IBI_s, IBI_Periodicity_CoV, Bursts_Per_Minute, and Periodicity_Index_PI."""
    cfg = cfg or StagingConfig()
    grp_col = (
        "Recording_ID"
        if ("Recording_ID" in df.columns and df["Recording_ID"].notna().all())
        else "Patient_ID"
    )
    out = df.sort_values(by=[grp_col, "Timestamp_s"]).reset_index(drop=True)
    out["Rolling_Median_IBI_s"] = out.groupby(grp_col)["Inter_Burst_Interval_s"].transform(
        lambda x: x.rolling(window=5, min_periods=1, center=True).median()
    )
    out["IBI_Periodicity_CoV"] = out.groupby(grp_col)["Inter_Burst_Interval_s"].transform(
        compute_ibi_cov
    )
    out["Bursts_Per_Minute"] = 60.0 / (out["Rolling_Median_IBI_s"] + 1e-6)
    out["Periodicity_Index_PI"] = compute_periodicity_index(
        out["IBI_Periodicity_CoV"], multiplier=cfg.pi_cov_multiplier, is_cov=True
    )
    return out


# ==============================================================================
# 3. Unified Jabbour Clinical Staging + Transparent Rule Alignment Scores
# ==============================================================================
def classify_jabbour_stage(
    amp_uv: float,
    pi: float,
    sr: float,
    bg: float,
    ibi: float | None = None,
    cov: float | None = None,
    paz_warning: bool = False,
) -> dict[str, Any]:
    """
    Apply unified 4-stage Jabbour / Risk neurological staging criteria and compute
    transparent [0, 1] rule-alignment scores for each stage (no artificial inflation).
    """
    amp_val = float(0.0 if pd.isna(amp_uv) else amp_uv)
    pi_val = float(0.0 if pd.isna(pi) else pi)
    sr_val = float(0.0 if pd.isna(sr) else sr)
    bg_val = float(1.0 - sr_val / 100.0 if pd.isna(bg) else bg)
    ibi_val = None if (ibi is None or pd.isna(ibi)) else float(ibi)
    cov_val = None if (cov is None or pd.isna(cov)) else float(cov)

    # Hierarchical neurologist decision rules
    if (amp_val < 25.0) or (amp_val < 60.0 and (sr_val >= 75.0 or pi_val < 15.0)):
        stage = "Stage IV (Terminal)"
        code = "IV"
    elif sr_val > 40.0 or bg_val < 0.5 or (40.0 <= pi_val <= 70.0 and amp_val < 200.0):
        stage = "Stage III (Severe)"
        code = "III"
    elif (
        pi_val >= 70.0
        and ibi_val is not None
        and 3.0 <= ibi_val <= 20.0
        and (cov_val is None or cov_val < 0.25)
        and amp_val > 150.0
    ) or (pi_val >= 60.0 and amp_val > 250.0):
        stage = "Stage II (Classic)"
        code = "II"
    else:
        stage = "Stage I (Early)"
        code = "I"

    # Transparent, bounded [0, 1] rule-alignment scores across all 4 stages
    s1_pi = float(np.clip(1.0 - max(pi_val - 40.0, 0.0) / 40.0, 0.0, 1.0))
    s1_bg = float(np.clip((bg_val - 0.3) / 0.5, 0.0, 1.0))
    s1_paz = 0.15 if paz_warning else 0.0
    score_i = float(np.clip(0.55 * s1_pi + 0.35 * s1_bg + s1_paz, 0.0, 1.0))

    s2_pi = float(np.clip((pi_val - 30.0) / 50.0, 0.0, 1.0))
    s2_amp = float(np.clip((amp_val - 100.0) / 250.0, 0.0, 1.0))
    s2_ibi = (
        1.0
        if (ibi_val is not None and 4.0 <= ibi_val <= 14.0)
        else (0.6 if (ibi_val is not None and 3.0 <= ibi_val <= 20.0) else 0.2)
    )
    s2_cov = float(np.clip(1.0 - ((cov_val if cov_val is not None else 0.5) / 0.5), 0.0, 1.0))
    score_ii = float(np.clip(0.35 * s2_pi + 0.25 * s2_amp + 0.25 * s2_ibi + 0.15 * s2_cov, 0.0, 1.0))

    s3_sr = float(np.clip(sr_val / 60.0, 0.0, 1.0))
    s3_bg = float(np.clip((0.7 - bg_val) / 0.5, 0.0, 1.0))
    s3_pi = float(np.clip(1.0 - abs(pi_val - 55.0) / 45.0, 0.0, 1.0))
    score_iii = float(np.clip(0.45 * s3_sr + 0.35 * s3_bg + 0.20 * s3_pi, 0.0, 1.0))

    s4_amp = float(np.clip((50.0 - amp_val) / 50.0, 0.0, 1.0))
    s4_pi = float(np.clip((25.0 - pi_val) / 25.0, 0.0, 1.0))
    s4_bg = float(np.clip((0.35 - bg_val) / 0.35, 0.0, 1.0))
    score_iv = float(np.clip(0.40 * s4_amp + 0.30 * s4_pi + 0.30 * s4_bg, 0.0, 1.0))

    rule_scores = {
        "Stage I (Early)": score_i,
        "Stage II (Classic)": score_ii,
        "Stage III (Severe)": score_iii,
        "Stage IV (Terminal)": score_iv,
    }
    total = sum(rule_scores.values()) + 1e-12
    normalized_weights = {k: float(v / total) for k, v in rule_scores.items()}

    return {
        "stage": stage,
        "stage_code": code,
        "rule_scores": rule_scores,
        "normalized_weights": normalized_weights,
    }


def classify_jabbour_dataframe(df: pd.DataFrame) -> pd.Series:
    """Classify every burst row in a cohort DataFrame using `classify_jabbour_stage`."""
    stages: list[str] = []
    for row in df.itertuples(index=False):
        res = classify_jabbour_stage(
            amp_uv=getattr(row, "Peak_to_Peak_uV", 0.0),
            pi=getattr(row, "Periodicity_Index_PI", 0.0),
            sr=getattr(row, "Suppression_Ratio_SR", 0.0),
            bg=getattr(row, "Background_Index", 1.0),
            ibi=getattr(row, "Rolling_Median_IBI_s", None),
            cov=getattr(row, "IBI_Periodicity_CoV", None),
            paz_warning=bool(getattr(row, "PAZ_Warning", False)),
        )
        stages.append(res["stage"])
    return pd.Series(stages, index=df.index, dtype="object")


# ==============================================================================
# 4. GMM Clustering, Sticky HMM Viterbi Smoothing & PaCMAP Projection
# ==============================================================================
_BASE_PHYS_COLS: tuple[str, ...] = (
    "Scaled_Absolute_V",
    "Relative_Amplitude_SNR",
    "Relative_Delta_Ratio",
    "Spectral_Entropy",
    "Burst_Width_sec",
    "Sharpness",
    "Suppression_Ratio_SR",
    "Bilateral_Synchrony_BSI",
    # NOTE: Background_Index is strictly (1 - Suppression_Ratio_SR/100) and intentionally dropped
    # to avoid double-counting Suppression Ratio in clustering distance metrics.
    "Periodicity_Index_PI",
    "CWT_Delta_PLV",
    "CWT_Suppression_dB",
)

_CROSS_PHYS_COLS: tuple[str, ...] = (
    "Template_Similarity",
    # NOTE: Use unbiased patient-pooled Tort PAC MI rather than single-burst 8s PAC_Modulation_Index,
    # which exhibits positive finite-sample floor bias on short delta windows.
    "PAC_Patient_Pooled_MI",
    "Sample_Entropy_Cz",
    "Eigenburst_PC1",
    "Eigenburst_PC2",
    "Delta_Connectivity_A1",
    "Delta_Connectivity_A2",
)

_LOG10_COLS: frozenset[str] = frozenset(
    {
        "Scaled_Absolute_V",
        "Relative_Amplitude_SNR",
        "Relative_Delta_Ratio",
        "Burst_Width_sec",
        "Sharpness",
    }
)

_WEIGHT_MAP: dict[str, float] = {
    "Scaled_Absolute_V": 2.0,
    "Relative_Amplitude_SNR": 1.0,
    "Relative_Delta_Ratio": 1.0,
    "Spectral_Entropy": 1.0,
    "Burst_Width_sec": 1.0,
    "Sharpness": 1.0,
    "Suppression_Ratio_SR": 4.0,
    "Bilateral_Synchrony_BSI": 1.5,
    "Periodicity_Index_PI": 4.0,
    "CWT_Delta_PLV": 2.0,
    "CWT_Suppression_dB": 2.0,
    "Template_Similarity": 3.0,
    "PAC_Patient_Pooled_MI": 2.5,
    "PAC_Modulation_Index": 2.5,
    "Sample_Entropy_Cz": 2.5,
    "Eigenburst_PC1": 2.0,
    "Eigenburst_PC2": 2.0,
    "Delta_Connectivity_A1": 2.5,
    "Delta_Connectivity_A2": 2.0,
}


def fit_cohort_clustering_and_hmm(
    df: pd.DataFrame,
    latent_matrix: np.ndarray,
    cfg: StagingConfig | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Fit balanced multimodal GMM clustering (with BIC/silhouette diagnostics and <3-cluster guard),
    sticky GaussianHMM Viterbi temporal smoothing per patient, and PaCMAP 2D projection
    (with PCA fallback for small N).
    """
    cfg = cfg or StagingConfig()
    out = df.copy().reset_index(drop=True)
    n_samples = len(out)

    if n_samples < 3:
        raise ValueError(f"Need at least 3 bursts for cohort clustering; got {n_samples}.")

    phys_cols = [c for c in (*_BASE_PHYS_COLS, *_CROSS_PHYS_COLS) if c in out.columns]
    raw_phys = out[phys_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
    if not np.all(np.isfinite(raw_phys)):
        col_meds = np.nanmedian(np.where(np.isfinite(raw_phys), raw_phys, np.nan), axis=0)
        col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)
        bad_r, bad_c = np.where(~np.isfinite(raw_phys))
        raw_phys[bad_r, bad_c] = col_meds[bad_c].astype(np.float32)

    for col_idx, col in enumerate(phys_cols):
        if col in _LOG10_COLS:
            raw_phys[:, col_idx] = np.log10(np.maximum(raw_phys[:, col_idx], 1e-3))

    p1 = np.percentile(raw_phys, 1.0, axis=0)
    p99_5 = np.percentile(raw_phys, 99.5, axis=0)
    clipped = np.clip(raw_phys, p1, p99_5)
    phys_mean = clipped.mean(axis=0)
    phys_std = np.maximum(clipped.std(axis=0), 1e-6)
    phys_scaled = (clipped - phys_mean) / phys_std

    staging_weights = np.array([_WEIGHT_MAP.get(c, 1.5) for c in phys_cols], dtype=np.float32)

    lat_arr = np.nan_to_num(np.asarray(latent_matrix, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n_latent_comps = min(6, n_samples - 1, lat_arr.shape[1])
    pca_latent = PCA(n_components=n_latent_comps, random_state=seed)
    latent_compressed = pca_latent.fit_transform(lat_arr)

    fused = np.hstack((latent_compressed, phys_scaled * staging_weights)).astype(np.float64)

    # BIC & Silhouette diagnostics over k = 1..4 (capped by N)
    bic_scores: dict[int, float] = {}
    silhouette_scores: dict[int, float] = {}
    max_k = min(4, n_samples)
    k_target = min(3, n_samples)
    cov_type = "full" if n_samples >= fused.shape[1] + 2 else "diag"
    reused_gmm: GaussianMixture | None = None
    reused_labels: np.ndarray | None = None
    for k in range(1, max_k + 1):
        try:
            gm_k = GaussianMixture(
                n_components=k,
                covariance_type=cov_type if k == k_target else "full",
                reg_covar=1e-4 if k == k_target else 1e-5,
                random_state=seed,
                n_init=10 if k == k_target else 5,
            )
            lbl_k = gm_k.fit_predict(fused)
            bic_scores[k] = float(gm_k.bic(fused))
            if k == k_target:
                reused_gmm = gm_k
                reused_labels = lbl_k
            if k >= 2 and len(np.unique(lbl_k)) >= 2 and n_samples > k:
                sil_n = min(n_samples, 5000) if n_samples > 5000 else None
                silhouette_scores[k] = float(
                    silhouette_score(fused, lbl_k, sample_size=sil_n, random_state=seed)
                )
        except Exception:
            pass

    if reused_gmm is not None and reused_labels is not None:
        gmm = reused_gmm
        raw_labels = reused_labels
    else:
        gmm = GaussianMixture(
            n_components=k_target,
            covariance_type=cov_type,
            reg_covar=1e-4,
            random_state=seed,
            n_init=10,
        )
        raw_labels = gmm.fit_predict(fused)
    out["Raw_Cluster"] = raw_labels

    # Clinical severity ordering (higher score = Stage 1 Classic; lower = Stage 3 Burnout)
    pac_term = (
        out["PAC_Patient_Pooled_MI"]
        if "PAC_Patient_Pooled_MI" in out.columns
        else out.get("PAC_Modulation_Index", pd.Series(0.0, index=out.index))
    )
    stage_score = (
        out.get("Periodicity_Index_PI", pd.Series(0.0, index=out.index)) / 100.0
        + np.clip(out.get("Scaled_Absolute_V", pd.Series(0.0, index=out.index)) * 2.0, 0.0, 1.0)
        + out.get("Background_Index", pd.Series(1.0, index=out.index))
        - out.get("Suppression_Ratio_SR", pd.Series(0.0, index=out.index)) / 100.0
        + pac_term
        - out.get("Sample_Entropy_Cz", pd.Series(0.0, index=out.index)) * 0.5
    )

    cluster_means = (
        pd.DataFrame({"raw": raw_labels, "score": stage_score})
        .groupby("raw")["score"]
        .mean()
        .sort_values(ascending=False)
    )
    # Guard for <3 populated clusters
    rank_map: dict[int, int] = {
        int(raw_c): int(rank_idx) for rank_idx, raw_c in enumerate(cluster_means.index)
    }
    cluster_name_map = {i: name for i, name in enumerate(cfg.CLUSTER_ORDER)}

    out["Ordinal_Rank"] = out["Raw_Cluster"].map(rank_map).fillna(1).astype(int)
    out["Morphology_Cluster"] = (
        out["Ordinal_Rank"].map(cluster_name_map).fillna(cfg.CLUSTER_ORDER[1])
    )

    # Sticky GaussianHMM Viterbi temporal smoothing per recording (avoids multi-visit interleaving)
    n_states = len(rank_map)
    hmm_model: Any = None
    if n_states >= 2 and n_samples >= n_states * 2:
        try:
            from hmmlearn.hmm import GaussianHMM

            hmm_model = GaussianHMM(
                n_components=n_states,
                covariance_type="diag",
                n_iter=50,
                init_params="",
                params="stmc",
                random_state=seed,
            )
            sticky_diag = 0.85
            off_diag = (1.0 - sticky_diag) / float(n_states - 1)
            trans = np.full((n_states, n_states), off_diag, dtype=np.float64)
            np.fill_diagonal(trans, sticky_diag)

            # Order HMM states to match ordinal rank 0..n_states-1
            inv_rank = {rank_idx: raw_c for raw_c, rank_idx in rank_map.items()}
            ordered_raw = [inv_rank[r] for r in range(n_states)]
            means_init = np.vstack([fused[raw_labels == rc].mean(axis=0) for rc in ordered_raw])
            vars_init = np.vstack(
                [np.maximum(fused[raw_labels == rc].var(axis=0), 1e-3) for rc in ordered_raw]
            )

            hmm_model.startprob_ = np.full(n_states, 1.0 / n_states, dtype=np.float64)
            hmm_model.transmat_ = trans
            hmm_model.means_ = means_init
            hmm_model.covars_ = vars_init

            # Decode per recording chronologically
            grp_col = (
                "Recording_ID"
                if ("Recording_ID" in out.columns and out["Recording_ID"].notna().all())
                else "Patient_ID"
            )
            out["_orig_pos"] = np.arange(n_samples)
            try:
                out_sorted = out.sort_values(by=[grp_col, "Timestamp_s"])
                hmm_ranks = np.empty(n_samples, dtype=int)

                for _, grp in out_sorted.groupby(grp_col, sort=False):
                    pos = grp["_orig_pos"].to_numpy()
                    seq = fused[pos]
                    _, state_seq = hmm_model.decode(seq, algorithm="viterbi")
                    hmm_ranks[pos] = state_seq
            finally:
                out.drop(columns=["_orig_pos"], inplace=True, errors="ignore")

            out["HMM_Ordinal_Rank"] = hmm_ranks
            out["HMM_Morphology_Cluster"] = (
                out["HMM_Ordinal_Rank"].map(cluster_name_map).fillna(cfg.CLUSTER_ORDER[1])
            )
        except Exception as exc:
            logger.warning("Sticky HMM smoothing failed (%s); falling back to GMM ordinal labels.", exc)
            out["HMM_Ordinal_Rank"] = out["Ordinal_Rank"]
            out["HMM_Morphology_Cluster"] = out["Morphology_Cluster"]
    else:
        out["HMM_Ordinal_Rank"] = out["Ordinal_Rank"]
        out["HMM_Morphology_Cluster"] = out["Morphology_Cluster"]

    # Clinical Jabbour staging
    out["Clinical_Jabbour_Stage"] = classify_jabbour_dataframe(out)

    # PaCMAP projection with small-N & optional-import guard
    pacmap_model: Any = None
    if n_samples >= 15:
        try:
            import pacmap

            n_neighbors = None if n_samples >= 30 else max(2, min(10, n_samples // 3))
            pacmap_model = pacmap.PaCMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                MN_ratio=0.5,
                FP_ratio=2.0,
                random_state=seed,
            )
            latent_2d = pacmap_model.fit_transform(fused, init="pca")
        except Exception as exc:
            logger.warning("PaCMAP projection failed/unavailable (%s); falling back to PCA.", exc)
            pacmap_model = None
            latent_2d = PCA(n_components=2, random_state=seed).fit_transform(fused)
    else:
        latent_2d = PCA(n_components=2, random_state=seed).fit_transform(fused)

    out["Latent_X"] = latent_2d[:, 0].astype(np.float32)
    out["Latent_Y"] = latent_2d[:, 1].astype(np.float32)

    cohort_models: dict[str, Any] = {
        "phys_cols": phys_cols,
        "log10_cols": sorted(_LOG10_COLS),
        "p1": p1,
        "p99_5": p99_5,
        "phys_mean": phys_mean,
        "phys_std": phys_std,
        "staging_weights": staging_weights,
        "pca_latent": pca_latent,
        "gmm": gmm,
        "rank_map": rank_map,
        "bic_scores": bic_scores,
        "silhouette_scores": silhouette_scores,
        "hmm": hmm_model,
        "pacmap_model": pacmap_model,
        "cluster_order": list(CLUSTER_ORDER),
        "cluster_color_map": dict(CLUSTER_COLOR_MAP),
        "jabbour_stages": list(JABBOUR_STAGES),
    }
    return out, cohort_models


# ==============================================================================
# 5. Recording-Level Biophysical Differential Verification
# ==============================================================================
def _row_float(row: Mapping[str, Any], keys: Sequence[str], default: float | None = None) -> float | None:
    for k in keys:
        if k in row and row[k] is not None:
            val = row[k]
            try:
                fval = float(val)
                if np.isfinite(fval):
                    return fval
            except (TypeError, ValueError):
                continue
    return default


def verify_recording_sspe_differential(
    burst_rows: pd.DataFrame | Sequence[Mapping[str, Any]],
    waveforms_by_id: Mapping[str, np.ndarray] | None = None,
    all_window_probs: np.ndarray | None = None,
    context_summaries: Mapping[str, Any] | None = None,
    cz_idx: int = 9,
) -> dict[str, Any]:
    """
    Compute a recording-level biophysical differential verdict distinguishing true SSPE
    from non-SSPE epileptiform/encephalopathic mimics (CJD 1 Hz GPDs, 3 Hz Absence,
    ictal seizures), artifact-dominated recordings, and normal/nonspecific EEGs.

    Returns a dictionary containing `verdict`, `recording_stereotypy_r`, `sspe_score`,
    `mimic_score`, and `keep_burst_mask`.
    """
    if isinstance(burst_rows, pd.DataFrame):
        rows: list[dict[str, Any]] = burst_rows.to_dict(orient="records")
    else:
        rows = [dict(r) for r in burst_rows]

    n_bursts = len(rows)
    wave_map = waveforms_by_id or {}

    p_sspe_list: list[float] = []
    p_art_list: list[float] = []
    p_non_sspe_list: list[float] = []
    macro_list: list[float] = []
    fast_list: list[float] = []
    ts_list: list[float] = []
    bid_with_score: list[tuple[str, float]] = []

    for r in rows:
        p_s = _row_float(r, ("Confidence", "AI_Confidence", "conf", "P_SSPE", "sspe_prob"), default=0.5)
        p_a = _row_float(r, ("P_Artifact", "p_artifact", "artifact_prob"), default=0.0)
        p_n = _row_float(
            r,
            ("P_NonSSPE", "P_NonSSPE_Neuro", "p_non_sspe", "non_sspe_prob"),
            default=0.0,
        )
        assert p_s is not None and p_a is not None and p_n is not None
        p_sspe_list.append(p_s)
        p_art_list.append(p_a)
        p_non_sspe_list.append(p_n)

        ts = _row_float(r, ("Timestamp_s", "true_burst_time", "timestamp_s"), default=None)
        if ts is not None:
            ts_list.append(ts)

        mac = _row_float(r, ("Macro_Periodicity_4_16s", "macro_periodicity_4_16s"), default=None)
        fst = _row_float(
            r,
            ("Fast_Rhythmicity_05_35Hz", "Fast_Rhythmicity_05_35hz", "fast_rhythmicity_05_35hz"),
            default=None,
        )
        phys = r.get("physics")
        if phys is not None and hasattr(phys, "__len__") and len(phys) >= 14:
            if mac is None:
                mac = float(phys[12])
            if fst is None:
                fst = float(phys[13])
        if mac is not None and np.isfinite(mac):
            macro_list.append(float(mac))
        if fst is not None and np.isfinite(fst):
            fast_list.append(float(fst))

        bid = r.get("Burst_ID") or r.get("burst_id") or r.get("id")
        if bid is not None and str(bid) in wave_map:
            bid_with_score.append((str(bid), p_s))

    # 1. Recording-level stereotypy across top polarity-aligned candidates
    recording_stereotypy_r = 0.0
    if len(bid_with_score) >= 2:
        bid_with_score.sort(key=lambda item: item[1], reverse=True)
        top_bids = [b for b, _ in bid_with_score[:24]]
        first_wave = np.asarray(wave_map[top_bids[0]])
        target_samples = int(first_wave.shape[1]) if first_wave.ndim == 2 else 2048

        centered, valid_ids = extract_centered_waveforms(
            wave_map, top_bids, cz_idx=cz_idx, target_samples=target_samples
        )
        if len(valid_ids) >= 2:
            aligned = align_burst_polarities(centered, cz_idx=cz_idx)
            center = target_samples // 2
            half_core = min(256, target_samples // 4)
            core = aligned[:, :, center - half_core : center + half_core].astype(
                np.float64, copy=False
            )
            m_waves = core.shape[0]
            tri_r, tri_c = np.triu_indices(m_waves, k=1)

            # Cz pairwise Pearson correlation (sanitize NaN/Inf first)
            core = np.nan_to_num(core, nan=0.0, posinf=0.0, neginf=0.0)
            cz_seg = core[:, cz_idx, :]
            cz_seg = cz_seg - np.mean(cz_seg, axis=1, keepdims=True)
            cz_norms = np.linalg.norm(cz_seg, axis=1, keepdims=True)
            cz_unit = cz_seg / np.maximum(cz_norms, 1e-8)
            cz_corr_mat = cz_unit @ cz_unit.T
            cz_med_r = float(np.nanmedian(cz_corr_mat[tri_r, tri_c]))

            # Multi-channel pairwise Pearson correlation
            mc_seg = core - np.mean(core, axis=2, keepdims=True)
            mc_flat = mc_seg.reshape(m_waves, -1)
            mc_norms = np.linalg.norm(mc_flat, axis=1, keepdims=True)
            mc_unit = mc_flat / np.maximum(mc_norms, 1e-8)
            mc_corr_mat = mc_unit @ mc_unit.T
            mc_med_r = float(np.nanmedian(mc_corr_mat[tri_r, tri_c]))

            r_comb = 0.5 * cz_med_r + 0.5 * mc_med_r
            recording_stereotypy_r = float(np.clip(r_comb if np.isfinite(r_comb) else 0.0, 0.0, 1.0))

    # 2. Macro vs fast periodicity medians
    if macro_list:
        macro_med = float(np.median(macro_list))
    elif context_summaries is not None and len(context_summaries.get("macro_16hz", [])) > 0:
        macro_med = float(np.percentile(context_summaries["macro_16hz"], 75))
    else:
        macro_med = 0.0

    if fast_list:
        fast_med = float(np.median(fast_list))
    elif context_summaries is not None and len(context_summaries.get("fast_16hz", [])) > 0:
        fast_med = float(np.percentile(context_summaries["fast_16hz"], 85))
    else:
        fast_med = 0.0

    # 3. Burst-level & recording-wide class probability summaries
    mean_burst_sspe = float(np.mean(p_sspe_list)) if p_sspe_list else 0.0
    mean_burst_art = float(np.mean(p_art_list)) if p_art_list else 0.0
    mean_burst_non_sspe = float(np.mean(p_non_sspe_list)) if p_non_sspe_list else 0.0

    win_mean_sspe = mean_burst_sspe
    win_mean_art = mean_burst_art
    win_mean_bg = max(0.0, 1.0 - mean_burst_sspe - mean_burst_art - mean_burst_non_sspe)
    win_mean_non_sspe = mean_burst_non_sspe
    win_frac_art = 0.0
    win_frac_non_sspe = 0.0
    n_non_sspe_wins = 0
    top8_non_sspe_mean = 0.0
    max_rolling_non_sspe = 0.0
    has_ictal_non_sspe_cluster = False

    if all_window_probs is not None:
        win_probs = np.asarray(all_window_probs, dtype=np.float64)
        if win_probs.ndim == 2 and win_probs.shape[0] > 0:
            n_cls = win_probs.shape[1]
            win_mean_sspe = float(np.mean(win_probs[:, 0]))
            win_mean_art = float(np.mean(win_probs[:, 1])) if n_cls >= 2 else 0.0
            win_mean_bg = float(np.mean(win_probs[:, 2])) if n_cls >= 3 else max(0.0, 1.0 - win_mean_sspe - win_mean_art)
            win_mean_non_sspe = float(np.mean(win_probs[:, 3])) if n_cls >= 4 else 0.0
            win_preds = np.argmax(win_probs, axis=1)
            win_frac_art = float(np.mean(win_preds == 1))
            if n_cls >= 4:
                win_frac_non_sspe = float(np.mean(win_preds == 3))
                n_non_sspe_wins = int(np.sum(win_preds == 3))
                if win_probs.shape[0] >= 8:
                    k_top = min(8, win_probs.shape[0])
                    top8_non_sspe_mean = float(np.mean(np.sort(win_probs[:, 3])[-k_top:]))
                    w_roll = min(16, win_probs.shape[0])
                    cs_non = np.empty(win_probs.shape[0] + 1, dtype=np.float64)
                    cs_non[0] = 0.0
                    np.cumsum(win_probs[:, 3], out=cs_non[1:])
                    max_rolling_non_sspe = float(
                        np.max((cs_non[w_roll:] - cs_non[:-w_roll]) / float(w_roll))
                    )
                    has_ictal_non_sspe_cluster = bool(
                        n_non_sspe_wins >= 6
                        and (top8_non_sspe_mean >= 0.65 or max_rolling_non_sspe >= 0.55)
                    )

    duration_sec: float | None = None
    if (
        context_summaries is not None
        and float(context_summaries.get("n_samples", 0)) > 0
        and float(context_summaries.get("fs", 0)) > 0
    ):
        duration_sec = float(context_summaries["n_samples"]) / float(context_summaries["fs"])
    elif ts_list and max(ts_list) >= 60.0:
        duration_sec = float(max(ts_list))
    burst_rate_per_min: float | None = (
        float(n_bursts) / max(duration_sec / 60.0, 1e-3)
        if (duration_sec is not None and duration_sec > 0.0)
        else None
    )
    low_sspe_evidence = (recording_stereotypy_r < 0.45) or (
        burst_rate_per_min is not None and burst_rate_per_min < 1.0
    )

    # 4. Composite SSPE vs Mimic scores in [0, 1]
    burst_support = min(float(n_bursts) / 4.0, 1.0)
    raw_sspe_score = (
        0.35 * recording_stereotypy_r
        + 0.25 * macro_med
        + 0.25 * mean_burst_sspe
        + 0.15 * max(0.0, 1.0 - fast_med)
    ) * (0.4 + 0.6 * burst_support)
    # Penalize persistent 0.5-3.5 Hz rhythmicity (CJD GPDs / 3 Hz Absence / ictal trains)
    sspe_score = float(np.clip(raw_sspe_score * max(0.0, 1.0 - 0.65 * fast_med), 0.0, 1.0))

    eff_non_sspe = max(
        mean_burst_non_sspe,
        win_mean_non_sspe,
        0.85 * top8_non_sspe_mean if has_ictal_non_sspe_cluster else 0.0,
    )
    stereo_deficit = (1.0 - recording_stereotypy_r) if n_bursts >= 2 else 0.5
    mimic_score = float(
        np.clip(
            0.45 * eff_non_sspe + 0.35 * fast_med + 0.20 * stereo_deficit,
            0.0,
            1.0,
        )
    )

    # 5. Differential verdict
    if n_bursts == 0:
        art_dominant = (win_mean_art >= 0.45 or win_frac_art >= 0.35) and (
            win_frac_art > win_frac_non_sspe * 2.0
        )
        if art_dominant:
            verdict = "ARTIFACT_DOMINATED"
        elif (
            has_ictal_non_sspe_cluster
            or win_mean_non_sspe >= 0.25
            or win_frac_non_sspe >= 0.15
            or fast_med >= 0.45
        ):
            verdict = "NON_SSPE_EPILEPTIFORM_MIMIC"
        elif win_mean_art >= 0.45 or win_frac_art >= 0.35:
            verdict = "ARTIFACT_DOMINATED"
        else:
            verdict = "NORMAL_OR_NONSPECIFIC"
    elif mean_burst_art > 0.50 or (win_frac_art > 0.45 and sspe_score < 0.40):
        verdict = "ARTIFACT_DOMINATED"
    elif (
        (has_ictal_non_sspe_cluster and low_sspe_evidence)
        or (mimic_score >= 0.42 and mimic_score > sspe_score)
        or (mean_burst_non_sspe > mean_burst_sspe and n_bursts >= 2)
        or (fast_med >= 0.42 and fast_med > macro_med + 0.10 and recording_stereotypy_r < 0.50)
        or (fast_med >= 0.55 and eff_non_sspe >= 0.20)
    ):
        verdict = "NON_SSPE_EPILEPTIFORM_MIMIC"
    elif (
        n_bursts >= 3
        and recording_stereotypy_r >= 0.45
        and sspe_score >= 0.50
        and (macro_med >= 0.25 or mean_burst_sspe >= 0.60)
    ):
        verdict = "CONFIRMED_SSPE"
    elif (
        n_bursts >= 2
        and (
            recording_stereotypy_r >= 0.30
            or (
                burst_rate_per_min is not None
                and burst_rate_per_min >= 2.0
                and not has_ictal_non_sspe_cluster
            )
        )
        and (burst_rate_per_min is None or burst_rate_per_min >= 0.5)
        and (sspe_score >= 0.35 or (recording_stereotypy_r >= 0.40 and mean_burst_sspe >= 0.45))
    ):
        verdict = "POSSIBLE_ATYPICAL_SSPE"
    elif has_ictal_non_sspe_cluster or win_mean_non_sspe >= 0.20 or fast_med >= 0.40:
        verdict = "NON_SSPE_EPILEPTIFORM_MIMIC"
    elif win_mean_art >= 0.35 or mean_burst_art >= 0.35:
        verdict = "ARTIFACT_DOMINATED"
    else:
        verdict = "NORMAL_OR_NONSPECIFIC"

    if verdict in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE"):
        keep_mask = np.array(
            [
                (p_s >= p_a) and (p_s >= p_n)
                for p_s, p_a, p_n in zip(p_sspe_list, p_art_list, p_non_sspe_list)
            ],
            dtype=bool,
        )
    else:
        keep_mask = np.zeros(n_bursts, dtype=bool)

    return {
        "verdict": verdict,
        "recording_stereotypy_r": float(recording_stereotypy_r),
        "sspe_score": float(sspe_score),
        "mimic_score": float(mimic_score),
        "keep_burst_mask": keep_mask,
        "macro_periodicity_median": float(macro_med),
        "fast_rhythmicity_median": float(fast_med),
        "mean_p_sspe": float(mean_burst_sspe),
        "mean_p_non_sspe": float(mean_burst_non_sspe),
        "mean_p_artifact": float(mean_burst_art),
        "window_mean_p_sspe": float(win_mean_sspe),
        "window_mean_p_non_sspe": float(win_mean_non_sspe),
        "window_mean_p_artifact": float(win_mean_art),
        "window_mean_p_background": float(win_mean_bg),
        "n_non_sspe_wins": int(n_non_sspe_wins),
        "top8_non_sspe_mean": float(top8_non_sspe_mean),
        "max_rolling_non_sspe": float(max_rolling_non_sspe),
        "burst_rate_per_min": burst_rate_per_min,
        "n_candidates": int(n_bursts),
    }
