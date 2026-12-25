"""Anti-pseudoreplication patient-level statistics, FDR hypothesis testing, LaTeX Table 1, and longitudinal progression."""

from __future__ import annotations

import datetime as dt
import itertools
import json
import os
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve

from sspe_core.config import CLUSTER_ORDER, JABBOUR_STAGES


DEFAULT_BIOMARKERS: tuple[str, ...] = (
    "Peak_to_Peak_uV",
    "Periodicity_Index_PI",
    "Inter_Burst_Interval_s",
    "Rolling_Median_IBI_s",
    "Suppression_Ratio_SR",
    "Bilateral_Synchrony_BSI",
    "CWT_Delta_PLV",
    "CWT_Suppression_dB",
    "Sample_Entropy_Cz",
    "PAC_Patient_Pooled_MI",
    "Aperiodic_1f_Exponent",
    "Beta_Excess_Over_1f_dB",
    "Tort_PAC_MI",
    "PAC_Modulation_Index",
    "Template_Similarity",
)

_SKIP_NUMERIC_MEDIAN_COLS: frozenset[str] = frozenset(
    {
        "Timestamp_s",
        "Raw_Cluster",
        "Ordinal_Rank",
        "HMM_Ordinal_Rank",
        "Latent_X",
        "Latent_Y",
        "PAZ_Warning",
    }
)

_METRIC_LABELS: dict[str, str] = {
    "Peak_to_Peak_uV": "Peak-to-Peak Amplitude (uV)",
    "Periodicity_Index_PI": "Periodicity Index (PI)",
    "Inter_Burst_Interval_s": "Inter-Burst Interval (s)",
    "Rolling_Median_IBI_s": "Rolling Median IBI (s)",
    "Suppression_Ratio_SR": "Suppression Ratio (%)",
    "Bilateral_Synchrony_BSI": "Bilateral Synchrony (BSI)",
    "CWT_Delta_PLV": "Delta Phase-Locking (PLV)",
    "CWT_Suppression_dB": "Post-Burst ERSP Drop (dB)",
    "Sample_Entropy_Cz": "Sample Entropy (Cz)",
    "PAC_Patient_Pooled_MI": "Patient-Pooled Tort PAC MI (Unbiased)",
    "Aperiodic_1f_Exponent": "Aperiodic 1/f Spectral Exponent",
    "Beta_Excess_Over_1f_dB": "Beta Excess Over 1/f Floor (dB)",
    "Tort_PAC_MI": "Tort PAC Modulation Index",
    "PAC_Modulation_Index": "Single-Burst Tort PAC MI",
    "Template_Similarity": "Canonical Template Similarity",
    "Recording_Stereotypy_R": "Waveform Stereotypy (R)",
}

_BIDS_SUB_SES_RE = re.compile(r"^(sub-[A-Za-z0-9]+)_ses-(\d{8})(?:_.*)?$", flags=re.IGNORECASE)
_DATE_SUFFIX_RE = re.compile(r"^(.+?)[_-](?:ses[-_]?)?(\d{8}|\d{4}-\d{2}-\d{2})(?:[_-].*)?$")
_VISIT_SUFFIX_RE = re.compile(
    r"^(.+?)[_-](?:ses|visit|v|tp|session)[_-]?(\d+)$", flags=re.IGNORECASE
)


def _deterministic_mode(series: pd.Series, preferred_order: Sequence[str] = ()) -> Any:
    """Return the modal non-null value with deterministic tie-breaking."""
    clean = series.dropna()
    if clean.empty:
        return np.nan
    counts = clean.value_counts()
    max_count = int(counts.iloc[0])
    tied = [idx for idx, cnt in counts.items() if int(cnt) == max_count]
    if len(tied) == 1:
        return tied[0]
    order_rank = {val: i for i, val in enumerate(preferred_order)}
    tied.sort(key=lambda v: (order_rank.get(str(v), len(order_rank)), str(v)))
    return tied[0]


def _benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving original order and NaNs."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    q_arr = np.full(p_arr.shape, np.nan, dtype=np.float64)
    valid_idx = np.where(np.isfinite(p_arr))[0]
    m = len(valid_idx)
    if m == 0:
        return q_arr

    p_valid = np.clip(p_arr[valid_idx], 0.0, 1.0)
    order = np.argsort(p_valid, kind="mergesort")
    sorted_p = p_valid[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = sorted_p * (float(m) / ranks)
    # Enforce monotonicity from largest rank down to 1
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)

    q_valid = np.empty(m, dtype=np.float64)
    q_valid[order] = monotone_q
    q_arr[valid_idx] = q_valid
    return q_arr


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> tuple[float, str]:
    """Compute exact Cliff's delta in O((N + M) log M) time and O(N + M) memory via searchsorted."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    x_arr = x_arr[np.isfinite(x_arr)]
    y_arr = y_arr[np.isfinite(y_arr)]
    nx = int(x_arr.size)
    ny = int(y_arr.size)
    if nx == 0 or ny == 0:
        return 0.0, "negligible"
    y_sorted = np.sort(y_arr)
    n_less = np.searchsorted(y_sorted, x_arr, side="left")
    n_le = np.searchsorted(y_sorted, x_arr, side="right")
    n_greater = ny - n_le
    delta = float((np.sum(n_less) - np.sum(n_greater)) / float(nx * ny))
    abs_d = abs(delta)
    if abs_d < 0.147:
        mag = "negligible"
    elif abs_d < 0.33:
        mag = "small"
    elif abs_d < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return delta, mag


def _ordered_groups(values: Sequence[Any], group_col: str) -> list[str]:
    unique_vals = [str(v) for v in pd.Series(list(values)).dropna().unique()]
    if group_col in ("Morphology_Cluster", "HMM_Morphology_Cluster"):
        preferred = list(CLUSTER_ORDER)
    elif group_col == "Clinical_Jabbour_Stage":
        preferred = list(JABBOUR_STAGES)
    else:
        preferred = []
    rank = {name: i for i, name in enumerate(preferred)}
    return sorted(unique_vals, key=lambda g: (rank.get(g, len(rank)), g))


def _resolve_metrics(df: pd.DataFrame, metrics: Sequence[str] | None) -> list[str]:
    if metrics is not None:
        resolved: list[str] = []
        for m in metrics:
            if m in df.columns:
                resolved.append(m)
            elif m == "Tort_PAC_MI" and "PAC_Modulation_Index" in df.columns:
                resolved.append("PAC_Modulation_Index")
            elif m == "PAC_Modulation_Index" and "Tort_PAC_MI" in df.columns:
                resolved.append("Tort_PAC_MI")
        return list(dict.fromkeys(resolved))

    selected: list[str] = []
    for col in DEFAULT_BIOMARKERS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            # Avoid testing both if aliased identically
            if col == "PAC_Modulation_Index" and "Tort_PAC_MI" in selected:
                continue
            selected.append(col)
    return selected


def aggregate_patient_level(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate burst-level cohort rows to one row per `Patient_ID` (anti-pseudoreplication).

    Computes per-patient medians across numeric biomarkers (`Peak_to_Peak_uV`,
    `Periodicity_Index_PI`, `Inter_Burst_Interval_s`, `Suppression_Ratio_SR`,
    `CWT_Delta_PLV`, `Sample_Entropy_Cz`, `Tort_PAC_MI` / `PAC_Modulation_Index`,
    `Template_Similarity`, etc.) and deterministic modal labels for `Morphology_Cluster`,
    `HMM_Morphology_Cluster`, and `Clinical_Jabbour_Stage`.
    """
    if "Patient_ID" not in df.columns:
        raise ValueError("DataFrame must contain a 'Patient_ID' column for patient-level aggregation.")

    if df.empty:
        return df.copy()

    numeric_cols = [
        c
        for c in df.columns
        if c != "Patient_ID"
        and c not in _SKIP_NUMERIC_MEDIAN_COLS
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    grouped = df.groupby("Patient_ID", sort=True)
    med_df = (
        grouped[numeric_cols].median()
        if numeric_cols
        else pd.DataFrame(index=grouped.size().index)
    )
    med_df.insert(0, "Burst_Count", grouped.size().astype(int))
    med_df.insert(0, "Patient_ID", med_df.index.tolist())

    if "PAZ_Warning" in df.columns:
        paz_s = df["PAZ_Warning"].fillna(False).astype(bool)
        paz_grp = paz_s.groupby(df["Patient_ID"], sort=True)
        med_df["PAZ_Warning_Count"] = paz_grp.sum().astype(int)
        med_df["PAZ_Warning_Rate"] = paz_grp.mean().astype(float)

    if "Morphology_Cluster" in df.columns:
        med_df["Morphology_Cluster"] = grouped["Morphology_Cluster"].apply(
            lambda s: _deterministic_mode(s, CLUSTER_ORDER)
        )
    if "HMM_Morphology_Cluster" in df.columns:
        med_df["HMM_Morphology_Cluster"] = grouped["HMM_Morphology_Cluster"].apply(
            lambda s: _deterministic_mode(s, CLUSTER_ORDER)
        )
        med_df["HMM_State_Count"] = grouped["HMM_Morphology_Cluster"].nunique(dropna=True).astype(int)
        burn_mask = (df["HMM_Morphology_Cluster"].astype(str) == CLUSTER_ORDER[2]).where(
            df["HMM_Morphology_Cluster"].notna(), np.nan
        )
        med_df["HMM_Burnout_Fraction"] = burn_mask.groupby(df["Patient_ID"], sort=True).mean().astype(float)
        if "Timestamp_s" in df.columns:
            ord_s = (
                df[["Patient_ID", "Timestamp_s", "HMM_Morphology_Cluster"]]
                .dropna(subset=["HMM_Morphology_Cluster"])
                .sort_values(["Patient_ID", "Timestamp_s"])
            )
            sw_s = ord_s.groupby("Patient_ID", sort=True)["HMM_Morphology_Cluster"].apply(
                lambda s: int((s.astype(str) != s.astype(str).shift()).sum() - 1) if len(s) > 1 else 0
            )
            med_df["HMM_Transitions"] = med_df.index.map(sw_s).fillna(0).astype(int)
        else:
            med_df["HMM_Transitions"] = 0
    if "Clinical_Jabbour_Stage" in df.columns:
        med_df["Clinical_Jabbour_Stage"] = grouped["Clinical_Jabbour_Stage"].apply(
            lambda s: _deterministic_mode(s, JABBOUR_STAGES)
        )

    for meta_col in ("Base_Patient_ID", "Visit_Date", "Sex", "Recording_Differential_Verdict"):
        if meta_col in df.columns:
            med_df[meta_col] = grouped[meta_col].apply(
                lambda s: s.dropna().iloc[0] if not s.dropna().empty else np.nan
            )

    return med_df.reset_index(drop=True)


def run_cohort_hypothesis_tests(
    df: pd.DataFrame,
    group_col: str = "Morphology_Cluster",
    metrics: Sequence[str] | None = None,
    patient_level: bool = True,
) -> dict[str, Any]:
    """
    Run anti-pseudoreplication Kruskal-Wallis omnibus tests and pairwise Mann-Whitney U
    tests with Benjamini-Hochberg FDR (`q_value`) and Cliff's delta effect size.

    When `patient_level=True` and `Patient_ID` has repeated rows, aggregates to patient
    medians before hypothesis testing.
    """
    if group_col not in df.columns:
        raise ValueError(f"Grouping column '{group_col}' not found in DataFrame.")

    if patient_level and "Patient_ID" in df.columns and df["Patient_ID"].nunique() < len(df):
        work_df = aggregate_patient_level(df)
    else:
        work_df = df.copy()

    groups = _ordered_groups(work_df[group_col].tolist(), group_col)
    metric_cols = _resolve_metrics(work_df, metrics)

    omnibus_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for metric in metric_cols:
        sub = work_df[[group_col, metric]].copy()
        sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
        sub = sub.dropna(subset=[group_col, metric])

        group_arrays: dict[str, np.ndarray] = {}
        for grp_name in groups:
            vals = sub.loc[sub[group_col].astype(str) == grp_name, metric].to_numpy(dtype=np.float64)
            if len(vals) > 0:
                group_arrays[grp_name] = vals
                q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                summary_rows.append(
                    {
                        "metric": metric,
                        "group": grp_name,
                        "n": int(len(vals)),
                        "median": float(med),
                        "q25": float(q25),
                        "q75": float(q75),
                        "iqr": float(q75 - q25),
                    }
                )

        active_groups = [g for g in groups if g in group_arrays]
        n_total = int(sum(len(v) for v in group_arrays.values()))
        if len(active_groups) >= 2 and n_total >= 2:
            arrays = [group_arrays[g] for g in active_groups]
            try:
                kw_stat, kw_p = kruskal(*arrays)
                kw_stat_f = float(kw_stat)
                kw_p_f = float(kw_p)
            except ValueError:
                kw_stat_f = 0.0
                kw_p_f = 1.0
        else:
            kw_stat_f = np.nan
            kw_p_f = np.nan

        omnibus_rows.append(
            {
                "metric": metric,
                "kw_stat": kw_stat_f,
                "p_value": kw_p_f,
                "n_groups": int(len(active_groups)),
                "n_patients": n_total,
            }
        )

        for g1, g2 in itertools.combinations(active_groups, 2):
            x = group_arrays[g1]
            y = group_arrays[g2]
            if len(x) >= 1 and len(y) >= 1:
                try:
                    u_stat, mw_p = mannwhitneyu(x, y, alternative="two-sided")
                    u_f = float(u_stat)
                    mw_p_f = float(mw_p)
                except ValueError:
                    u_f = 0.0
                    mw_p_f = 1.0
                delta, mag = _cliffs_delta(x, y)
            else:
                u_f = np.nan
                mw_p_f = np.nan
                delta = 0.0
                mag = "negligible"

            pairwise_rows.append(
                {
                    "metric": metric,
                    "group_1": g1,
                    "group_2": g2,
                    "n_1": int(len(x)),
                    "n_2": int(len(y)),
                    "u_stat": u_f,
                    "p_value": mw_p_f,
                    "delta": float(delta),
                    "magnitude": mag,
                }
            )

    omnibus_df = pd.DataFrame(omnibus_rows)
    if not omnibus_df.empty:
        omnibus_df["q_value"] = _benjamini_hochberg(omnibus_df["p_value"].to_numpy())
        omnibus_df["significant_fdr"] = omnibus_df["q_value"].fillna(1.0) < 0.05
    else:
        omnibus_df = pd.DataFrame(
            columns=["metric", "kw_stat", "p_value", "q_value", "n_groups", "n_patients", "significant_fdr"]
        )

    pairwise_df = pd.DataFrame(pairwise_rows)
    if not pairwise_df.empty:
        pairwise_df["q_value"] = _benjamini_hochberg(pairwise_df["p_value"].to_numpy())
        pairwise_df["significant_fdr"] = pairwise_df["q_value"].fillna(1.0) < 0.05
    else:
        pairwise_df = pd.DataFrame(
            columns=[
                "metric",
                "group_1",
                "group_2",
                "n_1",
                "n_2",
                "u_stat",
                "p_value",
                "q_value",
                "delta",
                "magnitude",
                "significant_fdr",
            ]
        )

    summary_df = pd.DataFrame(
        summary_rows, columns=["metric", "group", "n", "median", "q25", "q75", "iqr"]
    )

    return {
        "omnibus": omnibus_df,
        "pairwise": pairwise_df,
        "group_summary": summary_df,
        "n_patients": int(len(work_df)),
        "group_col": group_col,
        "groups": groups,
    }


def _escape_latex(text: str) -> str:
    replacements = (
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
    )
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def _format_metric_value(metric: str, val: float) -> str:
    if not np.isfinite(val):
        return "--"
    if metric == "PAC_Patient_Pooled_MI":
        return f"{val:.4f}"
    if metric in ("CWT_Delta_PLV", "Tort_PAC_MI", "PAC_Modulation_Index", "Bilateral_Synchrony_BSI", "Recording_Stereotypy_R"):
        return f"{val:.3f}"
    if metric in ("Peak_to_Peak_uV", "Periodicity_Index_PI", "Suppression_Ratio_SR"):
        return f"{val:.1f}"
    return f"{val:.2f}"


def _format_pval(p: float) -> str:
    if not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def export_latex_table1(
    patient_df: pd.DataFrame,
    group_col: str = "Morphology_Cluster",
    metrics: Sequence[str] | None = None,
) -> str:
    """
    Generate a clean LaTeX `tabular` Table 1 summarizing patient-level Median [Q1--Q3]
    across groups alongside Kruskal-Wallis p-values and Benjamini-Hochberg FDR q-values.
    """
    if "Patient_ID" in patient_df.columns and patient_df["Patient_ID"].nunique() < len(patient_df):
        work_df = aggregate_patient_level(patient_df)
    else:
        work_df = patient_df.copy()

    stats_res = run_cohort_hypothesis_tests(
        work_df, group_col=group_col, metrics=metrics, patient_level=False
    )
    groups: list[str] = stats_res["groups"]
    omnibus_df: pd.DataFrame = stats_res["omnibus"]
    summary_df: pd.DataFrame = stats_res["group_summary"]

    group_counts = {
        g: int((work_df[group_col].astype(str) == g).sum())
        for g in groups
    }

    col_spec = "l" + ("c" * len(groups)) + "cc"
    header_cells = ["Biomarker"]
    for g in groups:
        header_cells.append(f"{_escape_latex(g)} (n={group_counts[g]})")
    header_cells.extend(["KW p-value", "FDR q-value"])

    lines: list[str] = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\hline",
        " & ".join(header_cells) + " \\\\",
        "\\hline",
    ]

    summary_lookup = {
        (row["metric"], row["group"]): row
        for _, row in summary_df.iterrows()
    }

    for _, omni in omnibus_df.iterrows():
        metric = str(omni["metric"])
        label = _escape_latex(_METRIC_LABELS.get(metric, metric))
        row_cells = [label]
        for g in groups:
            cell_info = summary_lookup.get((metric, g))
            if cell_info is None:
                row_cells.append("--")
            else:
                med_s = _format_metric_value(metric, float(cell_info["median"]))
                q25_s = _format_metric_value(metric, float(cell_info["q25"]))
                q75_s = _format_metric_value(metric, float(cell_info["q75"]))
                row_cells.append(f"{med_s} [{q25_s}--{q75_s}]")

        row_cells.append(_format_pval(float(omni["p_value"])))
        row_cells.append(_format_pval(float(omni["q_value"])))
        lines.append(" & ".join(row_cells) + " \\\\")

    lines.extend(["\\hline", "\\end{tabular}"])
    return "\n".join(lines)


def _clean_str(val: Any) -> str:
    """Convert optional scalar to stripped string, treating NaN/None/null literals as empty."""
    if val is None or pd.isna(val):
        return ""
    text = str(val).strip()
    if text.lower() in ("", "nan", "none", "nat", "null"):
        return ""
    return text


def _parse_visit_identity(row: Any) -> tuple[str, pd.Timestamp | None, int | None, str]:
    """Extract `(base_patient_id, visit_ts, session_order, visit_label)` from a row."""
    raw_pat = _clean_str(row.get("Patient_ID")) or "UNKNOWN"
    base_pat = _clean_str(row.get("Base_Patient_ID"))
    visit_date_str = _clean_str(row.get("Visit_Date"))
    session_order_raw = row.get("Session_Order", None)
    recording_id = _clean_str(row.get("Recording_ID")) or _clean_str(row.get("Source_File"))

    parsed_ts: pd.Timestamp | None = None
    if visit_date_str:
        ts_try = pd.to_datetime(visit_date_str, errors="coerce")
        if pd.notna(ts_try):
            parsed_ts = pd.Timestamp(ts_try)
            if parsed_ts.tzinfo is not None:
                parsed_ts = parsed_ts.tz_localize(None)

    sess_ord: int | None = None
    if session_order_raw is not None and not pd.isna(session_order_raw):
        try:
            sess_ord = int(session_order_raw)
        except (TypeError, ValueError):
            sess_ord = None

    candidate_id = recording_id if recording_id else raw_pat

    # 1. Try BIDS pattern sub-<ID>_ses-<YYYYMMDD>
    m_bids = _BIDS_SUB_SES_RE.match(candidate_id) or _BIDS_SUB_SES_RE.match(raw_pat)
    if m_bids:
        if not base_pat:
            base_pat = m_bids.group(1)
        ses_digits = m_bids.group(2)
        if parsed_ts is None:
            try:
                parsed_ts = pd.Timestamp(dt.datetime.strptime(ses_digits, "%Y%m%d"))
            except ValueError:
                pass
        if sess_ord is None and ses_digits.isdigit():
            sess_ord = int(ses_digits)
        visit_label = parsed_ts.strftime("%Y-%m-%d") if parsed_ts is not None else f"ses-{ses_digits}"
        return base_pat, parsed_ts, sess_ord, visit_label

    # 2. Try date suffix pattern (<base>_20240115 or <base>_2024-01-15)
    m_date = _DATE_SUFFIX_RE.match(candidate_id) or _DATE_SUFFIX_RE.match(raw_pat)
    if m_date:
        if not base_pat:
            base_pat = m_date.group(1)
        date_str = m_date.group(2)
        if parsed_ts is None:
            ts_try = pd.to_datetime(date_str, errors="coerce")
            if pd.notna(ts_try):
                parsed_ts = pd.Timestamp(ts_try)
                if parsed_ts.tzinfo is not None:
                    parsed_ts = parsed_ts.tz_localize(None)
        visit_label = parsed_ts.strftime("%Y-%m-%d") if parsed_ts is not None else date_str
        return base_pat, parsed_ts, sess_ord, visit_label

    # 3. Try numeric visit/session suffix (<base>_v2, <base>_visit3, <base>_ses2)
    m_vis = _VISIT_SUFFIX_RE.match(candidate_id) or _VISIT_SUFFIX_RE.match(raw_pat)
    if m_vis:
        if not base_pat:
            base_pat = m_vis.group(1)
        if sess_ord is None:
            sess_ord = int(m_vis.group(2))
        visit_label = parsed_ts.strftime("%Y-%m-%d") if parsed_ts is not None else f"visit-{sess_ord}"
        return base_pat, parsed_ts, sess_ord, visit_label

    if not base_pat:
        base_pat = raw_pat
    visit_label = (
        parsed_ts.strftime("%Y-%m-%d")
        if parsed_ts is not None
        else (f"visit-{sess_ord}" if sess_ord is not None else raw_pat)
    )
    return base_pat, parsed_ts, sess_ord, visit_label


def compute_longitudinal_progression(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-patient longitudinal visit deltas and monthly progression velocities
    (`delta_ibi_per_month`, `delta_plv_per_month`, `delta_sr_per_month`).

    Parses `Visit_Date` / session order from explicit columns (`Visit_Date`,
    `Base_Patient_ID`, `Session_Order`) and/or BIDS/visit filename & `Patient_ID` patterns.
    """
    expected_cols = [
        "base_patient_id",
        "from_visit",
        "to_visit",
        "from_date",
        "to_date",
        "delta_months",
        "delta_ibi_s",
        "delta_plv",
        "delta_sr",
        "delta_ibi_per_month",
        "delta_plv_per_month",
        "delta_sr_per_month",
        "from_stage",
        "to_stage",
        "stage_changed",
        "n_visits",
    ]
    if df.empty or "Patient_ID" not in df.columns:
        return pd.DataFrame(columns=expected_cols)

    id_cols = [
        c
        for c in ("Patient_ID", "Base_Patient_ID", "Visit_Date", "Session_ID", "Session_Order", "Recording_ID", "EDF_File")
        if c in df.columns
    ]
    uniq_df = df[id_cols].drop_duplicates().copy()
    parsed_meta: list[dict[str, Any]] = []
    for _, row in uniq_df.iterrows():
        base_pat, parsed_ts, sess_ord, visit_label = _parse_visit_identity(row)
        parsed_meta.append(
            {
                "_base_patient_id": base_pat,
                "_visit_ts": parsed_ts,
                "_sess_ord": sess_ord if sess_ord is not None else -1,
                "_visit_label": visit_label,
            }
        )
    uniq_meta = pd.concat([uniq_df.reset_index(drop=True), pd.DataFrame(parsed_meta)], axis=1)
    work = df.merge(uniq_meta, on=id_cols, how="left")

    # Summarize per (base_patient_id, visit_label)
    visit_rows: list[dict[str, Any]] = []
    for (base_pat, visit_label), grp in work.groupby(["_base_patient_id", "_visit_label"], sort=False):
        ts_vals = grp["_visit_ts"].dropna()
        v_ts = ts_vals.iloc[0] if not ts_vals.empty else pd.NaT
        ord_vals = grp.loc[grp["_sess_ord"] >= 0, "_sess_ord"]
        v_ord = int(ord_vals.iloc[0]) if not ord_vals.empty else np.nan

        ibi_col = (
            "Inter_Burst_Interval_s"
            if "Inter_Burst_Interval_s" in grp.columns
            and pd.to_numeric(grp["Inter_Burst_Interval_s"], errors="coerce").notna().any()
            else ("Rolling_Median_IBI_s" if "Rolling_Median_IBI_s" in grp.columns else None)
        )
        ibi_med = (
            float(pd.to_numeric(grp[ibi_col], errors="coerce").median())
            if ibi_col is not None
            else np.nan
        )
        plv_med = (
            float(pd.to_numeric(grp["CWT_Delta_PLV"], errors="coerce").median())
            if "CWT_Delta_PLV" in grp.columns
            else np.nan
        )
        sr_med = (
            float(pd.to_numeric(grp["Suppression_Ratio_SR"], errors="coerce").median())
            if "Suppression_Ratio_SR" in grp.columns
            else np.nan
        )
        stage_mode = (
            str(_deterministic_mode(grp["Clinical_Jabbour_Stage"], JABBOUR_STAGES))
            if "Clinical_Jabbour_Stage" in grp.columns
            else "Unknown"
        )

        visit_rows.append(
            {
                "base_patient_id": base_pat,
                "visit_label": str(visit_label),
                "visit_ts": v_ts,
                "sess_ord": v_ord,
                "ibi_s": ibi_med,
                "plv": plv_med,
                "sr": sr_med,
                "stage": stage_mode,
            }
        )

    visits_df = pd.DataFrame(visit_rows)
    if visits_df.empty:
        return pd.DataFrame(columns=expected_cols)

    transitions: list[dict[str, Any]] = []
    for base_pat, p_visits in visits_df.groupby("base_patient_id", sort=True):
        if len(p_visits) < 2:
            continue

        p_sorted = p_visits.sort_values(
            by=["visit_ts", "sess_ord", "visit_label"],
            ascending=[True, True, True],
            na_position="last",
        ).reset_index(drop=True)
        n_visits = int(len(p_sorted))

        for i in range(1, n_visits):
            prev = p_sorted.iloc[i - 1]
            curr = p_sorted.iloc[i]

            t_prev = prev["visit_ts"]
            t_curr = curr["visit_ts"]
            if pd.notna(t_prev) and pd.notna(t_curr):
                delta_days = float((pd.Timestamp(t_curr) - pd.Timestamp(t_prev)).total_seconds() / 86400.0)
                delta_months = delta_days / 30.4375 if delta_days > 0 else np.nan
                from_date = pd.Timestamp(t_prev).strftime("%Y-%m-%d")
                to_date = pd.Timestamp(t_curr).strftime("%Y-%m-%d")
            else:
                delta_months = np.nan
                from_date = None
                to_date = None

            d_ibi = float(curr["ibi_s"] - prev["ibi_s"]) if (np.isfinite(curr["ibi_s"]) and np.isfinite(prev["ibi_s"])) else np.nan
            d_plv = float(curr["plv"] - prev["plv"]) if (np.isfinite(curr["plv"]) and np.isfinite(prev["plv"])) else np.nan
            d_sr = float(curr["sr"] - prev["sr"]) if (np.isfinite(curr["sr"]) and np.isfinite(prev["sr"])) else np.nan

            valid_dt = delta_months is not None and np.isfinite(delta_months) and delta_months > 0.0
            v_ibi = float(d_ibi / delta_months) if (valid_dt and np.isfinite(d_ibi)) else np.nan
            v_plv = float(d_plv / delta_months) if (valid_dt and np.isfinite(d_plv)) else np.nan
            v_sr = float(d_sr / delta_months) if (valid_dt and np.isfinite(d_sr)) else np.nan

            transitions.append(
                {
                    "base_patient_id": str(base_pat),
                    "from_visit": str(prev["visit_label"]),
                    "to_visit": str(curr["visit_label"]),
                    "from_date": from_date,
                    "to_date": to_date,
                    "delta_months": float(delta_months) if np.isfinite(delta_months) else np.nan,
                    "delta_ibi_s": d_ibi,
                    "delta_plv": d_plv,
                    "delta_sr": d_sr,
                    "delta_ibi_per_month": v_ibi,
                    "delta_plv_per_month": v_plv,
                    "delta_sr_per_month": v_sr,
                    "from_stage": str(prev["stage"]),
                    "to_stage": str(curr["stage"]),
                    "stage_changed": bool(str(prev["stage"]) != str(curr["stage"])),
                    "n_visits": n_visits,
                }
            )

    return pd.DataFrame(transitions, columns=expected_cols)


# ==============================================================================
# 4. Research Analytics: HMM State-Switching, Clinical Metadata & Diff Atlas
# ==============================================================================
def _partial_spearman_rank(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> tuple[float, float]:
    """Rank-based partial Spearman correlation of `x` and `y` controlling for `covariates`."""
    rx = pd.Series(x).rank().to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64)
    cov_2d = covariates[:, None] if covariates.ndim == 1 else covariates
    rc = np.column_stack(
        [pd.Series(cov_2d[:, j]).rank().to_numpy(dtype=np.float64) for j in range(cov_2d.shape[1])]
    )
    design = np.column_stack([np.ones(len(rx)), rc])
    bx, _, _, _ = np.linalg.lstsq(design, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
    rho, p_val = spearmanr(rx - design @ bx, ry - design @ by)
    return float(rho) if np.isfinite(rho) else np.nan, float(p_val) if np.isfinite(p_val) else np.nan


def analyze_hmm_state_switching_mechanisms(df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """
    Non-circular audit of within-recording burst dynamics & HMM state switching:
    1) Tests STRICTLY EXOGENOUS (non-HMM!) arousal/artifact/timing proxies between
       Classic and Transitional/Burnout states using patient-paired medians (eliminating
       circularity from testing HMM emission inputs).
    2) Runs a pre-HMM chronological lag-1 autocorrelation permutation test (real order vs.
       within-patient shuffled null) on raw continuous biomarkers (`Suppression_Ratio_SR`,
       `Peak_to_Peak_uV`, `PAC_Modulation_Index`, `PreBurst_Vigilance_Ratio`, and raw GMM
       `Ordinal_Rank`) to verify genuine multi-minute temporal continuity vs i.i.d. noise.
    """
    if df.empty or "HMM_Morphology_Cluster" not in df.columns or "Patient_ID" not in df.columns:
        return {
            "n_patients": 0,
            "n_bursts": 0,
            "patients_multistate": 0,
            "patients_all3": 0,
            "median_transitions": 0.0,
            "transition_matrix": pd.DataFrame(0, index=list(CLUSTER_ORDER), columns=list(CLUSTER_ORDER)),
            "arousal_tests": pd.DataFrame(),
            "fatigue_tests": pd.DataFrame(),
            "temporal_continuity": pd.DataFrame(),
            "time_drift_summary": {},
            "mechanism_verdict": "Insufficient HMM data for state-switching confounder audit.",
        }

    sort_cols = ["Patient_ID", "Timestamp_s"] if "Timestamp_s" in df.columns else ["Patient_ID"]
    work = df.sort_values(sort_cols).copy().reset_index(drop=True)
    rank_lookup = {name: i for i, name in enumerate(CLUSTER_ORDER)}
    work["_hmm_rank"] = work["HMM_Morphology_Cluster"].astype(str).map(rank_lookup)

    trans_counts = pd.DataFrame(0, index=list(CLUSTER_ORDER), columns=list(CLUSTER_ORDER), dtype=int)
    per_pat_switches: list[int] = []
    per_pat_nstates: list[int] = []
    time_rhos: list[float] = []

    work["_prev_ibi"] = np.nan
    work["_norm_time"] = np.nan

    rng = np.random.default_rng(seed)
    lag1_cols = [
        ("Suppression_Ratio_SR", "Inter-Burst Suppression Ratio (Pre-HMM)"),
        ("Peak_to_Peak_uV", "Burst Voltage uV (Pre-HMM)"),
        ("PAC_Modulation_Index", "Delta-Beta PAC MI (Pre-HMM)"),
        ("PreBurst_Vigilance_Ratio", "Pre-Burst Vigilance Ratio (Exogenous)"),
        ("Ordinal_Rank", "Raw GMM Cluster Rank (Pre-HMM)"),
    ]
    lag1_real: dict[str, list[float]] = {c: [] for c, _ in lag1_cols if c in work.columns}
    lag1_shuf: dict[str, list[float]] = {c: [] for c in lag1_real}

    for _, grp in work.groupby("Patient_ID", sort=False):
        idx = grp.index.to_numpy()
        states = grp["HMM_Morphology_Cluster"].astype(str).tolist()
        ranks = grp["_hmm_rank"].to_numpy(dtype=np.float64)
        per_pat_nstates.append(int(len(set(states))))
        per_pat_switches.append(int(sum(1 for a, b in zip(states[:-1], states[1:]) if a != b)))
        for a, b in zip(states[:-1], states[1:]):
            if a in trans_counts.index and b in trans_counts.columns:
                trans_counts.loc[a, b] += 1

        if len(idx) > 1:
            if "Inter_Burst_Interval_s" in grp.columns:
                work.loc[idx[1:], "_prev_ibi"] = pd.to_numeric(
                    grp["Inter_Burst_Interval_s"], errors="coerce"
                ).to_numpy()[:-1]
            if "Timestamp_s" in grp.columns:
                t_vals = pd.to_numeric(grp["Timestamp_s"], errors="coerce").to_numpy(dtype=np.float64)
                t_span = max(float(np.nanmax(t_vals) - np.nanmin(t_vals)), 1e-6)
                norm_t = (t_vals - np.nanmin(t_vals)) / t_span
                work.loc[idx, "_norm_time"] = norm_t
                valid_t = np.isfinite(norm_t) & np.isfinite(ranks)
                if np.sum(valid_t) >= 5 and len(np.unique(ranks[valid_t])) >= 2:
                    rho_t, _ = spearmanr(norm_t[valid_t], ranks[valid_t])
                    if np.isfinite(rho_t):
                        time_rhos.append(float(rho_t))

        if len(idx) >= 10:
            for col in lag1_real:
                v = pd.to_numeric(grp[col], errors="coerce").to_numpy(dtype=np.float64)
                v = v[np.isfinite(v)]
                if len(v) >= 10 and np.std(v[:-1]) > 1e-8 and np.std(v[1:]) > 1e-8:
                    r1 = float(np.corrcoef(v[:-1], v[1:])[0, 1])
                    # Average over 25 shuffled permutations per patient for low-variance null expectation
                    shuf_rs: list[float] = []
                    for _ in range(25):
                        perm_v = rng.permutation(v)
                        if np.std(perm_v[:-1]) > 1e-8 and np.std(perm_v[1:]) > 1e-8:
                            rv_s = float(np.corrcoef(perm_v[:-1], perm_v[1:])[0, 1])
                            if np.isfinite(rv_s):
                                shuf_rs.append(rv_s)
                    if np.isfinite(r1) and shuf_rs:
                        lag1_real[col].append(r1)
                        lag1_shuf[col].append(float(np.mean(shuf_rs)))

    work["_is_degraded"] = np.where(work["_hmm_rank"] == 0, 0, np.where(work["_hmm_rank"] >= 1, 1, -1))
    valid_deg = work[work["_is_degraded"] >= 0]

    def _run_exogenous_tests(
        feat_specs: list[tuple[str, str]],
        hypothesis: str,
    ) -> pd.DataFrame:
        """Vectorized patient-paired comparisons on STRICTLY EXOGENOUS (non-HMM) features."""
        avail_cols = [col for col, _ in feat_specs if col in valid_deg.columns]
        if not avail_cols or valid_deg.empty:
            return pd.DataFrame()
        num_block = valid_deg[avail_cols].apply(pd.to_numeric, errors="coerce")
        g_key = [valid_deg["Patient_ID"], valid_deg["_is_degraded"]]
        med_tbl = num_block.groupby(g_key, sort=False).median()
        cnt_tbl = num_block.groupby(g_key, sort=False).count()

        rows: list[dict[str, Any]] = []
        for col, label in feat_specs:
            if col not in avail_cols:
                continue
            m_unstack = med_tbl[col].unstack(fill_value=np.nan)
            c_unstack = cnt_tbl[col].unstack(fill_value=0)
            if 0 not in m_unstack.columns or 1 not in m_unstack.columns:
                continue
            paired_mask = (c_unstack[0] >= 2) & (c_unstack[1] >= 2) & m_unstack[0].notna() & m_unstack[1].notna()
            c_arr = m_unstack.loc[paired_mask, 0].to_numpy(dtype=np.float64)
            d_arr = m_unstack.loc[paired_mask, 1].to_numpy(dtype=np.float64)
            if len(c_arr) >= 3:
                diffs = d_arr - c_arr
                if np.all(np.abs(diffs) <= 1e-12):
                    p_f = 1.0
                else:
                    try:
                        _, p_val = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
                        p_f = float(p_val) if np.isfinite(p_val) else 1.0
                    except ValueError:
                        p_f = 1.0
                delta, mag = _cliffs_delta(d_arr, c_arr)
                rows.append(
                    {
                        "hypothesis": hypothesis,
                        "feature": col,
                        "label": label,
                        "classic_median": float(np.median(c_arr)),
                        "degraded_median": float(np.median(d_arr)),
                        "within_pat_median_shift": float(np.median(d_arr - c_arr)),
                        "n_paired_patients": int(len(c_arr)),
                        "cliffs_delta": float(delta),
                        "effect_magnitude": mag,
                        "p_value": p_f,
                    }
                )
        out_df = pd.DataFrame(rows)
        if not out_df.empty:
            out_df["q_value"] = _benjamini_hochberg(out_df["p_value"].to_numpy())
            out_df["significant_fdr"] = out_df["q_value"].fillna(1.0) < 0.05
        return out_df

    # Strictly EXOGENOUS (NEVER used as HMM emission features!)
    arousal_df = _run_exogenous_tests(
        [
            ("PreBurst_Vigilance_Ratio", "Pre-Burst (Theta+Alpha)/Delta Vigilance [Exogenous]"),
            ("EMG_HF_Ratio", "Wideband Muscle Tone 30-70 Hz [Exogenous]"),
            ("Frontal_EOG_Ratio", "Frontal Eye-Blink Activity [Exogenous]"),
            ("Spatial_Generality", "Spatial Scalp Generality [Exogenous]"),
            ("Electrode_Pop_Ratio", "Electrode-Pop Artifact Index [Exogenous]"),
        ],
        hypothesis="Arousal / Artifact Confounders (Exogenous)",
    )
    fatigue_df = _run_exogenous_tests(
        [
            ("_prev_ibi", "Preceding Inter-Burst Interval (s) [Exogenous]"),
            ("_norm_time", "Normalized Time-on-Task (0..1) [Exogenous]"),
            ("Macro_Periodicity_4_16s", "Macro-Periodicity 4-16s [Exogenous]"),
            ("Fast_Rhythmicity_05_35hz", "Fast Rhythmicity 0.5-3.5 Hz [Exogenous]"),
        ],
        hypothesis="Time-on-Task / Refractory Timing (Exogenous)",
    )

    temp_rows: list[dict[str, Any]] = []
    for col, lbl in lag1_cols:
        if col not in lag1_real or len(lag1_real[col]) < 3:
            continue
        r_arr = np.asarray(lag1_real[col], dtype=np.float64)
        s_arr = np.asarray(lag1_shuf[col], dtype=np.float64)
        diffs_l = r_arr - s_arr
        if np.all(np.abs(diffs_l) <= 1e-12):
            p_lf = 1.0
        else:
            try:
                _, p_l = wilcoxon(diffs_l, alternative="greater", zero_method="wilcox")
                p_lf = float(p_l) if np.isfinite(p_l) else 1.0
            except ValueError:
                p_lf = 1.0
        temp_rows.append(
            {
                "biomarker": lbl,
                "column": col,
                "n_patients": int(len(r_arr)),
                "real_lag1_r": round(float(np.median(r_arr)), 3),
                "shuffled_null_r": round(float(np.median(s_arr)), 3),
                "p_value": p_lf,
            }
        )
    temp_df = pd.DataFrame(temp_rows)
    if not temp_df.empty:
        temp_df["q_value"] = _benjamini_hochberg(temp_df["p_value"].to_numpy())
        temp_df["significant_fdr"] = temp_df["q_value"].fillna(1.0) < 0.05

    n_pats = int(len(per_pat_nstates))
    n_multi = int(sum(1 for x in per_pat_nstates if x >= 2))
    n_all3 = int(sum(1 for x in per_pat_nstates if x >= 3))
    med_sw = float(np.median(per_pat_switches)) if per_pat_switches else 0.0
    med_time_rho = float(np.median(time_rhos)) if time_rhos else 0.0
    pos_drift_frac = float(np.mean([r > 0.0 for r in time_rhos])) if time_rhos else 0.0

    arousal_strong = (
        bool((arousal_df["cliffs_delta"].abs() >= 0.147).any() and (arousal_df["significant_fdr"]).any())
        if not arousal_df.empty
        else False
    )
    fatigue_strong = (
        bool((fatigue_df["cliffs_delta"].abs() >= 0.147).any() and (fatigue_df["significant_fdr"]).any())
        if not fatigue_df.empty
        else False
    )
    sr_lag = (
        float(temp_df.loc[temp_df["column"] == "Suppression_Ratio_SR", "real_lag1_r"].iloc[0])
        if (not temp_df.empty and (temp_df["column"] == "Suppression_Ratio_SR").any())
        else 0.0
    )

    if not arousal_strong and not fatigue_strong and sr_lag >= 0.15:
        verdict = (
            f"Genuine Intrinsic Cortical Fluctuation (Confounder-Free): exogenous arousal/blink/EMG and "
            f"time-on-task proxies show negligible effect (|delta| < 0.147), while pre-HMM background suppression "
            f"exhibits strong real-time temporal continuity (lag-1 r={sr_lag:+.3f} vs shuffled null)."
        )
    elif arousal_strong and fatigue_strong:
        verdict = (
            "Mixed Exogenous Arousal + Timing Modulation: within-recording transitions track both "
            "exogenous vigilance/artifact proxies and inter-burst timing/time-on-task drift."
        )
    elif arousal_strong:
        verdict = (
            "Exogenous Arousal / Artifact Linked: transitions track non-HMM pre-burst vigilance, "
            "muscle tone (EMG), or ocular activity (EOG)."
        )
    elif fatigue_strong:
        verdict = (
            "Exogenous Timing / Fatigue Linked: transitions track preceding IBI or recording time-on-task."
        )
    else:
        verdict = (
            "Independent of Exogenous Arousal & Time-on-Task: negligible effect across all non-HMM "
            "vigilance, EMG, EOG, and recording-duration proxies."
        )

    return {
        "n_patients": n_pats,
        "n_bursts": int(len(work)),
        "patients_multistate": n_multi,
        "patients_all3": n_all3,
        "median_transitions": med_sw,
        "max_transitions": int(max(per_pat_switches)) if per_pat_switches else 0,
        "transition_matrix": trans_counts,
        "arousal_tests": arousal_df,
        "fatigue_tests": fatigue_df,
        "temporal_continuity": temp_df,
        "time_drift_summary": {
            "n_patients_tested": int(len(time_rhos)),
            "median_time_vs_severity_rho": med_time_rho,
            "fraction_positive_drift": pos_drift_frac,
        },
        "mechanism_verdict": verdict,
    }


def build_clinical_metadata_template(cohort_df: pd.DataFrame) -> pd.DataFrame:
    """Return a pre-populated de-identified CSV template for linking external clinical scores."""
    pat_df = aggregate_patient_level(cohort_df) if not cohort_df.empty else pd.DataFrame()
    if pat_df.empty:
        return pd.DataFrame(
            columns=[
                "Patient_ID",
                "Visit_Date",
                "Age_Years",
                "Sex",
                "Clinical_Jabbour_Chart_Stage",
                "NDI_Score",
                "CSF_Measles_IgG",
                "Disease_Duration_Months",
                "MRI_Lesion_Score",
                "Treatment_Regimen",
            ]
        )
    out = pd.DataFrame(
        {
            "Patient_ID": pat_df["Patient_ID"],
            "Visit_Date": pat_df["Visit_Date"] if "Visit_Date" in pat_df.columns else "",
            "Age_Years": pat_df["Age_Years"] if "Age_Years" in pat_df.columns else np.nan,
            "Sex": pat_df["Sex"] if "Sex" in pat_df.columns else "Unknown",
            "Clinical_Jabbour_Chart_Stage": np.nan,
            "NDI_Score": np.nan,
            "CSF_Measles_IgG": np.nan,
            "Disease_Duration_Months": np.nan,
            "MRI_Lesion_Score": np.nan,
            "Treatment_Regimen": "",
        }
    )
    return out


def correlate_clinical_metadata(
    cohort_df: pd.DataFrame,
    metadata_df: pd.DataFrame | None = None,
    biomarkers: Sequence[str] | None = None,
    deduplicate_subjects: bool = True,
) -> dict[str, Any]:
    """
    Correlate patient-level quantitative EEG biomarkers against built-in de-identified
    EDF demographics (`Age_Years`, `Sex`) and optional external clinical metadata
    (`NDI_Score`, `CSF_Measles_IgG`, `Disease_Duration_Months`, `MRI_Lesion_Score`, etc.)
    with Spearman rank correlation + BH FDR (`q_value`), voltage-controlled partial Spearman
    (for skull-thickness attenuation auditing on `Age_Years`), and group Mann-Whitney U tests.
    """
    pat_df = aggregate_patient_level(cohort_df) if not cohort_df.empty else pd.DataFrame()
    if pat_df.empty:
        return {
            "merged_df": pd.DataFrame(),
            "numeric_correlations": pd.DataFrame(),
            "group_comparisons": pd.DataFrame(),
        }

    merged = pat_df.copy()
    if deduplicate_subjects and "Base_Patient_ID" in merged.columns:
        sort_c = ["Base_Patient_ID", "Visit_Date", "Patient_ID"] if "Visit_Date" in merged.columns else ["Base_Patient_ID", "Patient_ID"]
        merged = (
            merged.sort_values(sort_c, na_position="last")
            .drop_duplicates(subset=["Base_Patient_ID"], keep="first")
            .reset_index(drop=True)
        )
    merged["Patient_ID_key"] = merged["Patient_ID"].astype(str).str.strip().str.upper()

    clinical_numeric_cols: list[str] = []
    clinical_cat_cols: list[str] = []

    # Merge external metadata FIRST so externally supplied Age_Years / Sex are included in filtering
    ext_added_cols: list[str] = []
    if metadata_df is not None and not metadata_df.empty and "Patient_ID" in metadata_df.columns:
        ext = metadata_df.copy()
        ext["Patient_ID_key"] = ext["Patient_ID"].astype(str).str.strip().str.upper()
        ext = ext.drop_duplicates(subset=["Patient_ID_key"], keep="first")
        skip_ext = {"Patient_ID", "Patient_ID_key", "Visit_Date"}
        new_ext_cols = [c for c in ext.columns if c not in skip_ext]
        # Avoid overwriting existing EEG biomarker columns; suffix if needed
        rename_map = {
            c: (f"Clinical_{c}" if c in merged.columns and c not in ("Age_Years", "Sex") else c)
            for c in new_ext_cols
        }
        ext_sub = ext[["Patient_ID_key"] + new_ext_cols].rename(columns=rename_map)
        # If external provides Age_Years/Sex, prefer non-null external overrides
        for demo_c in ("Age_Years", "Sex"):
            if demo_c in ext_sub.columns and demo_c in merged.columns:
                ext_sub = ext_sub.rename(columns={demo_c: f"_ext_{demo_c}"})
        merged = merged.merge(ext_sub, on="Patient_ID_key", how="left")
        for demo_c in ("Age_Years", "Sex"):
            ext_col = f"_ext_{demo_c}"
            if ext_col in merged.columns:
                merged[demo_c] = merged[ext_col].combine_first(merged[demo_c])
                merged.drop(columns=[ext_col], inplace=True)
        ext_added_cols = list(rename_map.values())

    if "Age_Years" in merged.columns and pd.to_numeric(merged["Age_Years"], errors="coerce").notna().sum() >= 5:
        merged["Age_Years"] = pd.to_numeric(merged["Age_Years"], errors="coerce")
        clinical_numeric_cols.append("Age_Years")
        merged["Onset_Age_Group"] = pd.Series(
            [
                (
                    np.nan
                    if pd.isna(v)
                    else ("Pediatric (<12y)" if float(v) < 12.0 else "Adolescent/Adult (>=12y)")
                )
                for v in merged["Age_Years"]
            ],
            index=merged.index,
            dtype="object",
        )
        clinical_cat_cols.append("Onset_Age_Group")

    if "Sex" in merged.columns:
        valid_sex = merged["Sex"].astype(str).isin(["M", "F"])
        if int(valid_sex.sum()) >= 6 and merged.loc[valid_sex, "Sex"].nunique() == 2:
            clinical_cat_cols.append("Sex")

    for col in ext_added_cols:
        if col in ("Age_Years", "Sex") or col not in merged.columns:
            continue
        num_s = pd.to_numeric(merged[col], errors="coerce")
        if int(num_s.notna().sum()) >= 5 and num_s.nunique(dropna=True) >= 3:
            merged[col] = num_s
            clinical_numeric_cols.append(col)
        elif 2 <= int(merged[col].dropna().nunique()) <= 5:
            clinical_cat_cols.append(col)

    default_bio = [
        "Peak_to_Peak_uV",
        "Inter_Burst_Interval_s",
        "Periodicity_Index_PI",
        "Suppression_Ratio_SR",
        "Bilateral_Synchrony_BSI",
        "CWT_Delta_PLV",
        "CWT_Suppression_dB",
        "PAC_Modulation_Index",
        "PAC_Surrogate_Z",
        "Sample_Entropy_Cz",
        "Recording_Stereotypy_R",
        "HMM_Burnout_Fraction",
        "PreBurst_Vigilance_Ratio",
    ]
    bio_cols = [c for c in (biomarkers or default_bio) if c in merged.columns]

    corr_rows: list[dict[str, Any]] = []
    has_amp_col = "Peak_to_Peak_uV" in merged.columns
    for clin_col in list(dict.fromkeys(clinical_numeric_cols)):
        for bio_col in bio_cols:
            cols_need = list(dict.fromkeys([clin_col, bio_col] + (["Peak_to_Peak_uV"] if has_amp_col else [])))
            sub = merged[cols_need].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) < 5 or sub[clin_col].nunique() < 2 or sub[bio_col].nunique() < 2:
                continue
            rho, p_val = spearmanr(sub[clin_col].to_numpy(), sub[bio_col].to_numpy())
            if not np.isfinite(rho):
                continue
            p_amp_rho, p_amp_p = (np.nan, np.nan)
            if has_amp_col and bio_col != "Peak_to_Peak_uV" and clin_col != "Peak_to_Peak_uV" and len(sub) >= 8:
                p_amp_rho, p_amp_p = _partial_spearman_rank(
                    sub[clin_col].to_numpy(),
                    sub[bio_col].to_numpy(),
                    sub["Peak_to_Peak_uV"].to_numpy(),
                )
            corr_rows.append(
                {
                    "clinical_variable": clin_col,
                    "eeg_biomarker": bio_col,
                    "n_patients": int(len(sub)),
                    "spearman_rho": float(rho),
                    "p_value": float(p_val),
                    "partial_rho_ctrl_amp": round(float(p_amp_rho), 4) if np.isfinite(p_amp_rho) else np.nan,
                    "partial_p_ctrl_amp": float(p_amp_p) if np.isfinite(p_amp_p) else np.nan,
                }
            )
    corr_df = pd.DataFrame(corr_rows)
    if not corr_df.empty:
        corr_df["q_value"] = _benjamini_hochberg(corr_df["p_value"].to_numpy())
        corr_df["significant_fdr"] = corr_df["q_value"].fillna(1.0) < 0.05
        corr_df["survives_amp_control"] = corr_df["partial_p_ctrl_amp"].fillna(1.0) < 0.05
        corr_df = corr_df.sort_values("p_value", ascending=True).reset_index(drop=True)

    grp_rows: list[dict[str, Any]] = []
    for cat_col in list(dict.fromkeys(clinical_cat_cols)):
        valid_mask = merged[cat_col].notna() & (~merged[cat_col].astype(str).isin(["Unknown", "nan", ""]))
        sub_cat = merged.loc[valid_mask]
        levels = sorted(sub_cat[cat_col].astype(str).unique().tolist())
        if len(levels) < 2:
            continue
        for g1, g2 in itertools.combinations(levels, 2):
            for bio_col in bio_cols:
                x = pd.to_numeric(sub_cat.loc[sub_cat[cat_col].astype(str) == g1, bio_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                y = pd.to_numeric(sub_cat.loc[sub_cat[cat_col].astype(str) == g2, bio_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                if len(x) < 3 or len(y) < 3:
                    continue
                try:
                    _, p_val = mannwhitneyu(x, y, alternative="two-sided")
                    p_f = float(p_val)
                except ValueError:
                    p_f = 1.0
                delta, mag = _cliffs_delta(x, y)
                grp_rows.append(
                    {
                        "clinical_group": cat_col,
                        "group_1": g1,
                        "group_2": g2,
                        "n_1": int(len(x)),
                        "n_2": int(len(y)),
                        "eeg_biomarker": bio_col,
                        "median_1": float(np.median(x)),
                        "median_2": float(np.median(y)),
                        "cliffs_delta": float(delta),
                        "effect_magnitude": mag,
                        "p_value": p_f,
                    }
                )
    grp_df = pd.DataFrame(grp_rows)
    if not grp_df.empty:
        grp_df["q_value"] = _benjamini_hochberg(grp_df["p_value"].to_numpy())
        grp_df["significant_fdr"] = grp_df["q_value"].fillna(1.0) < 0.05
        grp_df = grp_df.sort_values("p_value", ascending=True).reset_index(drop=True)

    merged.drop(columns=["Patient_ID_key"], inplace=True, errors="ignore")
    return {
        "merged_df": merged,
        "numeric_correlations": corr_df,
        "group_comparisons": grp_df,
    }


def _classify_benchmark_subgroup(rec_id: str, group: str) -> str:
    """Map benchmark recording IDs to clean clinical diagnostic cohorts for the differential atlas."""
    g = str(group)
    rid = str(rec_id)
    if g == "held_out_sspe":
        return "SSPE (Held-Out)"
    if g == "test_epilepsy":
        return "Epilepsy (Siena)"
    if g == "mimic_test":
        return "Neurological Mimics (6)"
    if g == "test_control":
        if rid.startswith("ad_sub-"):
            return "Alzheimer's Disease (OpenNeuro 500Hz)"
        if rid.startswith("ftd_sub-"):
            return "Frontotemporal Dementia (OpenNeuro 500Hz)"
        if rid.startswith("ctrl_sub-"):
            return "Elderly Controls (OpenNeuro 500Hz)"
        if rid.startswith("Subject"):
            return "Healthy Controls (EEGMAT 500Hz)"
        if rid.startswith("s") and rid[1:].isdigit():
            return "Schizophrenia (RepOD 250Hz)"
        if rid.startswith("h") and rid[1:].isdigit():
            return "Clinical Controls (RepOD 250Hz)"
        return "Healthy Controls (EEGMMIDB)"
    return g


def build_differential_biomarker_atlas(
    benchmark_report_path: str = "eval_results/benchmark_neuro_report.json",
    cohort_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Build a quantitative SSPE vs. Non-SSPE Differential Diagnosis Biomarker Atlas
    from `benchmark_neuro_report.json` (plus optional full SSPE cohort summary),
    computing per-cohort distributions, ROC-AUC, Youden-optimal decision cutoffs,
    Mann-Whitney U p-values, BH FDR q-values, and Cliff's delta effect sizes.
    """
    if not os.path.exists(benchmark_report_path):
        return {
            "recordings_df": pd.DataFrame(),
            "group_summary_df": pd.DataFrame(),
            "boundary_table_df": pd.DataFrame(),
            "cohort_sspe_reference": {},
        }

    with open(benchmark_report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)

    def _opt_float(val: Any) -> float:
        if val is None:
            return float("nan")
        try:
            fval = float(val)
            return fval if np.isfinite(fval) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    rows: list[dict[str, Any]] = []
    for rec in rep.get("held_out_sspe", {}).get("recordings", []):
        rows.append(
            {
                "Recording_ID": str(rec.get("recording_id", "")),
                "Cohort_Group": "SSPE (Held-Out)",
                "Is_SSPE": 1,
                "Verdict": str(rec.get("verdict", "")),
                "SSPE_Score": _opt_float(rec.get("sspe_score")),
                "Mimic_Score": _opt_float(rec.get("mimic_score")),
                "Recording_Stereotypy_R": _opt_float(rec.get("recording_stereotypy_r")),
                "Macro_Periodicity_4_16s": _opt_float(rec.get("macro_periodicity_median")),
                "Fast_Rhythmicity_05_35hz": _opt_float(rec.get("fast_rhythmicity_median")),
                "Window_Specificity": np.nan,
                "FPR_Per_Hr": np.nan,
            }
        )

    for rec in rep.get("held_out_non_sspe", {}).get("recordings", []):
        rid = str(rec.get("recording_id", ""))
        grp = str(rec.get("group", ""))
        rows.append(
            {
                "Recording_ID": rid,
                "Cohort_Group": _classify_benchmark_subgroup(rid, grp),
                "Is_SSPE": 0,
                "Verdict": str(rec.get("verdict", "")),
                "SSPE_Score": _opt_float(rec.get("sspe_score")),
                "Mimic_Score": _opt_float(rec.get("mimic_score")),
                "Recording_Stereotypy_R": _opt_float(rec.get("recording_stereotypy_r")),
                "Macro_Periodicity_4_16s": _opt_float(rec.get("macro_periodicity_median")),
                "Fast_Rhythmicity_05_35hz": _opt_float(rec.get("fast_rhythmicity_median")),
                "Window_Specificity": _opt_float(rec.get("window_specificity")),
                "FPR_Per_Hr": _opt_float(rec.get("fpr_per_hr")),
            }
        )

    rec_df = pd.DataFrame(rows)
    if rec_df.empty:
        return {
            "recordings_df": rec_df,
            "group_summary_df": pd.DataFrame(),
            "boundary_table_df": pd.DataFrame(),
            "cohort_sspe_reference": {},
        }

    # Optional enrichment: compute SSPE cohort reference medians for Stereotypy R & Macro-Periodicity
    cohort_ref: dict[str, Any] = {}
    if cohort_df is not None and not cohort_df.empty:
        pat_c = aggregate_patient_level(cohort_df)
        cohort_ref = {
            "n_cohort_patients": int(len(pat_c)),
            "n_cohort_bursts": int(len(cohort_df)),
            "median_stereotypy_r": float(pat_c["Recording_Stereotypy_R"].median()) if "Recording_Stereotypy_R" in pat_c.columns else np.nan,
            "median_macro_periodicity": float(pat_c["Macro_Periodicity_4_16s"].median()) if "Macro_Periodicity_4_16s" in pat_c.columns else np.nan,
            "median_fast_rhythmicity": float(pat_c["Fast_Rhythmicity_05_35hz"].median()) if "Fast_Rhythmicity_05_35hz" in pat_c.columns else np.nan,
        }
        # Fill missing macro/fast medians on held_out_sspe if present in cohort_df
        for col in ("Macro_Periodicity_4_16s", "Fast_Rhythmicity_05_35hz"):
            if col in pat_c.columns:
                pat_map = pat_c.set_index("Patient_ID")[col].to_dict()
                miss = (rec_df["Is_SSPE"] == 1) & rec_df[col].isna()
                rec_df.loc[miss, col] = rec_df.loc[miss, "Recording_ID"].map(pat_map)

    # Group summary table
    grp_rows: list[dict[str, Any]] = []
    for grp_name, gdf in rec_df.groupby("Cohort_Group", sort=False):
        n_g = int(len(gdf))
        is_sspe_g = int(gdf["Is_SSPE"].iloc[0])
        if is_sspe_g == 1:
            correct_rate = float(gdf["Verdict"].isin(["CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE"]).mean())
        else:
            correct_rate = float((~gdf["Verdict"].isin(["CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE"])).mean())
        grp_rows.append(
            {
                "Cohort_Group": grp_name,
                "N_Recordings": n_g,
                "SSPE_vs_NonSSPE_Acc": round(100.0 * correct_rate, 1),
                "Median_SSPE_Score": float(gdf["SSPE_Score"].median()),
                "Median_Mimic_Score": float(gdf["Mimic_Score"].median()),
                "Median_Stereotypy_R": float(gdf["Recording_Stereotypy_R"].median()),
                "Median_Macro_Periodicity": float(gdf["Macro_Periodicity_4_16s"].median()) if gdf["Macro_Periodicity_4_16s"].notna().any() else np.nan,
                "Median_Fast_Rhythmicity": float(gdf["Fast_Rhythmicity_05_35hz"].median()) if gdf["Fast_Rhythmicity_05_35hz"].notna().any() else np.nan,
                "Mean_WinSpec_Pct": float(100.0 * gdf["Window_Specificity"].mean()) if gdf["Window_Specificity"].notna().any() else np.nan,
            }
        )
    group_summary_df = pd.DataFrame(grp_rows)

    # Decision boundary ROC-AUC & Youden cutoff table (SSPE vs All Non-SSPE)
    boundary_feats = [
        ("SSPE_Score", "Composite SSPE Score", True),
        ("Recording_Stereotypy_R", "Burst Waveform Stereotypy (R)", True),
        ("Mimic_Score", "Non-SSPE Mimic Score (lower = SSPE)", False),
        ("Macro_Periodicity_4_16s", "Macro-Periodicity (4-16s)", True),
        ("Fast_Rhythmicity_05_35hz", "Fast Rhythmicity (0.5-3.5 Hz, lower = SSPE)", False),
    ]
    b_rows: list[dict[str, Any]] = []
    boot_rng = np.random.default_rng(42)
    for col, label, higher_is_sspe in boundary_feats:
        sub = rec_df[["Is_SSPE", col]].dropna()
        y_true = sub["Is_SSPE"].to_numpy(dtype=int)
        vals = sub[col].to_numpy(dtype=np.float64)
        if len(np.unique(y_true)) < 2 or len(vals) < 4:
            continue
        score = vals if higher_is_sspe else -vals
        auc = float(roc_auc_score(y_true, score))
        # Fast rank-sum bootstrap (300x faster than 1,000 sklearn roc_auc_score calls)
        boot_aucs: list[float] = []
        n_y = len(y_true)
        for _ in range(1000):
            bi = boot_rng.integers(0, n_y, size=n_y)
            yb = y_true[bi]
            n_pos = int(np.sum(yb == 1))
            n_neg = n_y - n_pos
            if n_pos == 0 or n_neg == 0:
                continue
            sb = score[bi]
            pos_s = sb[yb == 1]
            neg_s = sb[yb == 0]
            diff_m = pos_s[:, None] - neg_s[None, :]
            boot_aucs.append(float((np.sum(diff_m > 0.0) + 0.5 * np.sum(diff_m == 0.0)) / (n_pos * n_neg)))
        ci_lo = float(np.percentile(boot_aucs, 2.5)) if boot_aucs else np.nan
        ci_hi = float(np.percentile(boot_aucs, 97.5)) if boot_aucs else np.nan
        fpr, tpr, thr = roc_curve(y_true, score)
        youden = tpr - fpr
        finite_idx = np.where(np.isfinite(thr))[0]
        if finite_idx.size > 0:
            best_i = int(finite_idx[int(np.argmax(youden[finite_idx]))])
        else:
            best_i = int(np.argmax(youden))
        best_thr = float(thr[best_i] if higher_is_sspe else -thr[best_i])
        if not np.isfinite(best_thr):
            best_thr = float(np.median(vals))
        sens_at = float(tpr[best_i])
        spec_at = float(1.0 - fpr[best_i])

        x_sspe = vals[y_true == 1]
        x_non = vals[y_true == 0]
        _, p_val = mannwhitneyu(x_sspe, x_non, alternative="two-sided")
        delta, mag = _cliffs_delta(x_sspe, x_non)
        b_rows.append(
            {
                "Biomarker": label,
                "Column": col,
                "Direction": ">=" if higher_is_sspe else "<=",
                "Optimal_Cutoff": round(best_thr, 3),
                "ROC_AUC": round(auc, 4),
                "ROC_AUC_CI95_Low": round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
                "ROC_AUC_CI95_High": round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
                "Sensitivity_at_Cutoff": round(sens_at, 3),
                "Specificity_at_Cutoff": round(spec_at, 3),
                "SSPE_Median": round(float(np.median(x_sspe)), 3),
                "NonSSPE_Median": round(float(np.median(x_non)), 3),
                "Cliffs_Delta": round(float(delta), 3),
                "Effect_Size": mag,
                "p_value": float(p_val),
            }
        )
    boundary_df = pd.DataFrame(b_rows)
    if not boundary_df.empty:
        boundary_df["q_value"] = _benjamini_hochberg(boundary_df["p_value"].to_numpy())
        boundary_df["significant_fdr"] = boundary_df["q_value"].fillna(1.0) < 0.05

    return {
        "recordings_df": rec_df,
        "group_summary_df": group_summary_df,
        "boundary_table_df": boundary_df,
        "cohort_sspe_reference": cohort_ref,
        "overall_summary": rep.get("summary", {}),
    }
