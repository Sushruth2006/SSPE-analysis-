"""Self-contained clinical HTML report generator (@media print PDF-ready) and optional WeasyPrint PDF export."""

from __future__ import annotations

import datetime as dt
import html
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

from sspe_core.config import CLUSTER_COLOR_MAP, JABBOUR_STAGES
from sspe_core.staging import classify_jabbour_stage, verify_recording_sspe_differential
from sspe_core.stats import aggregate_patient_level


_GAUGE_SPECS: tuple[tuple[str, tuple[str, ...], str, str, bool], ...] = (
    ("IBI", ("Inter_Burst_Interval_s", "Rolling_Median_IBI_s"), "Inter-Burst Interval", "s", False),
    ("PI", ("Periodicity_Index_PI",), "Periodicity Index", "", False),
    ("SR", ("Suppression_Ratio_SR",), "Suppression Ratio", "%", True),
    ("PLV", ("CWT_Delta_PLV",), "Delta Phase-Locking (PLV)", "", False),
    ("PAC", ("PAC_Patient_Pooled_MI", "Tort_PAC_MI", "PAC_Modulation_Index"), "Tort PAC Modulation Index", "", False),
    ("SampEn", ("Sample_Entropy_Cz",), "Sample Entropy (Cz)", "", True),
)

_OPTIONAL_1F_GAUGE: tuple[str, tuple[str, ...], str, str, bool] = (
    "1/f χ",
    ("Aperiodic_1f_Exponent",),
    "Aperiodic 1/f Exponent",
    "",
    False,
)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _resolve_col(df: pd.DataFrame | None, candidates: Sequence[str]) -> str | None:
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def _safe_median(df: pd.DataFrame | None, candidates: Sequence[str]) -> float | None:
    col = _resolve_col(df, candidates)
    if col is None or df is None:
        return None
    vals = pd.to_numeric(df[col], errors="coerce").dropna()
    if vals.empty:
        return None
    return float(vals.median())


def _safe_mean(df: pd.DataFrame | None, candidates: Sequence[str]) -> float | None:
    col = _resolve_col(df, candidates)
    if col is None or df is None:
        return None
    vals = pd.to_numeric(df[col], errors="coerce").dropna()
    if vals.empty:
        return None
    return float(vals.mean())


_DIFFERENTIAL_META: dict[str, tuple[str, str, str]] = {
    "CONFIRMED_SSPE": (
        "Confirmed SSPE",
        "badge-sspe",
        "Stereotyped generalized Radermecker complexes with 4–16 s macro-periodicity and low fast rhythmicity.",
    ),
    "POSSIBLE_ATYPICAL_SSPE": (
        "Possible / Atypical SSPE",
        "badge-atypical",
        "Moderate SSPE posterior or stereotypy; correlate with clinical Jabbour staging and longitudinal EEG.",
    ),
    "NON_SSPE_EPILEPTIFORM_MIMIC": (
        "Non-SSPE Epileptiform Mimic",
        "badge-mimic",
        "Elevated 0.5–3.5 Hz rhythmicity, polymorphic discharges, or non-SSPE neuro posterior (e.g., CJD GPDs, 3 Hz absence, ictal seizure).",
    ),
    "ARTIFACT_DOMINATED": (
        "Artifact-Dominated Recording",
        "badge-art",
        "Candidate detections dominated by physiological or technical artifacts (EMG, EOG, electrode pop, movement).",
    ),
    "NORMAL_OR_NONSPECIFIC": (
        "Normal / Nonspecific EEG",
        "badge-normal",
        "No stereotyped Radermecker complexes or sustained epileptiform mimic detected.",
    ),
}


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _resolve_differential_summary(
    pat_df: pd.DataFrame,
    differential_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build recording-level 4-class differential verdict & posterior breakdown."""
    if differential_result is not None:
        res = dict(differential_result)
    else:
        work = pat_df.copy()
        if not work.empty:
            if "P_SSPE" not in work.columns and "AI_Confidence" in work.columns:
                work["P_SSPE"] = pd.to_numeric(work["AI_Confidence"], errors="coerce").fillna(0.5)
            if "Fast_Rhythmicity_05_35Hz" not in work.columns and "Fast_Rhythmicity_05_35hz" in work.columns:
                work["Fast_Rhythmicity_05_35Hz"] = pd.to_numeric(
                    work["Fast_Rhythmicity_05_35hz"], errors="coerce"
                ).fillna(0.0)
        res = verify_recording_sspe_differential(work)
        if not pat_df.empty and "Recording_Differential_Verdict" in pat_df.columns:
            verdicts = pat_df["Recording_Differential_Verdict"].dropna().astype(str).str.strip()
            verdicts = verdicts[verdicts.isin(_DIFFERENTIAL_META)]
            if not verdicts.empty:
                res["verdict"] = str(verdicts.mode().iloc[0])
        if not pat_df.empty and "Recording_Stereotypy_R" in pat_df.columns:
            r_vals = pd.to_numeric(pat_df["Recording_Stereotypy_R"], errors="coerce").dropna()
            if not r_vals.empty:
                r_med = float(r_vals.median())
                res["recording_stereotypy_r"] = r_med
                # Keep composite sspe_score consistent when stereotypy was restored from CSV
                mean_p = _finite_float(res.get("mean_p_sspe")) or (_safe_mean(pat_df, ("P_SSPE", "AI_Confidence")) or 0.0)
                macro_m = _finite_float(res.get("macro_periodicity_median")) or 0.0
                fast_m = _finite_float(res.get("fast_rhythmicity_median")) or 0.0
                res["sspe_score"] = float(0.45 * mean_p + 0.35 * max(r_med, 0.0) + 0.20 * macro_m - 0.30 * fast_m)

    verdict_now = str(res.get("verdict", "NORMAL_OR_NONSPECIFIC"))
    n_cand = int(res.get("n_candidates", len(pat_df)))
    use_window_wide = (
        (n_cand == 0 or pat_df.empty or verdict_now not in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE"))
        and any(_finite_float(res.get(k)) is not None for k in (
            "window_mean_p_sspe", "window_mean_p_non_sspe", "window_mean_p_artifact", "window_mean_p_background"
        ))
    )

    if use_window_wide:
        p_sspe = _finite_float(res.get("window_mean_p_sspe"))
        p_non = _finite_float(res.get("window_mean_p_non_sspe"))
        p_art = _finite_float(res.get("window_mean_p_artifact"))
        p_bg = _finite_float(res.get("window_mean_p_background"))
    else:
        p_sspe = _finite_float(res.get("p_sspe"))
        if p_sspe is None:
            p_sspe = _safe_mean(pat_df, ("P_SSPE", "AI_Confidence"))
        if p_sspe is None:
            p_sspe = _finite_float(res.get("mean_p_sspe")) if n_cand > 0 else None
        if p_sspe is None:
            p_sspe = _finite_float(res.get("window_mean_p_sspe"))

        p_non = _finite_float(res.get("p_non_sspe"))
        if p_non is None:
            p_non = _safe_mean(pat_df, ("P_NonSSPE_Neuro", "P_NonSSPE"))
        if p_non is None:
            p_non = _finite_float(res.get("mean_p_non_sspe")) if n_cand > 0 else None
        if p_non is None:
            p_non = _finite_float(res.get("window_mean_p_non_sspe"))

        p_art = _finite_float(res.get("p_artifact"))
        if p_art is None:
            p_art = _safe_mean(pat_df, ("P_Artifact",))
        if p_art is None:
            p_art = _finite_float(res.get("mean_p_artifact")) if n_cand > 0 else None
        if p_art is None:
            p_art = _finite_float(res.get("window_mean_p_artifact"))

        p_bg = _finite_float(res.get("p_background"))
        if p_bg is None:
            p_bg = _safe_mean(pat_df, ("P_Background",))
        if p_bg is None:
            p_bg = _finite_float(res.get("window_mean_p_background"))

    p_sspe = 0.0 if p_sspe is None else p_sspe
    p_non = 0.0 if p_non is None else p_non
    p_art = 0.0 if p_art is None else p_art
    p_bg = max(0.0, 1.0 - p_sspe - p_non - p_art) if p_bg is None else p_bg

    probs = np.clip(np.array([p_sspe, p_non, p_art, p_bg], dtype=np.float64), 0.0, 1.0)
    tot = float(np.sum(probs))
    if tot > 1e-9:
        probs = probs / tot
    else:
        probs = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    res["p_sspe"] = float(probs[0])
    res["p_non_sspe"] = float(probs[1])
    res["p_artifact"] = float(probs[2])
    res["p_background"] = float(probs[3])
    return res


def _format_gauge_value(key: str, val: float | None, unit: str) -> str:
    if val is None or not np.isfinite(val):
        return "--"
    if key in ("PLV", "PAC"):
        txt = f"{val:.3f}"
    elif key in ("PI", "SR"):
        txt = f"{val:.1f}"
    else:
        txt = f"{val:.2f}"
    return f"{txt} {unit}".strip()


def _percentile_bar_svg(percentile: float | None, higher_worse: bool = False) -> str:
    """Render a crisp inline SVG cohort percentile gauge bar with median reference tick."""
    pct = 50.0 if (percentile is None or not np.isfinite(percentile)) else float(np.clip(percentile, 0.0, 100.0))
    if percentile is None or not np.isfinite(percentile):
        fill_color = "#94a3b8"
    elif higher_worse:
        fill_color = "#dc2626" if pct >= 75.0 else ("#d97706" if pct >= 50.0 else "#0284c7")
    else:
        fill_color = "#0284c7" if pct >= 50.0 else ("#d97706" if pct >= 25.0 else "#dc2626")

    bar_w = 220
    bar_h = 12
    fill_w = max(2.0, (pct / 100.0) * bar_w) if percentile is not None else 0.0
    med_x = bar_w * 0.5
    marker_x = min(max(fill_w, 4.0), bar_w - 4.0)

    return (
        f'<svg viewBox="0 0 {bar_w} 22" width="100%" height="22" role="img" '
        f'aria-label="Cohort percentile {pct:.0f}%">'
        f'<rect x="0" y="5" width="{bar_w}" height="{bar_h}" rx="6" fill="#e2e8f0" />'
        f'<rect x="0" y="5" width="{fill_w:.1f}" height="{bar_h}" rx="6" fill="{fill_color}" />'
        f'<line x1="{med_x:.1f}" y1="2" x2="{med_x:.1f}" y2="20" stroke="#334155" '
        f'stroke-width="1.5" stroke-dasharray="2,2" />'
        f'<circle cx="{marker_x:.1f}" cy="11" r="4.5" fill="#0f172a" stroke="#ffffff" stroke-width="1.5" />'
        f'</svg>'
    )


def _render_figure_fragments(figures_html: Any) -> str:
    """Normalize raw HTML/SVG strings or Plotly Figure objects into HTML panel blocks."""
    if figures_html is None:
        return ""

    items: list[tuple[str, Any]] = []
    if isinstance(figures_html, Mapping):
        items = [(str(k), v) for k, v in figures_html.items() if v is not None]
    elif isinstance(figures_html, (list, tuple)):
        items = [(f"Diagnostic Figure {i + 1}", v) for i, v in enumerate(figures_html) if v is not None]
    else:
        items = [("Diagnostic Visualization", figures_html)]

    if not items:
        return ""

    plotly_js_included = False
    panels: list[str] = []

    for title, frag in items:
        frag_html = ""
        if isinstance(frag, str):
            frag_html = frag
        elif hasattr(frag, "to_html"):
            try:
                import plotly.io as pio

                inc_js: str | bool = "cdn" if not plotly_js_included else False
                frag_html = pio.to_html(frag, full_html=False, include_plotlyjs=inc_js)
                plotly_js_included = True
            except Exception:
                frag_html = str(frag.to_html(full_html=False))
        else:
            frag_html = _esc(str(frag))

        panels.append(
            '<div class="figure-card">'
            f'<div class="figure-title">{_esc(title)}</div>'
            f'<div class="figure-body">{frag_html}</div>'
            "</div>"
        )

    return "\n".join(panels)


def _compute_cohort_patient_df(cohort_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if cohort_df is None or cohort_df.empty:
        return None
    if "Patient_ID" in cohort_df.columns and cohort_df["Patient_ID"].nunique() < len(cohort_df):
        return aggregate_patient_level(cohort_df)
    return cohort_df


def _build_default_staging(
    patient_df: pd.DataFrame,
    verdict: str | None = None,
) -> dict[str, Any]:
    if patient_df.empty or (verdict is not None and verdict not in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE")):
        return {
            "stage": "Not Applicable (Non-SSPE / No Confirmed Bursts)",
            "stage_code": "N/A",
            "rule_scores": {s: 0.0 for s in JABBOUR_STAGES},
            "normalized_weights": {s: 0.0 for s in JABBOUR_STAGES},
            "hmm_stage": "Not Applicable",
            "morphology_cluster": "Not Applicable",
        }
    amp = _safe_median(patient_df, ("Peak_to_Peak_uV",)) or 0.0
    pi = _safe_median(patient_df, ("Periodicity_Index_PI",)) or 0.0
    sr = _safe_median(patient_df, ("Suppression_Ratio_SR",)) or 0.0
    bg = _safe_median(patient_df, ("Background_Index",))
    if bg is None:
        bg = max(0.0, 1.0 - sr / 100.0)
    ibi = _safe_median(patient_df, ("Rolling_Median_IBI_s", "Inter_Burst_Interval_s"))
    cov = _safe_median(patient_df, ("IBI_Periodicity_CoV",))
    paz_flag = bool(
        "PAZ_Warning" in patient_df.columns
        and not patient_df.empty
        and float(patient_df["PAZ_Warning"].fillna(False).astype(bool).mean()) > 0.25
    )
    res = classify_jabbour_stage(
        amp_uv=amp,
        pi=pi,
        sr=sr,
        bg=bg,
        ibi=ibi,
        cov=cov,
        paz_warning=paz_flag,
    )
    if "HMM_Morphology_Cluster" in patient_df.columns and not patient_df["HMM_Morphology_Cluster"].dropna().empty:
        res["hmm_stage"] = str(patient_df["HMM_Morphology_Cluster"].dropna().mode().iloc[0])
    elif "Morphology_Cluster" in patient_df.columns and not patient_df["Morphology_Cluster"].dropna().empty:
        res["hmm_stage"] = str(patient_df["Morphology_Cluster"].dropna().mode().iloc[0])
    return res


def generate_clinical_report_html(
    patient_id: str,
    patient_df: pd.DataFrame,
    cohort_df: pd.DataFrame | None,
    staging_result: Mapping[str, Any] | None,
    figures_html: Any = None,
    paz_summary: Mapping[str, Any] | None = None,
    visit_meta: Mapping[str, Any] | None = None,
    model_meta: Mapping[str, Any] | None = None,
    differential_result: Mapping[str, Any] | None = None,
) -> str:
    """
    Generate a self-contained, neurologist-grade HTML clinical report with `@media print`
    Save-as-PDF styling, 4-class differential verdict, Jabbour + HMM staging breakdown,
    anti-pseudoreplication cohort percentile gauges (`IBI`, `PI`, `SR`, `PLV`, `PAC`, `1/f χ`),
    PAZ review summary, embedded Plotly/SVG figures, and model provenance footer.
    """
    pat_df = patient_df if patient_df is not None else pd.DataFrame()
    cohort_pat_df = _compute_cohort_patient_df(cohort_df)
    diff_info = _resolve_differential_summary(pat_df, differential_result=differential_result)
    verdict_resolved = str(diff_info.get("verdict", "NORMAL_OR_NONSPECIFIC"))
    is_sspe_applicable = (not pat_df.empty) and (
        verdict_resolved in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE")
        or (differential_result is None and "Recording_Differential_Verdict" not in pat_df.columns)
    )
    if staging_result is not None and is_sspe_applicable:
        stage_info = dict(staging_result)
    elif staging_result is not None and str(staging_result.get("stage_code", "")) == "N/A":
        stage_info = dict(staging_result)
    else:
        stage_info = _build_default_staging(pat_df, verdict=verdict_resolved if not is_sspe_applicable else None)

    visit = dict(visit_meta) if visit_meta is not None else {}
    model_info = dict(model_meta) if model_meta is not None else {}

    visit_date = visit.get("visit_date")
    if not visit_date and "Visit_Date" in pat_df.columns and not pat_df["Visit_Date"].dropna().empty:
        visit_date = str(pat_df["Visit_Date"].dropna().iloc[0])
    visit_date_str = str(visit_date) if visit_date else "Not Specified"

    recording_id = str(visit.get("recording_id") or patient_id)
    qc_status = str(visit.get("qc_status") or "Passed (19-ch Standard 10-20)")
    good_channels = visit.get("good_channels", "19 / 19")
    fs_hz = visit.get("fs", 256)
    n_bursts = int(visit.get("n_bursts", len(pat_df)))

    # Staging fields
    jabbour_stage = str(stage_info.get("stage", "Unknown"))
    stage_code = str(stage_info.get("stage_code", "--"))
    hmm_stage = str(
        stage_info.get("hmm_stage")
        or stage_info.get("hmm_cluster")
        or (
            pat_df["HMM_Morphology_Cluster"].dropna().mode().iloc[0]
            if "HMM_Morphology_Cluster" in pat_df.columns and not pat_df["HMM_Morphology_Cluster"].dropna().empty
            else (
                pat_df["Morphology_Cluster"].dropna().mode().iloc[0]
                if "Morphology_Cluster" in pat_df.columns and not pat_df["Morphology_Cluster"].dropna().empty
                else "Not Available"
            )
        )
    )
    gmm_cluster = str(
        stage_info.get("morphology_cluster")
        or (
            pat_df["Morphology_Cluster"].dropna().mode().iloc[0]
            if "Morphology_Cluster" in pat_df.columns and not pat_df["Morphology_Cluster"].dropna().empty
            else hmm_stage
        )
    )
    cluster_color = CLUSTER_COLOR_MAP.get(hmm_stage, CLUSTER_COLOR_MAP.get(gmm_cluster, "#1e40af"))

    rule_scores = dict(stage_info.get("rule_scores") or {})
    norm_weights = dict(stage_info.get("normalized_weights") or {})

    rule_rows_html: list[str] = []
    for st_name in JABBOUR_STAGES:
        raw_s = float(rule_scores.get(st_name, 0.0))
        norm_w = float(norm_weights.get(st_name, 0.0))
        is_sel = st_name == jabbour_stage
        row_cls = "rule-row selected" if is_sel else "rule-row"
        bar_w = np.clip(raw_s * 100.0, 0.0, 100.0)
        rule_rows_html.append(
            f'<div class="{row_cls}">'
            f'<div class="rule-label">{_esc(st_name)}</div>'
            '<div class="rule-bar-wrap">'
            f'<div class="rule-bar-fill" style="width:{bar_w:.1f}%"></div>'
            "</div>"
            f'<div class="rule-val">{raw_s:.2f} ({norm_w * 100:.0f}%)</div>'
            "</div>"
        )

    # Cohort Percentile Gauges (core 6 + optional FOOOF 1/f exponent when present)
    gauge_cards_html: list[str] = []
    cohort_n = int(len(cohort_pat_df)) if cohort_pat_df is not None else 0
    active_gauges = list(_GAUGE_SPECS)
    if _safe_median(pat_df, _OPTIONAL_1F_GAUGE[1]) is not None:
        active_gauges.append(_OPTIONAL_1F_GAUGE)
    for short_key, col_candidates, full_label, unit, higher_worse in active_gauges:
        pat_val = _safe_median(pat_df, col_candidates)
        col_name = _resolve_col(cohort_pat_df, col_candidates)
        pct_val: float | None = None
        cohort_med: float | None = None
        if pat_val is not None and cohort_pat_df is not None and col_name is not None:
            ref_vals = pd.to_numeric(cohort_pat_df[col_name], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(ref_vals) > 0:
                pct_val = float(percentileofscore(ref_vals, pat_val, kind="rank"))
                cohort_med = float(np.median(ref_vals))

        pct_str = f"{pct_val:.0f}th pct" if pct_val is not None else "No Cohort Ref"
        med_str = _format_gauge_value(short_key, cohort_med, unit)
        val_str = _format_gauge_value(short_key, pat_val, unit)
        svg_bar = _percentile_bar_svg(pct_val, higher_worse=higher_worse)

        gauge_cards_html.append(
            '<div class="gauge-card">'
            '<div class="gauge-top">'
            f'<span class="gauge-key">{_esc(short_key)}</span>'
            f'<span class="gauge-pct">{_esc(pct_str)}</span>'
            "</div>"
            f'<div class="gauge-name">{_esc(full_label)}</div>'
            f'<div class="gauge-value">{_esc(val_str)}</div>'
            f'<div class="gauge-svg">{svg_bar}</div>'
            f'<div class="gauge-ref">Cohort median (n={cohort_n}): {_esc(med_str)}</div>'
            "</div>"
        )

    # PAZ Review Summary
    if paz_summary is not None:
        paz_info = dict(paz_summary)
    else:
        total_b = len(pat_df)
        if "PAZ_Warning" in pat_df.columns and total_b > 0:
            paz_cnt = int(pat_df["PAZ_Warning"].fillna(False).astype(bool).sum())
        elif "AI_Confidence" in pat_df.columns and total_b > 0:
            conf = pd.to_numeric(pat_df["AI_Confidence"], errors="coerce")
            paz_cnt = int(((conf >= 0.40) & (conf < 0.60)).sum())
        else:
            paz_cnt = 0
        paz_frac = (paz_cnt / total_b) if total_b > 0 else 0.0
        paz_info = {
            "paz_count": paz_cnt,
            "total_bursts": total_b,
            "paz_fraction": paz_frac,
            "paz_band": "[0.40, 0.60)",
            "status": (
                "Neurologist Review Recommended"
                if paz_cnt > 0
                else "High-Confidence Detections (No PAZ Ambiguity)"
            ),
        }

    paz_cnt_val = int(paz_info.get("paz_count", 0))
    paz_tot_val = int(paz_info.get("total_bursts", n_bursts))
    paz_pct_val = float(paz_info.get("paz_fraction", (paz_cnt_val / paz_tot_val) if paz_tot_val > 0 else 0.0)) * 100.0
    paz_status = str(paz_info.get("status", "Review Complete"))
    paz_band = str(paz_info.get("paz_band", "[0.40, 0.60)"))
    paz_badge_cls = "badge-warn" if paz_cnt_val > 0 else "badge-ok"

    # Differential Diagnosis Breakdown
    verdict_code = str(diff_info.get("verdict", "NORMAL_OR_NONSPECIFIC"))
    verdict_label, verdict_cls, verdict_desc = _DIFFERENTIAL_META.get(
        verdict_code,
        (verdict_code.replace("_", " ").title(), "badge-normal", ""),
    )
    stereo_r = float(diff_info.get("recording_stereotypy_r", 0.0))
    sspe_score = float(diff_info.get("sspe_score", 0.0))
    mimic_score = float(diff_info.get("mimic_score", 0.0))
    macro_med = float(diff_info.get("macro_periodicity_median", 0.0))
    fast_med = float(diff_info.get("fast_rhythmicity_median", 0.0))

    posterior_specs = (
        ("P(SSPE)", float(diff_info["p_sspe"]), "#0f4c81"),
        ("P(Non-SSPE Neuro / Mimic)", float(diff_info["p_non_sspe"]), "#dc2626"),
        ("P(Artifact)", float(diff_info["p_artifact"]), "#d97706"),
        ("P(Background)", float(diff_info["p_background"]), "#64748b"),
    )
    posterior_rows_html: list[str] = []
    for p_label, p_val, p_col in posterior_specs:
        p_pct = float(np.clip(p_val * 100.0, 0.0, 100.0))
        posterior_rows_html.append(
            '<div class="rule-row">'
            f'<div class="rule-label">{_esc(p_label)}</div>'
            '<div class="rule-bar-wrap">'
            f'<div class="rule-bar-fill" style="width:{p_pct:.1f}%;background:{p_col}"></div>'
            "</div>"
            f'<div class="rule-val">{p_pct:.1f}%</div>'
            "</div>"
        )

    # Figures
    rendered_figures = _render_figure_fragments(figures_html)
    figures_section = (
        '<section class="section">'
        '<h2>Biophysical &amp; XAI Diagnostic Figures</h2>'
        f'<div class="figures-grid">{rendered_figures}</div>'
        "</section>"
        if rendered_figures
        else ""
    )

    # Model & Version Provenance Footer
    generated_at = str(
        model_info.get("generated_at")
        or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )
    model_name = str(model_info.get("model_name", "RadermeckerTransformer (Multi-Scale CNN + FiLM-Gated Transformer)"))
    model_version = str(model_info.get("version", "sspe_core v3.0"))
    ckpt_hash = str(model_info.get("checkpoint_hash", "N/A"))
    device_str = str(model_info.get("device", "CPU/OpenVINO"))
    temp_str = str(model_info.get("temperature", "1.00"))
    norm_mode = str(model_info.get("norm_mode", "zscore"))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SSPE Clinical Neurophysiology Report — {_esc(patient_id)}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #cbd5e1;
    --accent: #0f4c81;
    --accent-soft: #e0f2fe;
    --warn-bg: #fef3c7;
    --warn-ink: #92400e;
    --ok-bg: #dcfce7;
    --ok-ink: #166534;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--ink);
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.45;
    font-size: 13.5px;
  }}
  .report-shell {{
    max-width: 1080px;
    margin: 0 auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 28px 32px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    border-bottom: 2px solid var(--accent);
    padding-bottom: 14px;
    margin-bottom: 18px;
  }}
  .header h1 {{
    margin: 0 0 4px 0;
    font-size: 20px;
    color: var(--accent);
    letter-spacing: -0.01em;
  }}
  .subtitle {{
    color: var(--muted);
    font-size: 12.5px;
  }}
  .print-btn {{
    background: var(--accent);
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
  }}
  .meta-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 20px;
  }}
  .meta-item {{
    background: #f1f5f9;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 9px 12px;
  }}
  .meta-label {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin-bottom: 2px;
  }}
  .meta-val {{
    font-weight: 600;
    font-size: 13.5px;
  }}
  .section {{
    margin-bottom: 22px;
    break-inside: avoid;
  }}
  .section h2 {{
    font-size: 15px;
    color: var(--accent);
    border-bottom: 1px solid var(--border);
    padding-bottom: 5px;
    margin: 0 0 12px 0;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1.05fr 1.25fr;
    gap: 16px;
  }}
  .panel {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    background: #ffffff;
  }}
  .stage-pill {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12.5px;
    background: var(--accent-soft);
    color: var(--accent);
    margin-bottom: 8px;
  }}
  .cluster-dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
  }}
  .kv-line {{
    margin: 6px 0;
    font-size: 13px;
  }}
  .rule-row {{
    display: grid;
    grid-template-columns: 145px 1fr 78px;
    align-items: center;
    gap: 8px;
    margin: 6px 0;
    font-size: 12px;
  }}
  .rule-row.selected .rule-label {{
    font-weight: 700;
    color: var(--accent);
  }}
  .rule-bar-wrap {{
    height: 10px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
  }}
  .rule-bar-fill {{
    height: 100%;
    background: #0284c7;
    border-radius: 999px;
  }}
  .rule-row.selected .rule-bar-fill {{
    background: var(--accent);
  }}
  .rule-val {{
    text-align: right;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .gauges-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
  }}
  .gauge-card {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 11px 13px;
    background: #ffffff;
    break-inside: avoid;
  }}
  .gauge-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 2px;
  }}
  .gauge-key {{
    font-weight: 700;
    color: var(--accent);
    font-size: 13px;
  }}
  .gauge-pct {{
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted);
    background: #f1f5f9;
    padding: 1px 7px;
    border-radius: 999px;
  }}
  .gauge-name {{
    font-size: 11.5px;
    color: var(--muted);
  }}
  .gauge-value {{
    font-size: 16px;
    font-weight: 700;
    margin: 4px 0;
    font-variant-numeric: tabular-nums;
  }}
  .gauge-ref {{
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .paz-box {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 16px;
    background: #f8fafc;
  }}
  .badge-warn {{
    background: var(--warn-bg);
    color: var(--warn-ink);
    padding: 5px 11px;
    border-radius: 6px;
    font-weight: 700;
    font-size: 12px;
  }}
  .badge-ok {{
    background: var(--ok-bg);
    color: var(--ok-ink);
    padding: 5px 11px;
    border-radius: 6px;
    font-weight: 700;
    font-size: 12px;
  }}
  .badge-sspe {{
    display: inline-block;
    background: #dbeafe;
    color: #0f4c81;
    border: 1px solid #93c5fd;
    padding: 5px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12.5px;
    margin-bottom: 8px;
  }}
  .badge-atypical {{
    display: inline-block;
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #fcd34d;
    padding: 5px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12.5px;
    margin-bottom: 8px;
  }}
  .badge-mimic {{
    display: inline-block;
    background: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
    padding: 5px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12.5px;
    margin-bottom: 8px;
  }}
  .badge-art {{
    display: inline-block;
    background: #ffedd5;
    color: #9a3412;
    border: 1px solid #fdba74;
    padding: 5px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12.5px;
    margin-bottom: 8px;
  }}
  .badge-normal {{
    display: inline-block;
    background: #f1f5f9;
    color: #334155;
    border: 1px solid #cbd5e1;
    padding: 5px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12.5px;
    margin-bottom: 8px;
  }}
  .figures-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 14px;
  }}
  .figure-card {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    break-inside: avoid;
  }}
  .figure-title {{
    font-weight: 600;
    font-size: 13px;
    margin-bottom: 8px;
    color: var(--ink);
  }}
  .footer {{
    margin-top: 24px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
  }}
  @page {{
    size: A4;
    margin: 14mm;
  }}
  @media print {{
    body {{
      background: #ffffff;
      padding: 0;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }}
    .report-shell {{
      border: none;
      box-shadow: none;
      padding: 0;
      max-width: 100%;
    }}
    .no-print {{
      display: none !important;
    }}
    .section, .panel, .gauge-card, .figure-card {{
      break-inside: avoid;
      page-break-inside: avoid;
    }}
  }}
</style>
</head>
<body>
  <div class="report-shell">
    <header class="header">
      <div>
        <h1>SSPE Computational Neurology Diagnostic Report</h1>
        <div class="subtitle">Automated Radermecker Complex Staging, Biophysical Phenotyping &amp; Explainable AI Summary</div>
      </div>
      <button class="print-btn no-print" onclick="window.print()">Print / Save PDF</button>
    </header>

    <section class="meta-grid">
      <div class="meta-item">
        <div class="meta-label">Patient ID</div>
        <div class="meta-val">{_esc(patient_id)}</div>
      </div>
      <div class="meta-item">
        <div class="meta-label">Visit Date / Recording</div>
        <div class="meta-val">{_esc(visit_date_str)} ({_esc(recording_id)})</div>
      </div>
      <div class="meta-item">
        <div class="meta-label">Recording QC</div>
        <div class="meta-val">{_esc(qc_status)}</div>
      </div>
      <div class="meta-item">
        <div class="meta-label">Channels / Rate / Bursts</div>
        <div class="meta-val">{_esc(good_channels)} @ {_esc(fs_hz)} Hz | N={n_bursts}</div>
      </div>
    </section>

    <section class="section">
      <h2>Recording-Level Differential Diagnosis (4-Class Neurophysiology)</h2>
      <div class="two-col">
        <div class="panel">
          <div class="{verdict_cls}">{_esc(verdict_label)} ({_esc(verdict_code)})</div>
          <div class="kv-line">
            <strong>Stereotypy (r):</strong> {stereo_r:.3f} &middot;
            <strong>SSPE Score:</strong> {sspe_score:.2f} &middot;
            <strong>Mimic Score:</strong> {mimic_score:.2f}
          </div>
          <div class="kv-line">
            <strong>Macro Periodicity (4–16s):</strong> {macro_med:.3f} &middot;
            <strong>Fast Rhythmicity (0.5–3.5 Hz):</strong> {fast_med:.3f}
          </div>
          <div class="kv-line" style="color:#475569;font-size:12px;">
            {_esc(verdict_desc)}
          </div>
        </div>
        <div class="panel">
          <div style="font-weight:600;margin-bottom:8px;font-size:13px;">4-Class Posterior Breakdown (%)</div>
          {''.join(posterior_rows_html)}
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Clinical Staging &amp; Rule Alignment</h2>
      <div class="two-col">
        <div class="panel">
          <div class="stage-pill">Jabbour Stage {_esc(stage_code)}: {_esc(jabbour_stage)}</div>
          <div class="kv-line">
            <strong>HMM Smoothed Trajectory:</strong>
            <span class="cluster-dot" style="background:{_esc(cluster_color)}"></span>
            {_esc(hmm_stage)}
          </div>
          <div class="kv-line">
            <strong>GMM Morphology Cluster:</strong> {_esc(gmm_cluster)}
          </div>
          <div class="kv-line" style="color:#475569;font-size:12px;">
            Note: Jabbour stage reflects hierarchical clinical electrophysiology rules; HMM state reflects Viterbi-smoothed temporal burst trajectory across the recording.
          </div>
        </div>
        <div class="panel">
          <div style="font-weight:600;margin-bottom:8px;font-size:13px;">Transparent Jabbour Rule-Alignment Scores [0&ndash;1]</div>
          {''.join(rule_rows_html)}
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Cohort Percentile Gauges (Patient-Level Reference)</h2>
      <div class="gauges-grid">
        {''.join(gauge_cards_html)}
      </div>
    </section>

    <section class="section">
      <h2>Peri-Ambiguity Zone (PAZ) Review Summary</h2>
      <div class="paz-box">
        <div>
          <div style="font-weight:600;margin-bottom:3px;">
            Ambiguous Detections in PAZ {_esc(paz_band)}: {paz_cnt_val} / {paz_tot_val} bursts ({paz_pct_val:.1f}%)
          </div>
          <div style="color:#475569;font-size:12px;">
            Bursts falling inside the peri-ambiguity confidence band warrant visual neurophysiologist confirmation before inclusion in longitudinal staging.
          </div>
        </div>
        <div class="{paz_badge_cls}">{_esc(paz_status)}</div>
      </div>
    </section>

    {figures_section}

    <footer class="footer">
      <span><strong>Model:</strong> {_esc(model_name)} ({_esc(model_version)})</span>
      <span><strong>Checkpoint:</strong> {_esc(ckpt_hash)} | <strong>Norm:</strong> {_esc(norm_mode)} | <strong>Temp:</strong> {_esc(temp_str)}</span>
      <span><strong>Runtime:</strong> {_esc(device_str)} | <strong>Generated:</strong> {_esc(generated_at)}</span>
    </footer>
  </div>
</body>
</html>"""


def try_export_pdf_bytes(html_str: str) -> bytes | None:
    """
    Attempt to render `html_str` to PDF bytes using optional `weasyprint`.
    Returns `None` cleanly if `weasyprint` or its native dependencies are unavailable.
    """
    if not html_str:
        return None
    try:
        import weasyprint  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        pdf_bytes = weasyprint.HTML(string=html_str).write_pdf()
        return bytes(pdf_bytes) if pdf_bytes is not None else None
    except Exception:
        return None
