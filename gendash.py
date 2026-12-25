"""SSPE Computational Neurology Dashboard (Wave 4: Scaling, 4-Class Differential & Cleanup)."""

from __future__ import annotations

import html
import os
import re
import tempfile
from typing import Any, Mapping, Sequence

import mne
from mne.time_frequency import tfr_array_morlet
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.signal import butter, hilbert, sosfiltfilt
import streamlit as st

from sspe_core.biophysics import (
    align_burst_polarities,
    compute_delta_wpli_nmf,
    extract_centered_waveforms,
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.checkpoint import load_checkpoint
from sspe_core.config import (
    CLASS_NAMES_3,
    CLASS_NAMES_4,
    CLUSTER_COLOR_MAP,
    CLUSTER_ORDER,
    JABBOUR_STAGES,
    STANDARD_10_20,
    InferenceConfig,
    SignalConfig,
    StagingConfig,
)
from sspe_core.preprocessing import fast_block_max_sieve, load_and_preprocess_edf
from sspe_core.reporting import generate_clinical_report_html, try_export_pdf_bytes
from sspe_core.runtime import InferenceEngine
from sspe_core.staging import (
    add_temporal_staging_metrics,
    classify_jabbour_dataframe,
    classify_jabbour_stage,
    compute_periodicity_index,
    deduplicate_and_compute_ibi,
    verify_recording_sspe_differential,
)
from sspe_core.stats import (
    aggregate_patient_level,
    analyze_hmm_state_switching_mechanisms,
    build_clinical_metadata_template,
    build_differential_biomarker_atlas,
    compute_longitudinal_progression,
    correlate_clinical_metadata,
    export_latex_table1,
    run_cohort_hypothesis_tests,
)
from sspe_core.storage import WaveformStore, load_cohort_models
from sspe_core.xai import compute_attention_rollout_and_film, fit_fitzhugh_nagumo


CHANNELS: list[str] = list(STANDARD_10_20)
DEFAULT_WEIGHTS_PATH = "sspe_transformer_v3.pth"
WEIGHTS_FALLBACK_ORDER: tuple[str, ...] = (
    "sspe_transformer_v3.pth",
    "sspe_transformer_v2.pth",
    "sspe_transformer_weights.pth",
)
DEFAULT_COHORT_CSV = "sspe_cohort_analysis.csv"
DEFAULT_GRAMMAR_NPZ = "universal_sspe_grammar.npz"
DEFAULT_COHORT_MODELS = "cohort_models.joblib"

_DIFFERENTIAL_BADGE_META: dict[str, tuple[str, str, str]] = {
    "CONFIRMED_SSPE": (
        "Confirmed SSPE",
        "#0f4c81",
        "Stereotyped generalized Radermecker complexes with 4–16 s macro-periodicity and low fast rhythmicity.",
    ),
    "POSSIBLE_ATYPICAL_SSPE": (
        "Possible / Atypical SSPE",
        "#d97706",
        "Moderate SSPE posterior or stereotypy; correlate with Jabbour clinical staging and longitudinal EEG.",
    ),
    "NON_SSPE_EPILEPTIFORM_MIMIC": (
        "Non-SSPE Epileptiform Mimic",
        "#dc2626",
        "Elevated 0.5–3.5 Hz rhythmicity, polymorphic discharges, or non-SSPE neuro posterior (e.g. CJD GPDs, 3 Hz absence, ictal seizure).",
    ),
    "ARTIFACT_DOMINATED": (
        "Artifact-Dominated Recording",
        "#b45309",
        "Candidate detections dominated by physiological or technical artifacts (EMG, EOG, electrode pop, movement).",
    ),
    "NORMAL_OR_NONSPECIFIC": (
        "Normal / Nonspecific EEG",
        "#475569",
        "No stereotyped Radermecker complexes or sustained epileptiform mimic detected.",
    ),
}

_MNE_1020_TEMP_MAP: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

BIPOLAR_BANANA_PAIRS: tuple[tuple[str, str], ...] = (
    ("Fp1", "F7"),
    ("F7", "T3"),
    ("T3", "T5"),
    ("T5", "O1"),
    ("Fp2", "F8"),
    ("F8", "T4"),
    ("T4", "T6"),
    ("T6", "O2"),
    ("Fp1", "F3"),
    ("F3", "C3"),
    ("C3", "P3"),
    ("P3", "O1"),
    ("Fp2", "F4"),
    ("F4", "C4"),
    ("C4", "P4"),
    ("P4", "O2"),
    ("Fz", "Cz"),
    ("Cz", "Pz"),
)

_RADAR_FEATURES: tuple[str, ...] = (
    "Periodicity_Index_PI",
    "CWT_Delta_PLV",
    "Peak_to_Peak_uV",
    "Suppression_Ratio_SR",
    "Background_Index",
    "CWT_Suppression_dB",
    "PAC_Modulation_Index",
    "Template_Similarity",
)

_COORDS_RAW = np.array(
    [
        [-0.3, 0.9, -0.1],
        [0.3, 0.9, -0.1],
        [-0.8, 0.6, -0.1],
        [-0.4, 0.6, 0.5],
        [0.0, 0.6, 0.7],
        [0.4, 0.6, 0.5],
        [0.8, 0.6, -0.1],
        [-0.9, 0.0, -0.1],
        [-0.5, 0.0, 0.7],
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 0.7],
        [0.9, 0.0, -0.1],
        [-0.8, -0.6, -0.1],
        [-0.4, -0.6, 0.5],
        [0.0, -0.6, 0.7],
        [0.4, -0.6, 0.5],
        [0.8, -0.6, -0.1],
        [-0.3, -0.9, -0.1],
        [0.3, -0.9, -0.1],
    ],
    dtype=np.float64,
)
_COORDS_RADII = np.sqrt(np.sum(_COORDS_RAW ** 2, axis=1, keepdims=True))
COORDS_1020 = (_COORDS_RAW / _COORDS_RADII) * 1.05


# ==============================================================================
# 1. Cached Data, Storage, and Model Loaders
# ==============================================================================
def _normalize_cluster_labels(series: pd.Series) -> pd.Series:
    """Normalize cluster label strings to match canonical CLUSTER_ORDER entries."""
    alias_map = {
        "1": CLUSTER_ORDER[0],
        "Cluster 1": CLUSTER_ORDER[0],
        "Cluster Stage 1": CLUSTER_ORDER[0],
        "2": CLUSTER_ORDER[1],
        "Cluster 2": CLUSTER_ORDER[1],
        "Cluster Stage 2": CLUSTER_ORDER[1],
        "3": CLUSTER_ORDER[2],
        "Cluster 3": CLUSTER_ORDER[2],
        "Cluster Stage 3": CLUSTER_ORDER[2],
    }
    raw = series.astype(str).str.strip()
    mapped = raw.replace(alias_map)
    return mapped


@st.cache_data(show_spinner=False)
def load_data(csv_path: str = DEFAULT_COHORT_CSV) -> pd.DataFrame:
    """Load cohort CSV with complete schema fallbacks matching sspe_core."""
    df = pd.read_csv(csv_path)

    if "Patient_ID" not in df.columns:
        df["Patient_ID"] = "UNKNOWN"
    df["Patient_ID"] = df["Patient_ID"].astype(str)

    if "Morphology_Cluster" not in df.columns:
        df["Morphology_Cluster"] = CLUSTER_ORDER[1]
    else:
        df["Morphology_Cluster"] = _normalize_cluster_labels(df["Morphology_Cluster"])

    if "HMM_Morphology_Cluster" not in df.columns:
        df["HMM_Morphology_Cluster"] = df["Morphology_Cluster"]
    else:
        df["HMM_Morphology_Cluster"] = _normalize_cluster_labels(df["HMM_Morphology_Cluster"])

    if "HMM_Smoothed_Stage" not in df.columns:
        df["HMM_Smoothed_Stage"] = df["HMM_Morphology_Cluster"]

    if "Timestamp_s" not in df.columns:
        df["Timestamp_s"] = 0.0
    if "Inter_Burst_Interval_s" not in df.columns:
        df["Inter_Burst_Interval_s"] = np.nan
    if "Rolling_Median_IBI_s" not in df.columns:
        df["Rolling_Median_IBI_s"] = df["Inter_Burst_Interval_s"]

    if "IBI_Periodicity_CoV" not in df.columns:
        df["IBI_Periodicity_CoV"] = 1.0
    else:
        df["IBI_Periodicity_CoV"] = (
            df.groupby("Patient_ID")["IBI_Periodicity_CoV"].bfill().ffill().fillna(1.0)
        )

    if "Periodicity_Index_PI" not in df.columns:
        df["Periodicity_Index_PI"] = compute_periodicity_index(
            df["IBI_Periodicity_CoV"], multiplier=120.0, is_cov=True
        )

    numeric_defaults: dict[str, float] = {
        "AI_Confidence": 0.5,
        "Peak_to_Peak_uV": 0.0,
        "Scaled_Absolute_V": 0.0,
        "Relative_Amplitude_SNR": 0.0,
        "Relative_Delta_Ratio": 0.0,
        "Spectral_Entropy": 0.0,
        "Burst_Width_sec": 0.0,
        "Sharpness": 0.0,
        "Bilateral_Synchrony_BSI": 0.0,
        "Suppression_Ratio_SR": 0.0,
        "CWT_Delta_PLV": 0.0,
        "CWT_Suppression_dB": 0.0,
        "Template_Similarity": 0.0,
        "PAC_Modulation_Index": 0.0,
        "PAC_Patient_Pooled_MI": 0.0,
        "PAC_Surrogate_Z": 0.0,
        "Aperiodic_1f_Exponent": 0.0,
        "Beta_Excess_Over_1f_dB": 0.0,
        "Sample_Entropy_Cz": 0.0,
        "Eigenburst_PC1": 0.0,
        "Eigenburst_PC2": 0.0,
        "Delta_Connectivity_A1": 0.0,
        "Delta_Connectivity_A2": 0.0,
        "Delta_Connectivity_A3": 0.0,
        "Delta_Connectivity_A4": 0.0,
        "Spatial_Generality": 0.0,
        "Electrode_Pop_Ratio": 0.0,
        "Frontal_EOG_Ratio": 0.0,
        "EMG_HF_Ratio": 0.0,
        "Macro_Periodicity_4_16s": 0.0,
        "Fast_Rhythmicity_05_35hz": 0.0,
        "P_Artifact": 0.0,
        "P_NonSSPE_Neuro": 0.0,
        "Latent_X": 0.0,
        "Latent_Y": 0.0,
    }
    if "Fast_Rhythmicity_05_35Hz" in df.columns and "Fast_Rhythmicity_05_35hz" not in df.columns:
        df["Fast_Rhythmicity_05_35hz"] = df["Fast_Rhythmicity_05_35Hz"]
    for col, default_val in numeric_defaults.items():
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default_val)

    if "P_SSPE" not in df.columns:
        df["P_SSPE"] = df["AI_Confidence"]
    else:
        df["P_SSPE"] = pd.to_numeric(df["P_SSPE"], errors="coerce").fillna(df["AI_Confidence"])

    if "P_Background" not in df.columns:
        df["P_Background"] = np.clip(
            1.0 - df["P_SSPE"] - df["P_Artifact"] - df["P_NonSSPE_Neuro"], 0.0, 1.0
        )
    else:
        df["P_Background"] = pd.to_numeric(df["P_Background"], errors="coerce").fillna(
            np.clip(1.0 - df["P_SSPE"] - df["P_Artifact"] - df["P_NonSSPE_Neuro"], 0.0, 1.0)
        )

    if "Recording_Stereotypy_R" not in df.columns:
        df["Recording_Stereotypy_R"] = np.nan
    else:
        df["Recording_Stereotypy_R"] = pd.to_numeric(df["Recording_Stereotypy_R"], errors="coerce")

    if "Recording_Differential_Verdict" not in df.columns:
        df["Recording_Differential_Verdict"] = pd.Series([None] * len(df), dtype="object")

    if "Background_Index" not in df.columns:
        df["Background_Index"] = np.clip(1.0 - (df["Suppression_Ratio_SR"] / 100.0), 0.0, 1.0)
    else:
        df["Background_Index"] = pd.to_numeric(df["Background_Index"], errors="coerce").fillna(
            np.clip(1.0 - (df["Suppression_Ratio_SR"] / 100.0), 0.0, 1.0)
        )

    if "PAZ_Warning" not in df.columns:
        df["PAZ_Warning"] = False
    else:
        df["PAZ_Warning"] = df["PAZ_Warning"].fillna(False).astype(bool)

    if "Visit_Date" not in df.columns:
        df["Visit_Date"] = pd.Series([None] * len(df), dtype="object")

    if "Clinical_Jabbour_Stage" not in df.columns:
        df["Clinical_Jabbour_Stage"] = classify_jabbour_dataframe(df)

    if "Burst_ID" not in df.columns:
        df["Burst_ID"] = [
            f"{pid}_{ts:.3f}" for pid, ts in zip(df["Patient_ID"], df["Timestamp_s"])
        ]

    return df


@st.cache_resource(show_spinner=False)
def get_waveform_store(
    shards_dir: str = "waveforms",
    legacy_npz: str = "burst_waveforms.npz",
) -> WaveformStore | None:
    """Open a cached WaveformStore supporting sharded `waveforms/` and legacy `.npz` lazily."""
    if os.path.isdir(shards_dir):
        has_index = os.path.isfile(os.path.join(shards_dir, "index.parquet"))
        has_npz = any(name.endswith(".npz") for name in os.listdir(shards_dir))
        if has_index or has_npz:
            return WaveformStore(shards_dir)
    if os.path.isfile(legacy_npz):
        return WaveformStore(legacy_npz)
    return None


@st.cache_data(show_spinner=False)
def load_grammar(
    path: str = DEFAULT_GRAMMAR_NPZ,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Load canonical template, eigenburst PCs, and explained variance ratios."""
    if not os.path.isfile(path):
        return None, None, None
    with np.load(path) as grammar:
        canonical = np.asarray(grammar["canonical_template"], dtype=np.float32)
        eigenbursts = np.asarray(grammar["eigenbursts"], dtype=np.float32)
        explained = np.asarray(grammar["explained_variance"], dtype=np.float32)
    return canonical, eigenbursts, explained


@st.cache_data(show_spinner=False)
def load_grammar_extras(path: str = DEFAULT_GRAMMAR_NPZ) -> dict[str, Any]:
    """Load optional PAC comodulogram, FOOOF 1/f spectral decomposition, and Delta wPLI archetypes."""
    if not os.path.isfile(path):
        return {}
    extras: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as grammar:
        for key in (
            "pac_phase_freqs",
            "pac_amp_freqs",
            "pac_comodulogram_mi",
            "pac_comodulogram_z",
            "psd_freqs",
            "psd_median_db",
            "psd_aperiodic_db",
            "psd_aperiodic_exponent",
            "delta_wpli_components",
        ):
            if key in grammar.files:
                extras[key] = np.asarray(grammar[key], dtype=np.float32)
        if "delta_wpli_archetypes" in grammar.files:
            extras["delta_wpli_archetypes"] = [
                str(x) for x in np.asarray(grammar["delta_wpli_archetypes"]).ravel().tolist()
            ]
    return extras


@st.cache_resource(show_spinner=False)
def load_cohort_models_cached(path: str = DEFAULT_COHORT_MODELS) -> dict[str, Any] | None:
    """Load fitted cohort GMM/HMM/PaCMAP models if available."""
    if not os.path.isfile(path):
        return None
    try:
        return load_cohort_models(path)
    except Exception:
        return None


def resolve_default_weights_path(weights_path: str | None = None) -> str:
    """Resolve model checkpoint preferring v3 -> v2 -> legacy weights."""
    if weights_path and weights_path != DEFAULT_WEIGHTS_PATH and os.path.isfile(weights_path):
        return weights_path
    for candidate in WEIGHTS_FALLBACK_ORDER:
        if os.path.isfile(candidate):
            return candidate
    return weights_path or DEFAULT_WEIGHTS_PATH


@st.cache_resource(show_spinner=False)
def load_xai_model_cached(weights_path: str | None = None) -> tuple[Any, dict[str, Any] | None]:
    """Load RadermeckerTransformer once for Attention Rollout and FiLM attribution."""
    resolved = resolve_default_weights_path(weights_path)
    if not os.path.isfile(resolved):
        return None, None
    model, meta = load_checkpoint(resolved, device="cpu", for_inference=True)
    return model, meta


def _signal_config_from_meta(meta: Mapping[str, Any] | None, montage_override: str | None = None) -> SignalConfig:
    """Build a SignalConfig honoring checkpoint `preprocessing_config` with optional montage override."""
    pre = dict((meta or {}).get("preprocessing_config") or {})
    kwargs: dict[str, Any] = {}
    for field_name in (
        "fs", "lowcut_hz", "highcut_hz", "notch_hz", "window_sec", "step_sec",
        "broken_channel_uv", "flat_channel_std_uv", "montage_mode",
    ):
        if field_name in pre and pre[field_name] is not None:
            kwargs[field_name] = pre[field_name]
    if montage_override is not None:
        kwargs["montage_mode"] = str(montage_override)
    return SignalConfig(**kwargs)


@st.cache_resource(show_spinner=False)
def get_inference_engine_cached(
    weights_path: str | None = None,
) -> tuple[InferenceEngine | None, dict[str, Any] | None]:
    """Initialize and cache an isolated InferenceEngine (separate model instance from XAI)."""
    resolved = resolve_default_weights_path(weights_path)
    if not os.path.isfile(resolved):
        return None, None
    model, meta = load_checkpoint(resolved, device="cpu", for_inference=True)
    if model is None or meta is None:
        return None, None
    cal = meta.get("calibration", {}) or {}
    temp = float(cal.get("temperature", 1.0))
    class_bias = cal.get("class_bias")
    sig_cfg = _signal_config_from_meta(meta)
    engine = InferenceEngine(
        model=model,
        inference_cfg=InferenceConfig(threshold=float(cal.get("optimal_threshold", 0.50))),
        signal_cfg=sig_cfg,
        cache_dir="./npu_cache",
        temperature=temp,
        class_bias=class_bias,
        enable_openvino=True,
    )
    return engine, meta


@st.cache_data(show_spinner=False)
def load_patient_erp_and_waves(
    _store: WaveformStore | None,
    store_id: str,
    patient_id: str,
    burst_ids_tuple: tuple[str, ...],
) -> tuple[np.ndarray | None, np.ndarray, list[str]]:
    """
    Lazily load only top-K bursts for `patient_id`, center around Cz without `np.roll`,
    polarity-align via `align_burst_polarities`, and compute median-baselined ERP.
    """
    del store_id
    if _store is None or not burst_ids_tuple:
        return None, np.empty((0, 19, 2048), dtype=np.float32), []

    waves_map = _store.get_patient_waveforms(patient_id, burst_ids=burst_ids_tuple)
    for bid in burst_ids_tuple:
        if bid not in waves_map:
            single = _store.get_waveform(bid, patient_id=patient_id)
            if single is not None:
                waves_map[bid] = single

    ordered_ids = [bid for bid in burst_ids_tuple if bid in waves_map]
    if not ordered_ids:
        return None, np.empty((0, 19, 2048), dtype=np.float32), []

    centered, valid_ids = extract_centered_waveforms(
        waves_map, ordered_ids, cz_idx=9, target_samples=2048
    )
    if centered.shape[0] == 0:
        return None, np.empty((0, 19, 2048), dtype=np.float32), []

    aligned = align_burst_polarities(centered, cz_idx=9)
    raw_erp = np.median(aligned, axis=0)
    erp_window = (raw_erp - np.median(raw_erp, axis=1, keepdims=True)).astype(np.float32)
    return erp_window, aligned, valid_ids


@st.cache_data(show_spinner=False)
def load_single_burst_waveform(
    _store: WaveformStore | None,
    store_id: str,
    burst_id: str,
    patient_id: str,
) -> np.ndarray | None:
    """Lazily read a single (19, 2048) float32 waveform from WaveformStore."""
    del store_id
    if _store is None:
        return None
    return _store.get_waveform(burst_id, patient_id=patient_id)


# ==============================================================================
# 2. Cached Analytics & Plotly Figure Builders
# ==============================================================================
def _style_marker_traces(fig: go.Figure, **marker_kwargs: Any) -> go.Figure:
    """Style only marker scatter traces without mutating trendlines or density contours."""
    fig.update_traces(
        marker=marker_kwargs,
        selector=dict(type="scatter", mode="markers"),
    )
    return fig


def _robust_bounds(
    series: Any,
    lo_q: float = 0.01,
    hi_q: float = 0.99,
    hard_min: float | None = None,
    hard_max: float | None = None,
    pad_frac: float = 0.06,
) -> list[float]:
    """Compute outlier-resistant axis bounds `[lo, hi]` with padding and optional hard clamps."""
    arr = np.asarray(series, dtype=np.float64).ravel()
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        lo = 0.0 if hard_min is None else float(hard_min)
        hi = 1.0 if hard_max is None else float(hard_max)
        if hi <= lo:
            hi = lo + 1.0
        return [lo, hi]

    q_lo = float(np.quantile(vals, lo_q))
    q_hi = float(np.quantile(vals, hi_q))
    span = max(q_hi - q_lo, 1e-6)
    lo = q_lo - span * float(pad_frac)
    hi = q_hi + span * float(pad_frac)

    if hard_min is not None:
        lo = max(float(hard_min), lo)
    if hard_max is not None:
        hi = min(float(hard_max), hi)
    if hi <= lo:
        if hard_min is not None and hard_max is not None and hard_max > hard_min:
            return [float(hard_min), float(hard_max)]
        hi = lo + 1.0
    return [float(lo), float(hi)]


def _clinical_range(series: Any, metric: str) -> list[float]:
    """Return clinically valid axis bounds for known SSPE neurophysiology biomarkers."""
    arr = np.asarray(series, dtype=np.float64).ravel()
    vals = arr[np.isfinite(arr)]

    if metric == "Suppression_Ratio_SR":
        return [0.0, 100.0]
    if metric in ("CWT_Delta_PLV", "Relative_Delta_Ratio", "Spectral_Entropy"):
        return [0.0, 1.0]
    if metric == "Bilateral_Synchrony_BSI":
        has_neg = vals.size > 0 and float(np.min(vals)) < 0.0
        return [-1.0 if has_neg else 0.0, 1.0]
    if metric == "Template_Similarity":
        has_neg = vals.size > 0 and float(np.min(vals)) < 0.0
        return [-1.0 if has_neg else 0.0, 1.0]
    if metric in ("Rolling_Median_IBI_s", "Inter_Burst_Interval_s"):
        q98 = float(np.quantile(vals, 0.98)) if vals.size > 0 else 16.0
        return [0.0, min(35.0, max(16.0, q98 * 1.15))]
    if metric == "CWT_Suppression_dB":
        return [-20.0, 20.0]
    if metric == "Peak_to_Peak_uV":
        q99 = float(np.quantile(vals, 0.99)) if vals.size > 0 else 500.0
        return [0.0, max(100.0, q99 * 1.1)]
    if metric == "Sample_Entropy_Cz":
        q99 = float(np.quantile(vals, 0.99)) if vals.size > 0 else 1.2
        return [0.0, max(1.5, q99 * 1.1)]
    if metric == "PAC_Modulation_Index":
        q99 = float(np.quantile(vals, 0.99)) if vals.size > 0 else 0.04
        return [0.0, max(0.05, q99 * 1.15)]
    return _robust_bounds(vals)


def _scaled_marker_size(
    series: Any,
    lo_q: float = 0.05,
    hi_q: float = 0.95,
    out_min: float = 2.0,
    out_max: float = 18.0,
) -> np.ndarray:
    """Scale marker bubble sizes using robust quantiles clamped to `[2, 18]`."""
    arr = np.asarray(series, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.full(arr.shape, 0.5 * (out_min + out_max), dtype=np.float64)

    med_val = float(np.median(arr[finite_mask]))
    clean = np.where(finite_mask, arr, med_val)
    lo = float(np.quantile(clean, lo_q))
    hi = float(np.quantile(clean, hi_q))
    if hi - lo <= 1e-9:
        return np.full(arr.shape, 0.5 * (out_min + out_max), dtype=np.float64)

    norm = np.clip((clean - lo) / (hi - lo), 0.0, 1.0)
    return np.clip(out_min + norm * (out_max - out_min), out_min, out_max)


def _render_stacked_eeg_traces(
    fig: go.Figure,
    waves: np.ndarray,
    times: np.ndarray,
    ch_names: Sequence[str],
    gain: float = 1.0,
    min_spacing: float = 60.0,
    highlight_central: bool = False,
    line_color: str = "#1f77b4",
    cal_at_bottom: bool = False,
) -> float:
    """
    Plot stacked multi-channel EEG traces using median-of-per-channel-98th-percentile spacing,
    soft-clipping to `±2.2 * spacing` (preserving exact raw µV hover), and a clinical
    `1.0 s | 200/500 µV` calibration bar. Returns computed channel `spacing`.
    """
    clean = np.nan_to_num(np.asarray(waves, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    clean = clean - np.median(clean, axis=1, keepdims=True)
    n_ch = len(ch_names)

    ch_std = np.std(clean, axis=1)
    active = ch_std >= 1e-6
    if np.any(active):
        ch_p98 = np.percentile(np.abs(clean[active]), 98, axis=1)
        med_p98 = float(np.median(ch_p98))
    else:
        med_p98 = 50.0

    spacing = max(med_p98 * 2.2, float(min_spacing))
    clip_lim = 2.2 * spacing

    for i, ch in enumerate(ch_names):
        raw_ch = clean[i]
        vis_ch = clip_lim * np.tanh((raw_ch * float(gain)) / clip_lim)
        is_central = highlight_central and (ch in ("C3", "Cz", "C4"))
        color = (
            ("#4B9cd3" if is_central else "rgba(120, 130, 145, 0.78)")
            if highlight_central
            else line_color
        )
        width = (1.8 if is_central else 1.0) if highlight_central else 1.1
        fig.add_trace(
            go.Scatter(
                x=times,
                y=vis_ch - i * spacing,
                mode="lines",
                name=ch,
                customdata=raw_ch,
                hovertemplate=f"{ch}<br>t=%{{x:.3f}}s<br>Raw=%{{customdata:.1f}} µV<extra></extra>",
                line=dict(width=width, color=color),
                showlegend=False,
            )
        )

    # Explicit clinical calibration bar (1.0 s horizontal + 200 µV / 500 µV vertical)
    t0 = float(times[0])
    t1 = float(times[-1])
    span_t = max(t1 - t0, 0.5)
    bar_dur = min(1.0, 0.25 * span_t)
    cal_uv = 500.0 if med_p98 >= 250.0 else 200.0
    bar_h = cal_uv * float(gain)
    if bar_h > 1.85 * spacing:
        for cand_uv in (200.0, 100.0, 50.0, 20.0):
            if cand_uv * float(gain) <= 1.85 * spacing:
                cal_uv = cand_uv
                bar_h = cand_uv * float(gain)
                break
        else:
            cal_uv = max(5.0, round((1.85 * spacing) / max(float(gain), 1e-6) / 5.0) * 5.0)
            bar_h = cal_uv * float(gain)

    x_end = t1 - 0.03 * span_t
    x_start = x_end - bar_dur
    y_base = (-n_ch * spacing + 0.12 * spacing) if cal_at_bottom else (0.32 * spacing)
    if y_base + bar_h > 2.22 * spacing and not cal_at_bottom:
        y_base = max(0.05 * spacing, 2.18 * spacing - bar_h)

    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end, x_end],
            y=[y_base, y_base, y_base + bar_h],
            mode="lines",
            line=dict(color="#f59e0b", width=2.8),
            hoverinfo="skip",
            showlegend=False,
            name="Calibration Bar",
        )
    )
    fig.add_annotation(
        x=0.5 * (x_start + x_end),
        y=y_base,
        yshift=-11 if cal_at_bottom else 12,
        text=f"<b>{bar_dur:.1f} s | {int(cal_uv)} µV</b>",
        showarrow=False,
        font=dict(size=10.5, color="#f59e0b"),
        bgcolor="rgba(15, 23, 42, 0.72)",
        borderpad=2,
    )
    return spacing


@st.cache_data(show_spinner=False)
def build_pacmap_figure(df: pd.DataFrame) -> go.Figure:
    """Build cached Tab 1 PaCMAP + GMM density figure (3 cluster traces, WebGL for large cohorts)."""
    if df.empty or "Latent_X" not in df.columns or "Latent_Y" not in df.columns:
        fig = go.Figure()
        fig.update_layout(title="PaCMAP Global/Local Manifold (No Data)", height=460)
        return fig
    render_mode = "webgl" if len(df) > 5000 else "svg"
    fig = px.scatter(
        df,
        x="Latent_X",
        y="Latent_Y",
        color="Morphology_Cluster",
        title="PaCMAP Global/Local Manifold (with GMM Density)",
        hover_data=[c for c in ("Patient_ID", "Burst_ID", "Peak_to_Peak_uV", "Periodicity_Index_PI") if c in df.columns],
        custom_data=[c for c in ("Burst_ID", "Patient_ID") if c in df.columns],
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
        render_mode=render_mode,
    )
    fig_density = px.density_contour(
        df,
        x="Latent_X",
        y="Latent_Y",
        color="Morphology_Cluster",
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
    )
    fig_density.update_traces(showlegend=False)
    fig.update_traces(
        marker=dict(size=6 if len(df) > 5000 else 8, opacity=0.72, line=dict(width=0.5, color="DarkSlateGrey")),
        selector=dict(mode="markers"),
    )
    fig.add_traces(fig_density.data)
    fig.update_layout(
        clickmode="event+select",
        xaxis=dict(range=_robust_bounds(df["Latent_X"]), title="Latent X"),
        yaxis=dict(range=_robust_bounds(df["Latent_Y"]), title="Latent Y"),
        height=460,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_progression_figure(
    df_ibi: pd.DataFrame,
    target_patient: str | None = None,
    compare_patients: tuple[str, ...] = (),
    view_mode: str = "Selected Patient + Cohort IQR",
) -> go.Figure:
    """Build a clean, scalable Tab 1 rolling IBI trajectory figure (no 341-patient clutter or unstable OLS)."""
    if df_ibi.empty:
        fig = go.Figure()
        fig.update_layout(title="Disease Progression (No Valid Rolling IBI Data)", height=460)
        return fig

    fig = go.Figure()
    work = df_ibi.copy()
    work["_t_bin"] = (np.floor(work["Timestamp_s"].to_numpy(dtype=np.float64) / 30.0) * 30.0 + 15.0)

    def _add_cohort_iqr_band(sub_df: pd.DataFrame, label: str, fill_rgba: str, line_hex: str) -> None:
        if sub_df.empty:
            return
        binned = (
            sub_df.groupby("_t_bin")["Rolling_Median_IBI_s"]
            .agg(
                q25=lambda s: float(np.percentile(s, 25)),
                med="median",
                q75=lambda s: float(np.percentile(s, 75)),
                cnt="count",
            )
            .reset_index()
        )
        binned = binned[binned["cnt"] >= 5].sort_values("_t_bin")
        if len(binned) < 2:
            return
        x_b = binned["_t_bin"].to_numpy()
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x_b, x_b[::-1]]),
                y=np.concatenate([binned["q75"].to_numpy(), binned["q25"].to_numpy()[::-1]]),
                fill="toself",
                fillcolor=fill_rgba,
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                name=f"{label} IQR (25–75%)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_b,
                y=binned["med"].to_numpy(),
                mode="lines",
                line=dict(color=line_hex, width=2.2, dash="dash"),
                name=f"{label} Median",
            )
        )

    def _add_patient_trace(pat_id: str, color_hex: str | None = None, highlight: bool = False) -> None:
        p_df = work[work["Patient_ID"] == pat_id].sort_values("Timestamp_s")
        if p_df.empty:
            return
        sz = _scaled_marker_size(p_df["IBI_Periodicity_CoV"], out_min=5.0, out_max=12.0)
        verdict = (
            str(p_df["Recording_Differential_Verdict"].iloc[0])
            if "Recording_Differential_Verdict" in p_df.columns
            else ""
        )
        med_ibi = float(p_df["Rolling_Median_IBI_s"].median())
        line_style = dict(width=2.6 if highlight else 1.8)
        if color_hex:
            line_style["color"] = color_hex
        marker_style = dict(
            size=sz,
            opacity=0.88 if highlight else 0.72,
            line=dict(width=0.8, color="rgba(20,20,30,0.8)"),
        )
        if color_hex:
            marker_style["color"] = color_hex
        fig.add_trace(
            go.Scatter(
                x=p_df["Timestamp_s"],
                y=p_df["Rolling_Median_IBI_s"],
                mode="lines+markers",
                line=line_style,
                marker=marker_style,
                name=f"{pat_id} (med {med_ibi:.2f}s{', ' + verdict if verdict and highlight else ''})",
                customdata=np.stack(
                    [
                        p_df["Burst_ID"].astype(str),
                        p_df["IBI_Periodicity_CoV"].round(3),
                        p_df["Periodicity_Index_PI"].round(1),
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>t=%{x:.1f}s | Rolling IBI=%{y:.2f}s"
                    "<br>Burst=%{customdata[0]}<br>CoV=%{customdata[1]} | PI=%{customdata[2]}<extra></extra>"
                ),
            )
        )
        # Robust Theil-Sen median slope only for stable recordings (>=10 bursts & >=120s span)
        t_arr = p_df["Timestamp_s"].to_numpy(dtype=np.float64)
        y_arr = p_df["Rolling_Median_IBI_s"].to_numpy(dtype=np.float64)
        if highlight and len(t_arr) >= 10 and (t_arr[-1] - t_arr[0]) >= 120.0:
            from scipy.stats import theilslopes

            slope, intercept, _, _ = theilslopes(y_arr, t_arr)
            y_fit = intercept + slope * np.array([t_arr[0], t_arr[-1]])
            fig.add_trace(
                go.Scatter(
                    x=[t_arr[0], t_arr[-1]],
                    y=y_fit,
                    mode="lines",
                    line=dict(color="#F59E0B", width=2.2, dash="dot"),
                    name=f"{pat_id} Robust Trend ({slope * 600.0:+.2f}s/10min)",
                )
            )

    if view_mode == "Cohort IQR by Jabbour Stage" and "Clinical_Jabbour_Stage" in work.columns:
        stage_styles = [
            ("Stage I (Early)", "rgba(56,189,248,0.18)", "#38BDF8"),
            ("Stage II (Classic)", "rgba(250,204,21,0.18)", "#FACC15"),
            ("Stage III (Severe)", "rgba(248,113,113,0.18)", "#F87171"),
        ]
        for st_name, rgba_c, hex_c in stage_styles:
            _add_cohort_iqr_band(work[work["Clinical_Jabbour_Stage"] == st_name], st_name, rgba_c, hex_c)
        title_str = "Disease Progression — Cohort Rolling IBI Median & IQR by Jabbour Stage"
        x_src = work["Timestamp_s"]
        y_src = work["Rolling_Median_IBI_s"]
    elif view_mode == "Compare Patients" and compare_patients:
        palette = ["#38BDF8", "#F59E0B", "#34D399", "#F472B6", "#A78BFA", "#FB7185", "#2DD4BF", "#FBBF24"]
        for i, pid in enumerate(compare_patients[:8]):
            _add_patient_trace(pid, color_hex=palette[i % len(palette)], highlight=(pid == target_patient))
        sub_cmp = work[work["Patient_ID"].isin(compare_patients[:8])]
        title_str = f"Disease Progression — Rolling IBI Comparison ({len(compare_patients[:8])} Patients)"
        x_src = sub_cmp["Timestamp_s"] if not sub_cmp.empty else work["Timestamp_s"]
        y_src = sub_cmp["Rolling_Median_IBI_s"] if not sub_cmp.empty else work["Rolling_Median_IBI_s"]
    else:
        # Default: Confirmed SSPE cohort IQR band + selected patient crisp trajectory
        ref_df = (
            work[work["Recording_Differential_Verdict"] == "CONFIRMED_SSPE"]
            if "Recording_Differential_Verdict" in work.columns
            and (work["Recording_Differential_Verdict"] == "CONFIRMED_SSPE").any()
            else work
        )
        sel_pid = target_patient if (target_patient and (work["Patient_ID"] == target_patient).any()) else str(work["Patient_ID"].iloc[0])
        p_sub = work[work["Patient_ID"] == sel_pid]
        max_t = float(p_sub["Timestamp_s"].max()) if not p_sub.empty else float(work["Timestamp_s"].max())
        _add_cohort_iqr_band(
            ref_df[ref_df["Timestamp_s"] <= max_t + 30.0],
            "Confirmed SSPE Cohort",
            "rgba(148,163,184,0.22)",
            "#94A3B8",
        )
        _add_patient_trace(sel_pid, color_hex="#38BDF8", highlight=True)
        title_str = f"Disease Progression — {sel_pid} vs. Confirmed SSPE Cohort IQR"
        x_src = p_sub["Timestamp_s"] if not p_sub.empty else work["Timestamp_s"]
        y_src = pd.concat([p_sub["Rolling_Median_IBI_s"], ref_df["Rolling_Median_IBI_s"]], ignore_index=True)

    fig.update_layout(
        title=title_str,
        xaxis=dict(range=_robust_bounds(x_src, hard_min=0.0), title="Timestamp (s)"),
        yaxis=dict(
            range=_clinical_range(y_src, "Rolling_Median_IBI_s"),
            title="Rolling Median IBI (s)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(size=10)),
        height=480,
        margin=dict(l=50, r=20, t=75, b=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_bsi_sr_figure(df: pd.DataFrame, log_amp: bool = False) -> go.Figure:
    """Build cached Tab 1 Suppression Ratio vs Bilateral Synchrony scatter."""
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="Burnout vs. Synchrony (No Data)", height=430)
        return fig
    plot_df = df.copy()
    amp_raw = plot_df["Peak_to_Peak_uV"].to_numpy(dtype=np.float64)
    amp_sz_src = np.log10(np.maximum(amp_raw, 1.0)) if log_amp else amp_raw
    plot_df["_marker_sz"] = _scaled_marker_size(amp_sz_src)
    fig = px.scatter(
        plot_df,
        x="Suppression_Ratio_SR",
        y="Bilateral_Synchrony_BSI",
        color="Morphology_Cluster",
        size="_marker_sz",
        size_max=14,
        title=f"Burnout vs. Synchrony (SR vs BSI){' [Log Amp]' if log_amp else ''}",
        hover_data=["Patient_ID", "Burst_ID", "Peak_to_Peak_uV"],
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
    )
    _style_marker_traces(fig, opacity=0.8, line=dict(width=1, color="DarkSlateGrey"))
    fig.update_layout(
        xaxis=dict(range=_clinical_range(plot_df["Suppression_Ratio_SR"], "Suppression_Ratio_SR"), title="Suppression Ratio (%)"),
        yaxis=dict(range=_clinical_range(plot_df["Bilateral_Synchrony_BSI"], "Bilateral_Synchrony_BSI"), title="Bilateral Synchrony Index (BSI)"),
        height=430,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_paz_histogram_figure(df: pd.DataFrame) -> go.Figure:
    """Build cached Tab 1 PAZ warning histogram per patient."""
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="PAZ Triggers per Patient (No Data)", height=430)
        return fig
    fig = px.histogram(
        df,
        x="Patient_ID",
        color="PAZ_Warning",
        barmode="group",
        title="Predictive Ambiguity Zone (PAZ) Triggers per Patient",
        color_discrete_map={True: "#d9534f", False: "#4B9cd3"},
    )
    fig.update_layout(
        xaxis=dict(title="Patient ID", tickangle=-35),
        yaxis=dict(title="Number of Detected Bursts"),
        height=430,
        margin=dict(l=50, r=20, t=50, b=85),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_cwt_scatter_figure(df: pd.DataFrame, log_amp: bool = False) -> go.Figure:
    """Build cached Tab 1 CWT Delta PLV vs Suppression Drop figure."""
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="Hemispheric Sync vs. Post-Burst Silence (No Data)", height=430)
        return fig
    plot_df = df.copy()
    amp_raw = plot_df["Peak_to_Peak_uV"].to_numpy(dtype=np.float64)
    amp_sz_src = np.log10(np.maximum(amp_raw, 1.0)) if log_amp else amp_raw
    plot_df["_marker_sz"] = _scaled_marker_size(amp_sz_src)
    fig = px.scatter(
        plot_df,
        x="CWT_Delta_PLV",
        y="CWT_Suppression_dB",
        color="Morphology_Cluster",
        size="_marker_sz",
        size_max=14,
        title=f"Hemispheric Sync vs. Post-Burst Silence{' [Log Amp]' if log_amp else ''}",
        hover_data=["Patient_ID", "Burst_ID", "Peak_to_Peak_uV"],
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
    )
    _style_marker_traces(fig, opacity=0.8, line=dict(width=1, color="DarkSlateGrey"))
    fig.update_layout(
        xaxis=dict(range=_clinical_range(plot_df["CWT_Delta_PLV"], "CWT_Delta_PLV"), title="Delta Phase-Locking Value (PLV)"),
        yaxis=dict(range=_clinical_range(plot_df["CWT_Suppression_dB"], "CWT_Suppression_dB"), title="ERSP Suppression Drop (dB)"),
        height=430,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_plv_boxplot_figure(df: pd.DataFrame) -> go.Figure:
    """Build cached Tab 1 Delta PLV box plot by Morphology Cluster."""
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="White Matter Tract Breakdown (No Data)", height=430)
        return fig
    fig = px.box(
        df,
        x="Morphology_Cluster",
        y="CWT_Delta_PLV",
        color="Morphology_Cluster",
        title="White Matter Tract Breakdown (PLV by Stage)",
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
    )
    fig.update_layout(
        xaxis_title="Assigned Morphology Cluster",
        yaxis=dict(range=_clinical_range(df["CWT_Delta_PLV"], "CWT_Delta_PLV"), title="Delta Phase-Locking Value (PLV)"),
        showlegend=False,
        height=430,
        margin=dict(l=50, r=20, t=50, b=60),
    )
    return fig


@st.cache_data(show_spinner=False)
def compute_cohort_stats_cached(df: pd.DataFrame, group_col: str) -> dict[str, Any]:
    """Compute cached anti-pseudoreplication unique-subject stats, FDR, Cliff's delta, and LaTeX Table 1."""
    patient_df = aggregate_patient_level(df)
    if "Base_Patient_ID" in patient_df.columns:
        sort_c = (
            ["Base_Patient_ID", "Visit_Date", "Patient_ID"]
            if "Visit_Date" in patient_df.columns
            else ["Base_Patient_ID", "Patient_ID"]
        )
        patient_df = (
            patient_df.sort_values(sort_c, na_position="last")
            .drop_duplicates(subset=["Base_Patient_ID"], keep="first")
            .reset_index(drop=True)
        )
    stats_res = run_cohort_hypothesis_tests(patient_df, group_col=group_col, patient_level=False)
    latex_table = export_latex_table1(patient_df, group_col=group_col)
    return {
        "patient_df": patient_df,
        "stats_res": stats_res,
        "latex_table": latex_table,
    }


@st.cache_data(show_spinner=False)
def compute_ersp_figure(erp_cz: np.ndarray, fs: int = 256) -> go.Figure:
    """Compute cached Morlet CWT ERSP using `n_cycles = np.clip(freqs / 2.0, 3.0, None)`."""
    freqs = np.arange(1, 31, 1, dtype=np.float64)
    n_cycles = np.clip(freqs / 2.0, 3.0, None)
    data_in = np.asarray(erp_cz, dtype=np.float64).reshape(1, 1, -1)
    power = tfr_array_morlet(
        data_in,
        sfreq=float(fs),
        freqs=freqs,
        n_cycles=n_cycles,
        output="power",
        n_jobs=1,
        verbose="ERROR",
    )
    zxx = power[0, 0, :, :]
    times = np.linspace(0.0, float(erp_cz.shape[-1]) / float(fs), erp_cz.shape[-1])

    baseline_cols = np.where(times < 2.0)[0]
    if len(baseline_cols) > 0:
        baseline_power = np.mean(zxx[:, baseline_cols], axis=1, keepdims=True)
        zxx_db = 10.0 * np.log10((zxx + 1e-12) / (baseline_power + 1e-12))
    else:
        zxx_db = 10.0 * np.log10(zxx + 1e-12)

    abs_db = np.abs(zxx_db[np.isfinite(zxx_db)])
    p98 = float(np.percentile(abs_db, 98)) if abs_db.size > 0 else 10.0
    vmax = max(8.0, min(25.0, p98))

    fig = go.Figure(
        data=go.Heatmap(
            z=zxx_db,
            x=times,
            y=freqs,
            colorscale="RdBu_r",
            zmid=0.0,
            zmin=-vmax,
            zmax=vmax,
            zsmooth="best",
            colorbar=dict(title="Power (dB)"),
        )
    )
    fig.update_layout(
        xaxis_title="Time in 8-sec Window (s)",
        yaxis_title="Frequency (Hz)",
        xaxis=dict(range=[float(times[0]), float(times[-1])]),
        yaxis=dict(range=[1.0, 30.0]),
        height=380,
        margin=dict(l=50, r=20, t=35, b=45),
    )
    return fig


@st.cache_data(show_spinner=False)
def run_fhn_simulation(
    erp_cz: np.ndarray,
    fs: int = 256,
    w_ei: float = 1.2,
    time_scale: float = 1.0,
    time_shift: float = 0.0,
    auto_fit: bool = False,
) -> dict[str, Any]:
    """Run cached smooth-Gaussian FitzHugh-Nagumo neural mass simulation/fit."""
    return fit_fitzhugh_nagumo(
        erp_cz=erp_cz,
        fs=fs,
        w_ei=float(w_ei),
        time_scale=float(time_scale),
        time_shift=float(time_shift),
        auto_fit=bool(auto_fit),
    )


def build_fhn_overlay_figure(erp_cz: np.ndarray, fhn_res: dict[str, Any]) -> go.Figure:
    """Build Plotly overlay of real patient Cz ERP vs FitzHugh-Nagumo ODE trace."""
    t_sec = fhn_res["t_sec"]
    sim_uv = fhn_res["sim_uv"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=erp_cz,
            mode="lines",
            name="Real Patient EEG (Cz)",
            opacity=0.65,
            line=dict(color="#4B9cd3", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=sim_uv,
            mode="lines",
            name=f"FHN ODE Fit (R²={fhn_res['r2']:.3f})",
            line=dict(color="#d9534f", width=2.2),
        )
    )
    fig.update_layout(
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (µV)",
        xaxis=dict(range=[float(t_sec[0]), float(t_sec[-1])]),
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=20, t=40, b=45),
    )
    return fig


def normalize_eeg_window(raw_win: np.ndarray, iqr_floor_uv: float = 10.0) -> np.ndarray:
    """Apply quantile normalization matching `sspe_core.biophysics.extract_window_features_batch`."""
    arr = np.nan_to_num(np.asarray(raw_win, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    q25, med, q75 = np.quantile(arr, [0.25, 0.50, 0.75], axis=1)
    iqr = np.maximum(q75 - q25, iqr_floor_uv)
    norm = ((arr - med[:, None]) / iqr[:, None]).astype(np.float32)
    std_ch = np.std(arr, axis=1)
    max_abs = np.max(np.abs(arr), axis=1)
    bad = (std_ch < 1e-6) | (max_abs > 2000.0)
    norm[bad] = 0.0
    return norm


def build_xai_eeg_rollout_figure(
    raw_win: np.ndarray,
    xai_res: Mapping[str, Any],
    ch_names: Sequence[str] = CHANNELS,
    fs: int = 256,
) -> go.Figure:
    """Plot 19-ch EEG burst with Attention Rollout saliency ribbon overlaid."""
    arr = np.asarray(raw_win, dtype=np.float64)
    times = np.asarray(
        xai_res.get("time_sec", np.arange(arr.shape[1], dtype=np.float64) / float(max(fs, 1))),
        dtype=np.float64,
    )
    saliency = np.asarray(xai_res["saliency_1d"], dtype=np.float32)
    n_ch = len(ch_names)

    fig = go.Figure()
    spacing = _render_stacked_eeg_traces(
        fig=fig,
        waves=arr,
        times=times,
        ch_names=ch_names,
        gain=1.0,
        min_spacing=50.0,
        highlight_central=True,
        cal_at_bottom=True,
    )

    # Attention ribbon band at the top of the montage + scaled overlay
    ribbon_base = spacing * 1.05
    ribbon_top = ribbon_base + saliency * (spacing * 1.15)
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([times, times[::-1]]),
            y=np.concatenate([ribbon_top, np.full_like(ribbon_top, ribbon_base)]),
            fill="toself",
            fillcolor="rgba(242, 169, 0, 0.35)",
            line=dict(color="rgba(242, 169, 0, 0.85)", width=1),
            name="Attention Rollout [0–1]",
            hoverinfo="skip",
        )
    )

    # Highlight high-attention temporal intervals (> 0.65) across all channels
    high_mask = saliency >= 0.65
    if np.any(high_mask):
        in_seg = False
        seg_start = 0.0
        for idx, flag in enumerate(high_mask):
            if flag and not in_seg:
                seg_start = float(times[idx])
                in_seg = True
            elif not flag and in_seg:
                fig.add_vrect(
                    x0=seg_start,
                    x1=float(times[idx]),
                    fillcolor="rgba(217, 83, 79, 0.12)",
                    layer="below",
                    line_width=0,
                )
                in_seg = False
        if in_seg:
            fig.add_vrect(
                x0=seg_start,
                x1=float(times[-1]),
                fillcolor="rgba(217, 83, 79, 0.12)",
                layer="below",
                line_width=0,
            )

    tick_vals = [ribbon_base + spacing * 0.55] + [-i * spacing for i in range(n_ch)]
    tick_text = ["Attn Rollout"] + list(ch_names)
    fig.update_layout(
        title="19-Channel EEG Burst + Transformer Attention Rollout Overlay",
        xaxis=dict(range=[float(times[0]), float(times[-1])], title="Time in Window (s)"),
        yaxis=dict(
            range=[-n_ch * spacing, 2.3 * spacing],
            tickvals=tick_vals,
            ticktext=tick_text,
            title="10-20 Channels",
        ),
        height=640,
        margin=dict(l=75, r=25, t=45, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def build_film_attribution_figure(xai_res: Mapping[str, Any]) -> go.Figure:
    """Build FiLM biomarker attribution horizontal bar chart."""
    imp_map: Mapping[str, float] = xai_res["film_importance"]
    std_map: Mapping[str, float] = xai_res["film_standardized"]
    items = sorted(imp_map.items(), key=lambda kv: kv[1])
    labels = [k.replace("_", " ") for k, _ in items]
    vals = [float(v) * 100.0 for _, v in items]
    std_vals = [float(std_map.get(k, 0.0)) for k, _ in items]

    fig = go.Figure(
        data=go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=vals, colorscale="Blues", showscale=False),
            customdata=std_vals,
            hovertemplate="%{y}<br>Attribution: %{x:.1f}%<br>Standardized Value: %{customdata:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="FiLM Biophysical Gating Attribution (%)",
        xaxis=dict(range=[0.0, max(25.0, max(vals) * 1.15) if vals else 100.0], title="Normalized Attribution Share (%)"),
        yaxis_title="",
        height=440 if len(items) > 10 else 380,
        margin=dict(l=165, r=20, t=45, b=45),
    )
    return fig


@st.cache_data(show_spinner=False)
def apply_spatial_montage(
    waves: np.ndarray,
    montage_mode: str,
    fs: int = 256,
) -> np.ndarray:
    """Transform `(19, T)` or `(B, 19, T)` waves to Original, Average Ref, or Surface Laplacian (CSD)."""
    arr = np.asarray(waves, dtype=np.float64)
    mode = montage_mode.strip().lower()
    if mode.startswith("original"):
        return arr.copy()

    was_2d = arr.ndim == 2
    stack = arr[None, :, :] if was_2d else arr.copy()

    if mode.startswith("average"):
        std_ch = np.std(stack, axis=(0, 2))
        active = std_ch >= 1e-6
        if np.any(active):
            ref = np.mean(stack[:, active, :], axis=1, keepdims=True)
            stack[:, active, :] = stack[:, active, :] - ref
        return stack[0] if was_2d else stack

    # Surface Laplacian (CSD) via MNE with safe T3/T4/T5/T6 mapping
    try:
        ch_mapped = [_MNE_1020_TEMP_MAP.get(ch, ch) for ch in CHANNELS]
        info = mne.create_info(ch_names=ch_mapped, sfreq=float(fs), ch_types="eeg")
        montage = mne.channels.make_standard_montage("standard_1020")
        info.set_montage(montage, on_missing="ignore", verbose="ERROR")
        epochs = mne.EpochsArray(stack * 1e-6, info, verbose="ERROR")
        csd_epochs = mne.preprocessing.compute_current_source_density(epochs, verbose="ERROR")
        out = csd_epochs.get_data() * 1e6
        return out[0] if was_2d else out
    except Exception:
        # Safe fallback to average reference if degenerate channels prevent CSD
        ref = np.mean(stack, axis=1, keepdims=True)
        out = stack - ref
        return out[0] if was_2d else out


@st.cache_data(show_spinner=False)
def _build_scalp_mesh_trace() -> tuple[go.Surface, go.Scatter3d]:
    """Build cached 3D scalp surface and nose orientation marker."""
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi / 2 + 0.2, 30)
    uu, vv = np.meshgrid(u, v)
    x_head = 0.85 * np.cos(uu) * np.sin(vv)
    y_head = 0.95 * np.sin(uu) * np.sin(vv)
    z_head = 1.05 * np.cos(vv) - 0.1
    head_surface = go.Surface(
        x=x_head,
        y=y_head,
        z=z_head,
        colorscale=[[0, "rgba(220, 220, 220, 0.15)"], [1, "rgba(220, 220, 220, 0.15)"]],
        showscale=False,
        opacity=0.15,
        hoverinfo="skip",
        name="Scalp",
    )
    nose_marker = go.Scatter3d(
        x=[0],
        y=[1.1],
        z=[-0.15],
        mode="markers",
        marker=dict(size=12, color="grey", opacity=0.5),
        hoverinfo="text",
        text=["Nose / Anterior"],
        name="Orientation",
    )
    return head_surface, nose_marker


@st.cache_data(show_spinner=False)
def build_3d_topomap_figure(
    erp_window: np.ndarray,
    aligned_waves: np.ndarray,
    montage_label: str = "Original",
) -> go.Figure:
    """Build cached 3D topological source map with dead channels explicitly zeroed."""
    std_devs = np.std(erp_window, axis=1)
    if aligned_waves.ndim == 3 and aligned_waves.shape[0] > 0:
        temporal_medians = np.median(aligned_waves, axis=2, keepdims=True)
        zero_centered = aligned_waves - temporal_medians
        channel_power = np.mean(np.max(np.abs(zero_centered), axis=2), axis=0)
    else:
        channel_power = np.max(np.abs(erp_window), axis=1)

    max_std = float(np.max(std_devs)) if std_devs.size > 0 else 0.0
    dead_mask = (std_devs < 1e-6) | (std_devs < max_std * 0.01)
    channel_power = np.where(dead_mask, 0.0, channel_power)
    max_pwr = float(np.max(channel_power)) if np.max(channel_power) > 0 else 1.0

    head_surface, nose_marker = _build_scalp_mesh_trace()
    orbs = go.Scatter3d(
        x=COORDS_1020[:, 0],
        y=COORDS_1020[:, 1],
        z=COORDS_1020[:, 2],
        mode="markers+text",
        text=CHANNELS,
        textposition="top center",
        marker=dict(
            size=np.clip((channel_power / max_pwr) * 20.0 + 8.0, 8.0, 28.0),
            color=channel_power,
            colorscale="Inferno",
            opacity=0.9,
            showscale=True,
            colorbar=dict(title="Peak (µV)"),
        ),
        hovertemplate="%{text}<br>Peak Power: %{marker.color:.1f}<extra></extra>",
        name=f"Electrodes ({montage_label})",
    )
    fig = go.Figure(data=[head_surface, nose_marker, orbs])
    fig.update_layout(
        scene=dict(
            aspectmode="data",
            xaxis_visible=False,
            yaxis_visible=False,
            zaxis_visible=False,
        ),
        height=480,
        margin=dict(l=0, r=0, b=0, t=20),
    )
    return fig


@st.cache_data(show_spinner=False)
def compute_connectivity_matrix(
    erp_window: np.ndarray,
    aligned_waves: np.ndarray,
    method: str = "Zero-Lag Correlation",
    fs: int = 256,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute 19x19 cortical connectivity (`Zero-Lag Correlation` or `Delta wPLI`)
    with dead channels (`std < 1e-6`) explicitly zeroed to prevent fake `r = 1.0` edges.
    """
    n_ch = erp_window.shape[0]
    std_devs = np.std(erp_window, axis=1)
    dead_mask = std_devs < 1e-6
    dead_channels = [CHANNELS[i] for i in range(n_ch) if dead_mask[i]]

    conn_mat = np.zeros((n_ch, n_ch), dtype=np.float64)
    active_idx = np.where(~dead_mask)[0]
    if len(active_idx) < 2:
        return conn_mat, dead_channels

    if method == "Zero-Lag Correlation":
        sub = erp_window[active_idx].astype(np.float64)
        corr_sub = np.abs(np.corrcoef(sub))
        corr_sub = np.nan_to_num(corr_sub, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr_sub, 0.0)
        conn_mat[np.ix_(active_idx, active_idx)] = corr_sub
    else:
        # Volume-conduction-immune Delta wPLI (1-4 Hz)
        waves = (
            aligned_waves
            if (aligned_waves.ndim == 3 and aligned_waves.shape[0] > 0)
            else erp_window[None, :, :]
        )
        nyq = float(fs) / 2.0
        sos = butter(4, [1.0 / nyq, 4.0 / nyq], btype="band", output="sos")
        tri_r, tri_c = np.triu_indices(len(active_idx), k=1)
        pair_wpli = np.zeros(len(tri_r), dtype=np.float64)
        valid_bursts = 0

        for burst in waves:
            sub_burst = burst[active_idx].astype(np.float64)
            if np.any(np.std(sub_burst, axis=1) < 1e-8):
                continue
            delta_sig = sosfiltfilt(sos, sub_burst, axis=1)
            analytic = hilbert(delta_sig, axis=1)
            im_cross = np.imag(analytic[tri_r] * np.conj(analytic[tri_c]))
            num = np.abs(np.mean(im_cross, axis=1))
            den = np.mean(np.abs(im_cross), axis=1) + 1e-12
            pair_wpli += np.clip(num / den, 0.0, 1.0)
            valid_bursts += 1

        if valid_bursts > 0:
            pair_wpli /= float(valid_bursts)
            sub_mat = np.zeros((len(active_idx), len(active_idx)), dtype=np.float64)
            sub_mat[tri_r, tri_c] = pair_wpli
            sub_mat[tri_c, tri_r] = pair_wpli
            conn_mat[np.ix_(active_idx, active_idx)] = sub_mat

    # Explicitly enforce dead-channel zeroing
    conn_mat[dead_mask, :] = 0.0
    conn_mat[:, dead_mask] = 0.0
    np.fill_diagonal(conn_mat, 0.0)
    return conn_mat, dead_channels


def build_connectivity_network_figure(
    conn_mat: np.ndarray,
    thresh: float,
    method_label: str,
) -> go.Figure:
    """Build circular 19-ch connectivity graph above `thresh`."""
    graph = nx.Graph()
    graph.add_nodes_from(CHANNELS)
    pos = nx.circular_layout(CHANNELS)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_count = 0
    for i in range(len(CHANNELS)):
        for j in range(i + 1, len(CHANNELS)):
            if conn_mat[i, j] > thresh:
                graph.add_edge(CHANNELS[i], CHANNELS[j], weight=float(conn_mat[i, j]))
                x0, y0 = pos[CHANNELS[i]]
                x1, y1 = pos[CHANNELS[j]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
                edge_count += 1

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.8, color="#888"),
        hoverinfo="none",
        mode="lines",
    )
    node_x = [pos[node][0] for node in graph.nodes()]
    node_y = [pos[node][1] for node in graph.nodes()]
    deg = [graph.degree(node) for node in graph.nodes()]
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=CHANNELS,
        textposition="top center",
        hovertext=[f"{ch}: {d} edges" for ch, d in zip(CHANNELS, deg)],
        hoverinfo="text",
        marker=dict(
            color=deg,
            colorscale="Blues",
            cmin=0,
            cmax=max(max(deg), 1),
            size=24,
            showscale=True,
            colorbar=dict(title="Node Degree"),
            line=dict(color="DarkSlateGrey", width=2),
        ),
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title=f"{method_label} (>{thresh:.2f} | {edge_count} edges)",
            showlegend=False,
            hovermode="closest",
            height=460,
            margin=dict(b=15, l=15, r=15, t=45),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(
                scaleanchor="x",
                scaleratio=1,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
            ),
        ),
    )
    return fig


def build_connectivity_heatmap_figure(conn_mat: np.ndarray, method_label: str) -> go.Figure:
    """Build 19x19 symmetric connectivity heatmap."""
    fig = go.Figure(
        data=go.Heatmap(
            z=conn_mat,
            x=CHANNELS,
            y=CHANNELS,
            colorscale="YlGnBu",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Strength"),
            hovertemplate="%{x} ↔ %{y}: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"19×19 {method_label} Matrix",
        height=460,
        margin=dict(l=50, r=20, t=45, b=50),
    )
    return fig


def compute_patient_staging_summary(
    patient_data: pd.DataFrame,
    verdict: str | None = None,
) -> dict[str, Any]:
    """Compute unified Jabbour staging and PI (120*CoV), gated safely on SSPE applicability."""
    n = len(patient_data)
    non_sspe = verdict is not None and verdict not in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE")
    if n == 0 or non_sspe:
        return {
            "stage": "Not Applicable (Non-SSPE / No Confirmed Bursts)",
            "stage_code": "N/A",
            "rule_scores": {s: 0.0 for s in JABBOUR_STAGES},
            "normalized_weights": {s: 0.0 for s in JABBOUR_STAGES},
            "med_amp": float(patient_data["Peak_to_Peak_uV"].median()) if n > 0 and "Peak_to_Peak_uV" in patient_data.columns else 0.0,
            "med_ibi": 0.0,
            "med_sr": float(patient_data["Suppression_Ratio_SR"].median()) if n > 0 and "Suppression_Ratio_SR" in patient_data.columns else 0.0,
            "med_cv": 1.0,
            "pi": 0.0,
            "bg": 1.0,
            "paz_rate": 0.0,
            "hmm_stage": "Not Applicable",
            "hmm_posterior": {},
            "applicable": False,
        }
    med_amp = float(patient_data["Peak_to_Peak_uV"].median())
    ibi_series = patient_data["Rolling_Median_IBI_s"].dropna()
    med_ibi = float(ibi_series.median()) if len(ibi_series) > 0 else None
    med_sr = float(patient_data["Suppression_Ratio_SR"].median())
    paz_rate = float(patient_data["PAZ_Warning"].mean() * 100.0)

    if "IBI_Periodicity_CoV" in patient_data.columns and n > 3:
        med_cv = float(patient_data["IBI_Periodicity_CoV"].median())
    else:
        med_cv = 1.0

    pi = float(compute_periodicity_index(med_cv, multiplier=120.0, is_cov=True))
    if "Background_Index" in patient_data.columns:
        bg = float(patient_data["Background_Index"].median())
    else:
        bg = float(np.clip(1.0 - (med_sr / 100.0), 0.0, 1.0))

    res = classify_jabbour_stage(
        amp_uv=med_amp,
        pi=pi,
        sr=med_sr,
        bg=bg,
        ibi=med_ibi,
        cov=med_cv,
        paz_warning=(paz_rate > 25.0),
    )

    hmm_col = (
        "HMM_Smoothed_Stage"
        if "HMM_Smoothed_Stage" in patient_data.columns
        else "HMM_Morphology_Cluster"
    )
    if hmm_col in patient_data.columns and not patient_data[hmm_col].dropna().empty:
        counts = patient_data[hmm_col].value_counts(normalize=True).to_dict()
        hmm_mode = str(patient_data[hmm_col].mode().iloc[0])
    else:
        counts = {}
        hmm_mode = "Unknown"

    res.update(
        {
            "med_amp": med_amp,
            "med_ibi": med_ibi if med_ibi is not None else 0.0,
            "med_sr": med_sr,
            "med_cv": med_cv,
            "pi": pi,
            "bg": bg,
            "paz_rate": paz_rate,
            "hmm_stage": hmm_mode,
            "hmm_posterior": counts,
            "applicable": True,
        }
    )
    return res


def build_rule_alignment_figure(staging_res: Mapping[str, Any]) -> go.Figure:
    """Build transparent Jabbour rule-alignment bar chart (no fabricated +150 donut)."""
    rule_scores = staging_res["rule_scores"]
    norm_weights = staging_res["normalized_weights"]
    assigned = staging_res["stage"]

    stages = list(JABBOUR_STAGES)
    raw_vals = [float(rule_scores.get(s, 0.0)) for s in stages]
    pct_vals = [float(norm_weights.get(s, 0.0)) * 100.0 for s in stages]
    colors = [
        "#0f4c81" if s == assigned else "#94a3b8"
        for s in stages
    ]

    fig = go.Figure(
        data=go.Bar(
            x=stages,
            y=raw_vals,
            text=[f"{r:.2f} ({p:.0f}%)" for r, p in zip(raw_vals, pct_vals)],
            textposition="auto",
            marker_color=colors,
            hovertemplate="%{x}<br>Rule Alignment: %{y:.3f}<br>Share: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Transparent Jabbour Rule-Alignment Scores [0–1]",
        yaxis=dict(range=[0.0, 1.12], title="Rule Alignment Score"),
        xaxis_title="",
        height=280,
        margin=dict(l=45, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def compute_patient_differential_summary(
    patient_data: pd.DataFrame,
    store: WaveformStore | None,
    patient_id: str,
) -> dict[str, Any]:
    """Compute recording-level 4-class differential verdict & posterior breakdown."""
    if patient_data.empty:
        return {
            "verdict": "NORMAL_OR_NONSPECIFIC",
            "recording_stereotypy_r": 0.0,
            "sspe_score": 0.0,
            "mimic_score": 0.0,
            "macro_periodicity_median": 0.0,
            "fast_rhythmicity_median": 0.0,
            "p_sspe": 0.0,
            "p_non_sspe": 0.0,
            "p_artifact": 0.0,
            "p_background": 1.0,
            "n_candidates": 0,
        }

    work = patient_data.copy()
    if "P_SSPE" not in work.columns and "AI_Confidence" in work.columns:
        work["P_SSPE"] = pd.to_numeric(work["AI_Confidence"], errors="coerce").fillna(0.5)
    if "Fast_Rhythmicity_05_35Hz" not in work.columns and "Fast_Rhythmicity_05_35hz" in work.columns:
        work["Fast_Rhythmicity_05_35Hz"] = pd.to_numeric(
            work["Fast_Rhythmicity_05_35hz"], errors="coerce"
        ).fillna(0.0)

    waves_by_id: dict[str, np.ndarray] = {}
    if store is not None and "Burst_ID" in work.columns:
        top_df = work.nlargest(min(24, len(work)), "P_SSPE")
        bids = tuple(top_df["Burst_ID"].astype(str).tolist())
        waves_by_id = store.get_patient_waveforms(patient_id, burst_ids=bids)
        for bid in bids:
            if bid not in waves_by_id:
                arr = store.get_waveform(bid, patient_id=patient_id)
                if arr is not None:
                    waves_by_id[bid] = arr

    res = verify_recording_sspe_differential(work, waveforms_by_id=waves_by_id)

    # Preserve precomputed recording-level CSV verdict/stereotypy if present and valid
    if "Recording_Differential_Verdict" in work.columns:
        verdicts = work["Recording_Differential_Verdict"].dropna().astype(str).str.strip()
        verdicts = verdicts[verdicts.isin(_DIFFERENTIAL_BADGE_META)]
        if not verdicts.empty:
            res["verdict"] = str(verdicts.mode().iloc[0])
    if "Recording_Stereotypy_R" in work.columns:
        r_vals = pd.to_numeric(work["Recording_Stereotypy_R"], errors="coerce").dropna()
        if not r_vals.empty:
            r_med = float(r_vals.median())
            res["recording_stereotypy_r"] = r_med
            mean_p_s = float(res.get("mean_p_sspe", pd.to_numeric(work["P_SSPE"], errors="coerce").fillna(0.5).mean()))
            macro_m = float(res.get("macro_periodicity_median", 0.0))
            fast_m = float(res.get("fast_rhythmicity_median", 0.0))
            res["sspe_score"] = float(0.45 * mean_p_s + 0.35 * max(r_med, 0.0) + 0.20 * macro_m - 0.30 * fast_m)

    p_sspe = float(pd.to_numeric(work["P_SSPE"], errors="coerce").fillna(0.5).mean())
    p_non = float(
        pd.to_numeric(work.get("P_NonSSPE_Neuro", 0.0), errors="coerce").fillna(0.0).mean()
    )
    p_art = float(pd.to_numeric(work.get("P_Artifact", 0.0), errors="coerce").fillna(0.0).mean())
    p_bg = float(
        pd.to_numeric(
            work.get("P_Background", np.clip(1.0 - p_sspe - p_non - p_art, 0.0, 1.0)),
            errors="coerce",
        )
        .fillna(0.0)
        .mean()
    )
    vec = np.clip(np.array([p_sspe, p_non, p_art, p_bg], dtype=np.float64), 0.0, 1.0)
    tot = float(np.sum(vec))
    vec = (vec / tot) if tot > 1e-9 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    res["p_sspe"] = float(vec[0])
    res["p_non_sspe"] = float(vec[1])
    res["p_artifact"] = float(vec[2])
    res["p_background"] = float(vec[3])
    return res


@st.cache_data(show_spinner=False)
def _cached_patient_differential_summary(
    patient_data: pd.DataFrame,
    _store: WaveformStore | None,
    store_id: str,
    patient_id: str,
) -> dict[str, Any]:
    del store_id
    return compute_patient_differential_summary(patient_data, _store, patient_id)


def _extract_differential_posteriors(diff_res: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Return normalized 4-class posteriors, preferring recording-wide means on 0-burst / non-SSPE cases."""
    verdict = str(diff_res.get("verdict", "NORMAL_OR_NONSPECIFIC"))
    n_cand = int(diff_res.get("n_candidates", 0))
    has_win = any(
        diff_res.get(k) is not None
        for k in ("window_mean_p_sspe", "window_mean_p_non_sspe", "window_mean_p_artifact", "window_mean_p_background")
    )
    use_win = has_win and (n_cand == 0 or verdict not in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE"))
    if use_win:
        raw = [
            float(diff_res.get("window_mean_p_sspe", diff_res.get("p_sspe", 0.0)) or 0.0),
            float(diff_res.get("window_mean_p_non_sspe", diff_res.get("p_non_sspe", 0.0)) or 0.0),
            float(diff_res.get("window_mean_p_artifact", diff_res.get("p_artifact", 0.0)) or 0.0),
            float(diff_res.get("window_mean_p_background", diff_res.get("p_background", 0.0)) or 0.0),
        ]
    else:
        raw = [
            float(diff_res.get("p_sspe", diff_res.get("mean_p_sspe", diff_res.get("window_mean_p_sspe", 0.0))) or 0.0),
            float(diff_res.get("p_non_sspe", diff_res.get("mean_p_non_sspe", diff_res.get("window_mean_p_non_sspe", 0.0))) or 0.0),
            float(diff_res.get("p_artifact", diff_res.get("mean_p_artifact", diff_res.get("window_mean_p_artifact", 0.0))) or 0.0),
            float(diff_res.get("p_background", diff_res.get("window_mean_p_background", 0.0)) or 0.0),
        ]
    arr = np.nan_to_num(np.asarray(raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    s = float(np.sum(arr))
    if s > 1e-9:
        arr = arr / s
    else:
        arr = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])


def build_differential_posterior_figure(diff_res: Mapping[str, Any]) -> go.Figure:
    """Build 4-class posterior breakdown bar chart (SSPE vs Non-SSPE Neuro vs Artifact vs Background)."""
    labels = [
        "P(SSPE)",
        "P(Non-SSPE Neuro / Epilepsy)",
        "P(Artifact)",
        "P(Background)",
    ]
    p_s, p_n, p_a, p_b = _extract_differential_posteriors(diff_res)
    vals = [p_s * 100.0, p_n * 100.0, p_a * 100.0, p_b * 100.0]
    colors = ["#0f4c81", "#dc2626", "#d97706", "#64748b"]
    fig = go.Figure(
        data=go.Bar(
            x=labels,
            y=vals,
            text=[f"{v:.1f}%" for v in vals],
            textposition="auto",
            marker_color=colors,
            hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="4-Class Differential Posterior Breakdown (%)",
        yaxis=dict(range=[0.0, 108.0], title="Mean Posterior (%)"),
        xaxis_title="",
        height=300,
        margin=dict(l=45, r=20, t=45, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_differential_verdict_panel(diff_res: Mapping[str, Any]) -> None:
    """Render recording-level Differential Verdict badge, indices, and 4-class bar chart."""
    verdict = str(diff_res.get("verdict", "NORMAL_OR_NONSPECIFIC"))
    label, color_hex, desc = _DIFFERENTIAL_BADGE_META.get(
        verdict,
        (verdict.replace("_", " ").title(), "#475569", ""),
    )
    stereo_r = float(diff_res.get("recording_stereotypy_r", 0.0))
    sspe_sc = float(diff_res.get("sspe_score", 0.0))
    mimic_sc = float(diff_res.get("mimic_score", 0.0))
    macro_m = float(diff_res.get("macro_periodicity_median", 0.0))
    fast_m = float(diff_res.get("fast_rhythmicity_median", 0.0))

    esc_label = html.escape(label)
    esc_verdict = html.escape(verdict)
    esc_desc = html.escape(desc)
    esc_color = html.escape(color_hex, quote=True)

    dc1, dc2 = st.columns([1.0, 1.3])
    with dc1:
        st.markdown(
            f"""
            <div style="border:1px solid {esc_color};border-left:6px solid {esc_color};
                        border-radius:8px;padding:12px 14px;background:rgba(15,23,42,0.03);">
              <div style="display:inline-block;background:{esc_color};color:#ffffff;
                          padding:4px 12px;border-radius:999px;font-weight:700;font-size:13px;">
                {esc_label} ({esc_verdict})
              </div>
              <p style="margin:10px 0 6px 0;font-size:13px;">{esc_desc}</p>
              <div style="font-size:12.5px;line-height:1.6;">
                <strong>Stereotypy (r):</strong> {stereo_r:.3f} &nbsp;|&nbsp;
                <strong>SSPE Score:</strong> {sspe_sc:.2f} &nbsp;|&nbsp;
                <strong>Mimic Score:</strong> {mimic_sc:.2f}<br/>
                <strong>Macro Periodicity (4–16 s):</strong> {macro_m:.3f} &nbsp;|&nbsp;
                <strong>Fast Rhythmicity (0.5–3.5 Hz):</strong> {fast_m:.3f}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with dc2:
        st.plotly_chart(build_differential_posterior_figure(diff_res), width="stretch")


def build_hmm_timeline_figure(patient_data: pd.DataFrame) -> go.Figure:
    """Plot HMM Viterbi temporal stage timeline across the patient's recording."""
    if patient_data.empty:
        fig = go.Figure()
        fig.update_layout(title="HMM Viterbi Temporal Stage Timeline (No Bursts)", height=340)
        return fig

    ordered = patient_data.sort_values("Timestamp_s").copy()
    ordered["_marker_sz"] = _scaled_marker_size(ordered["Peak_to_Peak_uV"])
    hmm_col = (
        "HMM_Smoothed_Stage"
        if "HMM_Smoothed_Stage" in ordered.columns
        else "Morphology_Cluster"
    )
    fig = px.scatter(
        ordered,
        x="Timestamp_s",
        y=hmm_col,
        color=hmm_col,
        size="_marker_sz",
        size_max=14,
        hover_data=["Burst_ID", "AI_Confidence", "Peak_to_Peak_uV", "Clinical_Jabbour_Stage", "PAZ_Warning"],
        title="HMM Viterbi Smoothed Temporal Trajectory Across Recording",
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={hmm_col: list(CLUSTER_ORDER)},
    )
    # Connect chronological transitions cleanly
    fig.add_trace(
        go.Scatter(
            x=ordered["Timestamp_s"],
            y=ordered[hmm_col],
            mode="lines",
            line=dict(color="rgba(120, 130, 145, 0.45)", width=1.5),
            name="Temporal Trajectory",
            hoverinfo="skip",
        )
    )
    _style_marker_traces(fig, opacity=0.9, line=dict(width=1, color="DarkSlateGrey"))
    fig.update_layout(
        xaxis=dict(range=_robust_bounds(ordered["Timestamp_s"], hard_min=0.0), title="Recording Timestamp (s)"),
        yaxis_title="HMM State",
        height=340,
        margin=dict(l=55, r=20, t=45, b=45),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_decay_manifold_figure(df_ibi: pd.DataFrame, log_amp: bool = False) -> go.Figure:
    """Build cached Tab 5 3D Decay Manifold with global CLUSTER_COLOR_MAP & CLUSTER_ORDER."""
    if df_ibi.empty:
        fig = go.Figure()
        fig.update_layout(title="3D Burnout Trajectory (No Valid Rolling IBI Data)", height=540)
        return fig
    plot_df = df_ibi.copy()
    plot_df["_marker_sz"] = _scaled_marker_size(plot_df["Suppression_Ratio_SR"])
    fig = px.scatter_3d(
        plot_df,
        x="CWT_Delta_PLV",
        y="Rolling_Median_IBI_s",
        z="Peak_to_Peak_uV",
        color="Morphology_Cluster",
        size="_marker_sz",
        size_max=12,
        hover_name="Patient_ID",
        hover_data=["Burst_ID", "Periodicity_Index_PI", "Suppression_Ratio_SR"],
        labels={
            "CWT_Delta_PLV": "White Matter Integrity (PLV) →",
            "Rolling_Median_IBI_s": "Cortical Exhaustion (IBI) →",
            "Peak_to_Peak_uV": "Neuronal Mass (Voltage µV) ↑",
        },
        title=f"3D Burnout Trajectory{' [Log Amplitude]' if log_amp else ''}",
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
    )
    amp_vals = pd.to_numeric(plot_df["Peak_to_Peak_uV"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    pos_amp = amp_vals[amp_vals > 0]
    if log_amp and pos_amp.size > 0:
        z_lo = max(10.0, float(np.quantile(pos_amp, 0.01)) * 0.9)
        z_hi = max(z_lo * 2.0, float(np.quantile(pos_amp, 0.99)) * 1.1)
        zaxis_cfg: dict[str, Any] = dict(type="log", range=[float(np.log10(z_lo)), float(np.log10(z_hi))])
    else:
        zaxis_cfg = dict(type="linear", range=_clinical_range(amp_vals, "Peak_to_Peak_uV"))

    fig.update_layout(
        scene=dict(
            aspectmode="cube",
            xaxis=dict(range=[1.0, 0.0]),
            yaxis=dict(range=_clinical_range(plot_df["Rolling_Median_IBI_s"], "Rolling_Median_IBI_s")),
            zaxis=zaxis_cfg,
        ),
        height=540,
        margin=dict(l=0, r=0, b=0, t=45),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_radar_figure(df: pd.DataFrame) -> go.Figure:
    """Build cached 8-axis radar normalized by robust 5th–95th percentiles (prefers unbiased pooled PAC & 1/f)."""
    use_pooled = (
        "PAC_Patient_Pooled_MI" in df.columns
        and float(pd.to_numeric(df["PAC_Patient_Pooled_MI"], errors="coerce").abs().max()) > 1e-9
    )
    use_1f = (
        "Aperiodic_1f_Exponent" in df.columns
        and float(pd.to_numeric(df["Aperiodic_1f_Exponent"], errors="coerce").abs().max()) > 1e-9
    )
    cand_features = [
        ("PAC_Patient_Pooled_MI" if (f == "PAC_Modulation_Index" and use_pooled) else f)
        for f in _RADAR_FEATURES
    ]
    if use_1f and "Aperiodic_1f_Exponent" not in cand_features:
        cand_features.append("Aperiodic_1f_Exponent")
    avail_features = [f for f in cand_features if f in df.columns]
    if df.empty or not avail_features:
        fig = go.Figure()
        fig.update_layout(title="Multi-Dimensional Biomarker Radar (No Data)", height=450)
        return fig

    radar_df = df.groupby("Morphology_Cluster")[avail_features].median().reset_index()

    for feat in avail_features:
        vals = pd.to_numeric(df[feat], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            radar_df[feat] = 0.0
            continue
        q05, q95 = np.quantile(vals, [0.05, 0.95])
        if q95 > q05 + 1e-9:
            radar_df[feat] = np.clip((radar_df[feat] - q05) / (q95 - q05), 0.0, 1.0)
        else:
            radar_df[feat] = 0.5

    fig = go.Figure()
    lookup = {str(r["Morphology_Cluster"]): r for _, r in radar_df.iterrows()}
    ordered_names = [c for c in CLUSTER_ORDER if c in lookup] + [
        c for c in lookup if c not in CLUSTER_ORDER
    ]
    axis_labels = [f.replace("_", " ") for f in avail_features]

    for cluster_name in ordered_names:
        row = lookup[cluster_name]
        r_vals = row[avail_features].astype(float).tolist()
        r_vals.append(r_vals[0])
        theta_vals = axis_labels + [axis_labels[0]]
        fig.add_trace(
            go.Scatterpolar(
                r=r_vals,
                theta=theta_vals,
                fill="toself",
                name=cluster_name,
                line_color=CLUSTER_COLOR_MAP.get(cluster_name, "#4B9cd3"),
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0.0, 1.0],
                tickvals=[0.25, 0.5, 0.75, 1.0],
                ticktext=["0.25", "0.50", "0.75", "1.00"],
            )
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5),
        height=450,
        margin=dict(l=65, r=65, b=60, t=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def _cached_hmm_audit(df: pd.DataFrame) -> dict[str, Any]:
    return analyze_hmm_state_switching_mechanisms(df)


@st.cache_data(show_spinner=False)
def _cached_clinical_corr(df: pd.DataFrame, ext_meta: pd.DataFrame | None) -> dict[str, Any]:
    return correlate_clinical_metadata(df, metadata_df=ext_meta)


@st.cache_data(show_spinner=False)
def _cached_diff_atlas(benchmark_path: str, df: pd.DataFrame) -> dict[str, Any]:
    return build_differential_biomarker_atlas(benchmark_report_path=benchmark_path, cohort_df=df)


@st.cache_data(show_spinner=False)
def build_longitudinal_3d_figure(
    df_visits: pd.DataFrame,
    log_amp: bool = False,
) -> tuple[go.Figure | None, pd.DataFrame]:
    """Compute longitudinal progression velocities and build directed V1 -> V2 -> V3 3D trajectories."""
    prog_df = compute_longitudinal_progression(df_visits)
    if prog_df.empty:
        return None, prog_df

    # Summarize each visit in 3D manifold coordinates (parse only unique visit-identity tuples)
    from sspe_core.stats import _parse_visit_identity

    id_cols = [
        c
        for c in ("Patient_ID", "Base_Patient_ID", "Visit_Date", "Session_ID", "Session_Order", "Recording_ID", "EDF_File")
        if c in df_visits.columns
    ]
    uniq_df = df_visits[id_cols].drop_duplicates().copy()
    parsed_rows = []
    for _, row in uniq_df.iterrows():
        base_pat, v_ts, s_ord, v_label = _parse_visit_identity(row)
        parsed_rows.append(
            {
                "base_patient_id": base_pat,
                "visit_ts": v_ts,
                "sess_ord": s_ord if s_ord is not None else -1,
                "visit_label": v_label,
            }
        )
    uniq_meta = pd.concat([uniq_df.reset_index(drop=True), pd.DataFrame(parsed_rows)], axis=1)
    work = df_visits.merge(uniq_meta, on=id_cols, how="left")

    multi_bases = set(prog_df["base_patient_id"].unique())
    work = work[work["base_patient_id"].isin(multi_bases)]

    ibi_col = (
        "Rolling_Median_IBI_s"
        if "Rolling_Median_IBI_s" in work.columns and work["Rolling_Median_IBI_s"].notna().any()
        else "Inter_Burst_Interval_s"
    )

    visit_pts = []
    for (bpat, vlab), grp in work.groupby(["base_patient_id", "visit_label"], sort=False):
        ts_nonnull = grp["visit_ts"].dropna()
        v_ts = ts_nonnull.iloc[0] if not ts_nonnull.empty else pd.NaT
        ord_vals = grp.loc[grp["sess_ord"] >= 0, "sess_ord"]
        v_ord = int(ord_vals.iloc[0]) if not ord_vals.empty else 0
        visit_pts.append(
            {
                "base_patient_id": bpat,
                "visit_label": vlab,
                "visit_ts": v_ts,
                "sess_ord": v_ord,
                "plv": float(pd.to_numeric(grp.get("CWT_Delta_PLV", 0.0), errors="coerce").median()),
                "ibi": float(pd.to_numeric(grp.get(ibi_col, 0.0), errors="coerce").median()),
                "amp": float(pd.to_numeric(grp.get("Peak_to_Peak_uV", 0.0), errors="coerce").median()),
            }
        )
    pts_df = pd.DataFrame(visit_pts)
    fig = go.Figure()
    palette = px.colors.qualitative.Set2

    for p_idx, (bpat, p_grp) in enumerate(pts_df.groupby("base_patient_id")):
        p_sorted = p_grp.sort_values(
            by=["visit_ts", "sess_ord", "visit_label"], na_position="last"
        ).reset_index(drop=True)
        col = palette[p_idx % len(palette)]
        labels = [f"{bpat} ({r['visit_label']})" for _, r in p_sorted.iterrows()]
        fig.add_trace(
            go.Scatter3d(
                x=p_sorted["plv"],
                y=p_sorted["ibi"],
                z=p_sorted["amp"],
                mode="lines+markers+text",
                name=str(bpat),
                text=[f"V{i + 1}" for i in range(len(p_sorted))],
                hovertext=labels,
                line=dict(color=col, width=5),
                marker=dict(size=7, color=col),
            )
        )

    amp_vals = pts_df["amp"].to_numpy(dtype=np.float64)
    pos_amp = amp_vals[amp_vals > 0]
    if log_amp and pos_amp.size > 0:
        z_lo = max(10.0, float(np.quantile(pos_amp, 0.01)) * 0.9)
        z_hi = max(z_lo * 2.0, float(np.quantile(pos_amp, 0.99)) * 1.1)
        zaxis_cfg: dict[str, Any] = dict(
            title="Peak-to-Peak (µV)",
            type="log",
            range=[float(np.log10(z_lo)), float(np.log10(z_hi))],
        )
    else:
        zaxis_cfg = dict(
            title="Peak-to-Peak (µV)",
            type="linear",
            range=_clinical_range(amp_vals, "Peak_to_Peak_uV"),
        )

    fig.update_layout(
        title=f"Directed Longitudinal Visit Trajectories (V1 → V2 → V3){' [Log Amp]' if log_amp else ''}",
        scene=dict(
            aspectmode="cube",
            xaxis=dict(title="Delta PLV", range=[1.0, 0.0]),
            yaxis=dict(title="IBI (s)", range=_clinical_range(pts_df["ibi"], "Rolling_Median_IBI_s")),
            zaxis=zaxis_cfg,
        ),
        margin=dict(l=0, r=0, b=0, t=45),
        height=540,
    )
    return fig, prog_df


@st.cache_data(show_spinner=False)
def build_canonical_template_figure(canonical_template: np.ndarray) -> go.Figure:
    """Build cached Tab 6 19-ch stacked Canonical Radermecker Template figure."""
    fig = go.Figure()
    times = np.linspace(-4.0, 4.0, canonical_template.shape[1])
    spacing = _render_stacked_eeg_traces(
        fig=fig,
        waves=canonical_template,
        times=times,
        ch_names=CHANNELS,
        gain=1.0,
        min_spacing=80.0,
        highlight_central=True,
        cal_at_bottom=False,
    )

    n_ch = len(CHANNELS)
    fig.update_layout(
        xaxis=dict(range=[float(times[0]), float(times[-1])], title="Time from Burst Peak (Seconds)"),
        yaxis=dict(
            range=[-n_ch * spacing, 2.3 * spacing],
            tickvals=[-i * spacing for i in range(n_ch)],
            ticktext=CHANNELS,
            title="10-20 Standard Channels",
        ),
        showlegend=False,
        height=660,
        margin=dict(l=60, r=25, t=30, b=65),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.add_vline(x=0.0, line_width=1, line_dash="dash", line_color="red", opacity=0.5)
    return fig


@st.cache_data(show_spinner=False)
def build_eigenburst_variance_figure(explained_variance: np.ndarray) -> go.Figure:
    """Build cached Eigenburst PCA explained variance bar chart."""
    vals = np.asarray(explained_variance, dtype=float).ravel()
    labels = [f"Eigenburst PC{i + 1}" for i in range(len(vals))]
    fig = go.Figure(
        data=go.Bar(
            x=labels,
            y=vals,
            text=[f"{v:.1f}%" for v in vals],
            textposition="auto",
            marker_color="#4B9cd3",
        )
    )
    fig.update_layout(
        title="Eigenburst PCA Explained Variance (%)",
        xaxis_title="Principal Component",
        yaxis=dict(range=[0.0, max(10.0, float(np.max(vals)) * 1.15) if vals.size > 0 else 100.0], title="Variance Explained (%)"),
        height=340,
        margin=dict(l=50, r=20, t=45, b=45),
    )
    return fig


@st.cache_data(show_spinner=False)
def compute_wpli_archetypes_cached(
    _store: WaveformStore | None,
    store_id: str,
    df: pd.DataFrame,
    grammar_archetypes: tuple[str, ...] = (),
    max_bursts: int = 48,
) -> dict[str, Any]:
    """Resolve cohort-exact Delta wPLI NMF archetype names (preferring persisted universal_sspe_grammar.npz)."""
    del store_id
    fallback_names = [f"Delta Connectivity (A{k + 1})" for k in range(4)]
    if grammar_archetypes and len(grammar_archetypes) >= 4:
        return {"archetype_names": list(grammar_archetypes[:4]), "converged": True, "source": "grammar_npz"}
    if _store is None or df.empty or "Burst_ID" not in df.columns:
        return {"archetype_names": fallback_names, "converged": False, "source": "fallback"}

    # Pick highest-confidence bursts evenly across clusters
    sampled_rows = []
    per_cluster = max(4, max_bursts // max(df["Morphology_Cluster"].nunique(), 1))
    for _, grp in df.groupby("Morphology_Cluster"):
        sampled_rows.append(grp.nlargest(per_cluster, "AI_Confidence"))
    sample_df = pd.concat(sampled_rows, ignore_index=True).head(max_bursts)

    waves_map: dict[str, np.ndarray] = {}
    for _, row in sample_df.iterrows():
        bid = str(row["Burst_ID"])
        pid = str(row["Patient_ID"])
        arr = _store.get_waveform(bid, patient_id=pid)
        if arr is not None:
            waves_map[bid] = arr

    if len(waves_map) < 4:
        return {"archetype_names": fallback_names, "converged": False}

    centered, valid_ids = extract_centered_waveforms(
        waves_map, list(waves_map.keys()), cz_idx=9, target_samples=2048
    )
    if len(valid_ids) < 4:
        return {"archetype_names": fallback_names, "converged": False}

    aligned = align_burst_polarities(centered, cz_idx=9)
    res = compute_delta_wpli_nmf(aligned, fs=256, n_components=4, channel_names=CHANNELS, seed=42)
    names = list(res.get("archetype_names") or fallback_names)
    while len(names) < 4:
        names.append(f"Delta Connectivity (A{len(names) + 1})")
    return {"archetype_names": names[:4], "converged": bool(res.get("converged", False))}


@st.cache_data(show_spinner=False)
def build_pac_entropy_figure(df: pd.DataFrame) -> go.Figure:
    if df.empty or "Sample_Entropy_Cz" not in df.columns:
        fig = go.Figure()
        fig.update_layout(title="Thalamocortical Loop Collapse (No Data)", height=440)
        return fig
    plot_df = df.copy()
    plot_df["_marker_sz"] = _scaled_marker_size(plot_df["Peak_to_Peak_uV"])
    use_pooled = (
        "PAC_Patient_Pooled_MI" in plot_df.columns
        and float(pd.to_numeric(plot_df["PAC_Patient_Pooled_MI"], errors="coerce").abs().max()) > 1e-9
    )
    pac_col = "PAC_Patient_Pooled_MI" if use_pooled else ("PAC_Modulation_Index" if "PAC_Modulation_Index" in plot_df.columns else None)
    if pac_col is None:
        fig = go.Figure()
        fig.update_layout(title="Thalamocortical Loop Collapse (No PAC Data)", height=440)
        return fig
    pac_label = "Patient-Pooled Tort PAC MI (Unbiased)" if use_pooled else "PAC Modulation Index"
    fig = px.scatter(
        plot_df,
        x="Sample_Entropy_Cz",
        y=pac_col,
        color="Morphology_Cluster",
        size="_marker_sz",
        size_max=14,
        hover_data=["Patient_ID", "PAC_Surrogate_Z", "Peak_to_Peak_uV"],
        title="Thalamocortical Loop Collapse",
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
    )
    _style_marker_traces(fig, opacity=0.75, line=dict(width=1, color="DarkSlateGrey"))
    q99_pac = float(np.quantile(plot_df[pac_col].dropna().to_numpy(dtype=float), 0.99)) if len(plot_df) > 0 else 0.01
    fig.update_layout(
        xaxis=dict(range=_clinical_range(plot_df["Sample_Entropy_Cz"], "Sample_Entropy_Cz"), title="Sample Entropy (Cz)"),
        yaxis=dict(range=[0.0, max(0.004, q99_pac * 1.18)], title=pac_label),
        height=440,
        margin=dict(l=55, r=20, t=50, b=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_pac_comodulogram_figure(grammar_extras: Mapping[str, Any]) -> go.Figure | None:
    """Build multi-frequency Tort PAC Comodulogram (Phase 1-6 Hz x Amp 8-28 Hz, Surrogate Z)."""
    if "pac_comodulogram_z" not in grammar_extras or "pac_phase_freqs" not in grammar_extras:
        return None
    z_mat = np.asarray(grammar_extras["pac_comodulogram_z"], dtype=np.float64)
    mi_mat = np.asarray(grammar_extras.get("pac_comodulogram_mi", np.zeros_like(z_mat)), dtype=np.float64)
    p_freqs = [f"{float(f):.1f}" for f in grammar_extras["pac_phase_freqs"]]
    a_freqs = [f"{float(f):.0f}" for f in grammar_extras["pac_amp_freqs"]]
    hover_txt = [
        [
            f"Phase={p_freqs[r]} Hz | Amp={a_freqs[c]} Hz<br>Surrogate Z={z_mat[r, c]:.2f}<br>Pooled MI={mi_mat[r, c]:.5f}"
            for c in range(len(a_freqs))
        ]
        for r in range(len(p_freqs))
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=a_freqs,
            y=p_freqs,
            text=hover_txt,
            hoverinfo="text",
            colorscale="Inferno",
            colorbar=dict(title="Surr Z"),
        )
    )
    fig.update_layout(
        title="Multi-Frequency Tort PAC Comodulogram (Pooled Cz, Surrogate Z)",
        xaxis_title="Amplitude Frequency (Hz)",
        yaxis_title="Phase Frequency (Hz)",
        height=390,
        margin=dict(l=55, r=20, t=50, b=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_aperiodic_psd_figure(grammar_extras: Mapping[str, Any]) -> go.Figure | None:
    """Build FOOOF-style log-log Cz PSD vs. Aperiodic 1/f Baseline (2-26 Hz)."""
    if "psd_freqs" not in grammar_extras or "psd_median_db" not in grammar_extras:
        return None
    f_arr = np.asarray(grammar_extras["psd_freqs"], dtype=np.float64)
    p_obs = np.asarray(grammar_extras["psd_median_db"], dtype=np.float64)
    p_ap = np.asarray(grammar_extras.get("psd_aperiodic_db", p_obs), dtype=np.float64)
    exp_val = float(np.asarray(grammar_extras.get("psd_aperiodic_exponent", 0.0)).ravel()[0])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=f_arr,
            y=p_obs,
            mode="lines",
            name="Cohort Median Cz PSD (dB)",
            line=dict(color="#38BDF8", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=f_arr,
            y=p_ap,
            mode="lines",
            name=f"Aperiodic 1/f Floor (χ = {exp_val:.2f})",
            line=dict(color="#F59E0B", width=2.0, dash="dash"),
        )
    )
    fig.add_vrect(
        x0=13.0,
        x1=26.0,
        fillcolor="rgba(250,204,21,0.10)",
        line_width=0,
        annotation_text="Beta Band (13–26 Hz)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"FOOOF-Style Aperiodic 1/f Spectral Decomposition (χ = {exp_val:.2f})",
        xaxis=dict(type="log", title="Frequency (Hz, log scale)"),
        yaxis=dict(title="Power Spectral Density (dB)"),
        height=390,
        margin=dict(l=55, r=20, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_eigenburst_scatter_figure(df: pd.DataFrame) -> go.Figure:
    if df.empty or "Eigenburst_PC1" not in df.columns or "Eigenburst_PC2" not in df.columns:
        fig = go.Figure()
        fig.update_layout(title="Eigenburst Decomposition (No Data)", height=440)
        return fig
    fig = px.scatter(
        df,
        x="Eigenburst_PC1",
        y="Eigenburst_PC2",
        color="Morphology_Cluster",
        hover_data=["Patient_ID"],
        title="Eigenburst Decomposition (Waveform Topology)",
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
    )
    _style_marker_traces(fig, opacity=0.75, line=dict(width=1, color="DarkSlateGrey"))
    fig.update_layout(
        xaxis=dict(range=_robust_bounds(df["Eigenburst_PC1"]), title="Eigenburst PC1"),
        yaxis=dict(range=_robust_bounds(df["Eigenburst_PC2"]), title="Eigenburst PC2"),
        height=440,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_delta_entropy_figure(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="Universal Burst Signature (No Data)", height=450)
        return fig
    fig = px.scatter(
        df,
        x="Relative_Delta_Ratio",
        y="Spectral_Entropy",
        color="Morphology_Cluster",
        marginal_x="violin",
        marginal_y="violin",
        title="Universal Burst Signature (Stage-Agnostic)",
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"Morphology_Cluster": list(CLUSTER_ORDER)},
    )
    _style_marker_traces(fig, opacity=0.65, line=dict(width=1, color="DarkSlateGrey"))
    fig.update_layout(
        xaxis=dict(range=_clinical_range(df["Relative_Delta_Ratio"], "Relative_Delta_Ratio"), title="Relative Delta Ratio"),
        yaxis=dict(range=_clinical_range(df["Spectral_Entropy"], "Spectral_Entropy"), title="Spectral Entropy"),
        height=450,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    return fig


@st.cache_data(show_spinner=False)
def build_correlation_heatmap_figure(
    df: pd.DataFrame,
    archetype_names: tuple[str, ...],
) -> go.Figure:
    use_pooled = (
        "PAC_Patient_Pooled_MI" in df.columns
        and float(pd.to_numeric(df["PAC_Patient_Pooled_MI"], errors="coerce").abs().max()) > 1e-9
    )
    base_cols = [
        "Peak_to_Peak_uV",
        "Rolling_Median_IBI_s",
        "Suppression_Ratio_SR",
        "CWT_Delta_PLV",
        "Periodicity_Index_PI",
        "Aperiodic_1f_Exponent",
        "PAC_Patient_Pooled_MI" if use_pooled else "PAC_Modulation_Index",
        "Sample_Entropy_Cz",
        "Template_Similarity",
        "Delta_Connectivity_A1",
    ]
    corr_features = [c for c in base_cols if c in df.columns]
    corr_matrix = df[corr_features].corr().fillna(0.0)
    a1_label = archetype_names[0] if archetype_names else "Delta Connectivity (A1)"
    labels = [
        a1_label if f == "Delta_Connectivity_A1" else f.replace("_", " ")
        for f in corr_features
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmin=-1.0,
            zmax=1.0,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            colorbar=dict(title="Pearson r"),
            hoverinfo="z",
        )
    )
    fig.update_layout(
        title="Cross-Cohort Biophysical Correlation Engine",
        xaxis=dict(tickangle=-35),
        height=500,
        margin=dict(l=120, r=20, t=50, b=95),
    )
    return fig


# ==============================================================================
# 3. HITL & Live EDF Helpers (Tabs 7 & 8)
# ==============================================================================
def convert_to_bipolar_banana(
    wave: np.ndarray,
    ch_names: Sequence[str] = CHANNELS,
) -> tuple[np.ndarray, list[str]]:
    """Compute 18-channel longitudinal bipolar double-banana derivations."""
    idx_map = {ch: i for i, ch in enumerate(ch_names)}
    rows = []
    labels = []
    for a, b in BIPOLAR_BANANA_PAIRS:
        if a in idx_map and b in idx_map:
            rows.append(wave[idx_map[a]] - wave[idx_map[b]])
            labels.append(f"{a}-{b}")
    if not rows:
        return wave, list(ch_names)
    return np.stack(rows, axis=0), labels


def build_hitl_eeg_figure(
    wave: np.ndarray,
    ch_names: Sequence[str],
    timestamp_s: float,
    gain: float,
    muted_channels: Sequence[str],
    onset_rel: float,
    duration_s: float,
    bipolar: bool = False,
    fs: int = 256,
) -> go.Figure:
    """Build interactive 19-ch (or bipolar banana) Plotly EEG montage for HITL review."""
    arr = np.asarray(wave, dtype=np.float32)
    arr = arr - np.median(arr, axis=1, keepdims=True)
    if bipolar:
        arr, display_names = convert_to_bipolar_banana(arr, ch_names)
    else:
        display_names = list(ch_names)

    muted_set = set(muted_channels)
    if bipolar:
        keep_idx = [
            i for i, name in enumerate(display_names)
            if name not in muted_set and not any(tok in muted_set for tok in name.split("-"))
        ]
    else:
        keep_idx = [i for i, name in enumerate(display_names) if name not in muted_set]
    if not keep_idx:
        keep_idx = list(range(len(display_names)))

    arr_sel = arr[keep_idx]
    names_vis = [display_names[i] for i in keep_idx]
    n_ch = len(names_vis)

    win_sec = float(arr_sel.shape[1]) / float(fs)
    t_start = max(0.0, float(timestamp_s) - win_sec / 2.0)
    times = np.linspace(t_start, t_start + win_sec, arr_sel.shape[1])

    fig = go.Figure()
    spacing = _render_stacked_eeg_traces(
        fig=fig,
        waves=arr_sel,
        times=times,
        ch_names=names_vis,
        gain=float(gain),
        min_spacing=80.0,
        highlight_central=False,
        line_color="#1f77b4",
        cal_at_bottom=False,
    )

    sel_x0 = t_start + float(onset_rel)
    sel_x1 = sel_x0 + float(duration_s)
    fig.add_vrect(
        x0=sel_x0,
        x1=sel_x1,
        fillcolor="rgba(46, 204, 113, 0.18)",
        line=dict(color="rgba(39, 174, 96, 0.85)", width=1.5),
    )

    fig.update_layout(
        title=f"HITL Montage ({'Bipolar Double-Banana' if bipolar else 'Referential 10-20'})",
        xaxis=dict(range=[float(times[0]), float(times[-1])], title="Recording Time (s)"),
        yaxis=dict(
            range=[-n_ch * spacing, 2.3 * spacing],
            tickvals=[-i * spacing for i in range(n_ch)],
            ticktext=names_vis,
            title="Channels",
        ),
        height=640,
        margin=dict(l=75, r=25, t=45, b=45),
    )
    return fig


def build_bids_events_tsv(
    patient_df: pd.DataFrame,
    decisions: Mapping[str, Mapping[str, Any]],
) -> str:
    """Build BIDS-compliant `*_events.tsv` text incorporating clinician HITL decisions."""
    rows: list[dict[str, Any]] = []
    for _, row in patient_df.sort_values("Timestamp_s").iterrows():
        bid = str(row["Burst_ID"])
        ts = float(row["Timestamp_s"])
        width = float(row.get("Burst_Width_sec", 1.5) or 1.5)
        dec = decisions.get(bid)
        if dec is not None:
            onset = float(dec["onset_abs"])
            duration = float(dec["duration_s"])
            trial_type = str(dec["label"])
            reviewed = "yes"
        else:
            duration = max(0.5, width)
            onset = max(0.0, ts - 0.5 * duration)
            trial_type = "SSPE"
            reviewed = "no"

        rows.append(
            {
                "onset": round(onset, 3),
                "duration": round(duration, 3),
                "trial_type": trial_type,
                "burst_id": bid,
                "ai_confidence": round(float(row.get("AI_Confidence", 0.0)), 4),
                "paz_warning": bool(row.get("PAZ_Warning", False)),
                "reviewed": reviewed,
            }
        )
    out_df = pd.DataFrame(rows).sort_values("onset")
    return out_df.to_csv(sep="\t", index=False)


def run_single_edf_inference(
    edf_path: str,
    threshold: float,
    montage: str,
    interpolate_bads: bool,
    engine: InferenceEngine,
    ckpt_meta: Mapping[str, Any],
    cohort_models: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Run full Wave 4 (14D/4-class) inference + differential verification on a single `.edf`."""
    sig_cfg = _signal_config_from_meta(ckpt_meta, montage_override=montage)
    inf_cfg = InferenceConfig(threshold=float(threshold))

    data_uv, meta = load_and_preprocess_edf(
        edf_path,
        cfg=sig_cfg,
        interpolate_bads=interpolate_bads,
        montage=montage,
    )
    empty_diff = verify_recording_sspe_differential([])
    if data_uv.shape[1] < sig_cfg.window_samples:
        return {
            "meta": meta,
            "df": pd.DataFrame(),
            "waves": {},
            "latents": np.empty((0, 64)),
            "differential": empty_diff,
            "ckpt_meta": dict(ckpt_meta),
            "backend": engine.backend_name,
        }

    survivor_starts = fast_block_max_sieve(
        data_uv,
        window_samples=sig_cfg.window_samples,
        step_samples=sig_cfg.step_samples,
        broken_uv=sig_cfg.broken_channel_uv,
        flat_std_uv=sig_cfg.flat_channel_std_uv,
    )
    if len(survivor_starts) == 0:
        return {
            "meta": meta,
            "df": pd.DataFrame(),
            "waves": {},
            "latents": np.empty((0, 64)),
            "differential": empty_diff,
            "ckpt_meta": dict(ckpt_meta),
            "backend": engine.backend_name,
        }

    cwt_summaries = precompute_recording_cwt_summaries(data_uv, cfg=sig_cfg)
    context_summaries = precompute_recording_context_features(
        data_uv,
        cfg=sig_cfg,
        emg_hf_rms_uv=meta.get("emg_hf_rms_uv"),
    )

    batch_size = int(inf_cfg.batch_size)
    candidates: list[dict[str, Any]] = []
    all_probs_chunks: list[np.ndarray] = []
    for k in range(0, len(survivor_starts), batch_size):
        chunk = survivor_starts[k : k + batch_size]
        batch = extract_window_features_batch(
            data_uv,
            chunk,
            cwt_summaries,
            cfg=sig_cfg,
            context_summaries=context_summaries,
        )
        if batch["norm_wins"].shape[0] == 0:
            continue
        preds = engine.predict_batch(batch["norm_wins"], batch["physics_14d"], tta=True)
        probs_mat = np.asarray(preds["probs"], dtype=np.float32)
        all_probs_chunks.append(probs_mat)
        probs = preds["sspe_prob"]
        latents = preds["latent"]
        n_cls = probs_mat.shape[1] if probs_mat.ndim == 2 else 1
        for idx in np.where(probs >= float(threshold))[0]:
            conf = float(probs[idx])
            candidates.append(
                {
                    "timestamp_start": float(chunk[idx]) / float(sig_cfg.fs),
                    "true_burst_time": float(batch["true_burst_time_sec"][idx]),
                    "conf": conf,
                    "p_sspe": float(probs_mat[idx, 0]),
                    "p_artifact": float(probs_mat[idx, 1]) if n_cls >= 2 else 0.0,
                    "p_background": float(probs_mat[idx, 2]) if n_cls >= 3 else 0.0,
                    "p_non_sspe": float(probs_mat[idx, 3]) if n_cls >= 4 else 0.0,
                    "latent": np.asarray(latents[idx], dtype=np.float32),
                    "raw_window": np.asarray(batch["raw_wins"][idx], dtype=np.float32),
                    "physics": np.asarray(batch["physics_14d"][idx], dtype=np.float32),
                    "p2p_uv": float(batch["burst_peak_to_peak_uv"][idx]),
                    "bsi": float(batch["bsi"][idx]),
                    "suppression": float(batch["suppression_ratio_sr"][idx]),
                    "bg_index": float(batch["background_index"][idx]),
                    "paz_warning": bool(inf_cfg.paz_low <= conf < inf_cfg.paz_high),
                }
            )

    all_window_probs = (
        np.concatenate(all_probs_chunks, axis=0) if all_probs_chunks else None
    )

    deduped = deduplicate_and_compute_ibi(
        candidates,
        refractory_sec=inf_cfg.nms_refractory_sec,
        stitch_sec=3.0,
    )
    if not deduped:
        diff_empty = verify_recording_sspe_differential(
            [],
            all_window_probs=all_window_probs,
            context_summaries=context_summaries,
        )
        if all_window_probs is not None and all_window_probs.shape[0] > 0:
            wm = np.mean(all_window_probs, axis=0)
            diff_empty["window_mean_p_sspe"] = float(wm[0]) if wm.size >= 1 else 0.0
            diff_empty["window_mean_p_artifact"] = float(wm[1]) if wm.size >= 2 else 0.0
            diff_empty["window_mean_p_background"] = float(wm[2]) if wm.size >= 3 else 0.0
            diff_empty["window_mean_p_non_sspe"] = float(wm[3]) if wm.size >= 4 else 0.0
            p_s, p_n, p_a, p_b = _extract_differential_posteriors(diff_empty)
            diff_empty["p_sspe"] = p_s
            diff_empty["p_non_sspe"] = p_n
            diff_empty["p_artifact"] = p_a
            diff_empty["p_background"] = p_b
        return {
            "meta": meta,
            "df": pd.DataFrame(),
            "waves": {},
            "latents": np.empty((0, 64)),
            "differential": diff_empty,
            "ckpt_meta": dict(ckpt_meta),
            "backend": engine.backend_name,
        }

    patient_id = str(meta.get("patient_id") or "UPLOADED_PATIENT")
    recording_id = str(meta.get("recording_id") or patient_id)
    visit_date = meta.get("visit_date")

    rows: list[dict[str, Any]] = []
    waves: dict[str, np.ndarray] = {}
    latents_list: list[np.ndarray] = []

    for cand in deduped:
        t_burst = float(cand["true_burst_time"])
        bid = f"{recording_id}_{t_burst:.3f}"
        phys = cand["physics"]
        waves[bid] = cand["raw_window"]
        latents_list.append(cand["latent"])
        rows.append(
            {
                "Burst_ID": bid,
                "Patient_ID": patient_id,
                "Recording_ID": recording_id,
                "Visit_Date": visit_date,
                "Timestamp_s": t_burst,
                "AI_Confidence": float(cand["conf"]),
                "P_SSPE": float(cand["p_sspe"]),
                "P_Artifact": float(cand["p_artifact"]),
                "P_Background": float(cand["p_background"]),
                "P_NonSSPE_Neuro": float(cand["p_non_sspe"]),
                "PAZ_Warning": bool(cand["paz_warning"]),
                "Peak_to_Peak_uV": float(cand["p2p_uv"]),
                "Scaled_Absolute_V": float(phys[0]),
                "Relative_Amplitude_SNR": float(phys[1]),
                "Inter_Burst_Interval_s": cand["ibi"],
                "Relative_Delta_Ratio": float(phys[2]),
                "Spectral_Entropy": float(phys[3]),
                "Burst_Width_sec": float(phys[4]),
                "Sharpness": float(phys[5]),
                "Bilateral_Synchrony_BSI": float(cand["bsi"]),
                "Suppression_Ratio_SR": float(cand["suppression"]),
                "Background_Index": float(cand["bg_index"]),
                "CWT_Delta_PLV": float(phys[6]),
                "CWT_Suppression_dB": float(phys[7]),
                "Spatial_Generality": float(phys[8]),
                "Electrode_Pop_Ratio": float(phys[9]),
                "Frontal_EOG_Ratio": float(phys[10]),
                "EMG_HF_Ratio": float(phys[11]),
                "Macro_Periodicity_4_16s": float(phys[12]),
                "Fast_Rhythmicity_05_35hz": float(phys[13]),
                "Fast_Rhythmicity_05_35Hz": float(phys[13]),
            }
        )

    pat_df = pd.DataFrame(rows)
    pat_df = add_temporal_staging_metrics(pat_df, cfg=StagingConfig())
    pat_df["Clinical_Jabbour_Stage"] = classify_jabbour_dataframe(pat_df)
    diff_res = verify_recording_sspe_differential(
        pat_df,
        waveforms_by_id=waves,
        all_window_probs=all_window_probs,
        context_summaries=context_summaries,
    )
    if all_window_probs is not None and all_window_probs.shape[0] > 0:
        wm = np.mean(all_window_probs, axis=0)
        diff_res["window_mean_p_sspe"] = float(wm[0]) if wm.size >= 1 else 0.0
        diff_res["window_mean_p_artifact"] = float(wm[1]) if wm.size >= 2 else 0.0
        diff_res["window_mean_p_background"] = float(wm[2]) if wm.size >= 3 else 0.0
        diff_res["window_mean_p_non_sspe"] = float(wm[3]) if wm.size >= 4 else 0.0
    if str(diff_res.get("verdict")) in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE"):
        diff_res["p_sspe"] = float(pat_df["P_SSPE"].mean())
        diff_res["p_non_sspe"] = float(pat_df["P_NonSSPE_Neuro"].mean())
        diff_res["p_artifact"] = float(pat_df["P_Artifact"].mean())
        diff_res["p_background"] = float(pat_df["P_Background"].mean())
    else:
        p_s, p_n, p_a, p_b = _extract_differential_posteriors(diff_res)
        diff_res["p_sspe"] = p_s
        diff_res["p_non_sspe"] = p_n
        diff_res["p_artifact"] = p_a
        diff_res["p_background"] = p_b
    pat_df["Recording_Differential_Verdict"] = str(diff_res["verdict"])
    pat_df["Recording_Stereotypy_R"] = float(diff_res["recording_stereotypy_r"])
    latent_mat = np.stack(latents_list, axis=0).astype(np.float32)

    # Optional projection onto fitted reference decay manifold (`cohort_models.joblib`)
    # Impute missing cross-patient columns with neutral cohort mean (z = 0) and keep mutations atomic.
    projected_with_models = False
    if (
        cohort_models is not None
        and len(pat_df) > 0
        and str(diff_res.get("verdict")) in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE")
    ):
        try:
            phys_cols = list(cohort_models["phys_cols"])
            log10_cols = set(cohort_models.get("log10_cols", []))
            p1_arr = np.asarray(cohort_models["p1"], dtype=np.float64)
            p99_arr = np.asarray(cohort_models["p99_5"], dtype=np.float64)
            p_mean = np.asarray(cohort_models["phys_mean"], dtype=np.float64)
            p_std = np.where(np.asarray(cohort_models["phys_std"], dtype=np.float64) > 1e-9, cohort_models["phys_std"], 1.0)

            phys_scaled = np.zeros((len(pat_df), len(phys_cols)), dtype=np.float64)
            for c_i, c in enumerate(phys_cols):
                if c in pat_df.columns:
                    col_vals = pd.to_numeric(pat_df[c], errors="coerce").to_numpy(dtype=np.float64, copy=True)
                    nan_mask = ~np.isfinite(col_vals)
                    if c in log10_cols:
                        col_vals = np.log10(np.maximum(np.where(nan_mask, 1.0, col_vals), 1e-3))
                    clipped = np.clip(col_vals, p1_arr[c_i], p99_arr[c_i])
                    z_col = (clipped - p_mean[c_i]) / p_std[c_i]
                    z_col[nan_mask] = 0.0
                    phys_scaled[:, c_i] = z_col
                else:
                    # Missing cross-patient feature -> neutral cohort mean (z = 0.0)
                    phys_scaled[:, c_i] = 0.0

            lat_comp = cohort_models["pca_latent"].transform(latent_mat)
            fused = np.hstack((lat_comp, phys_scaled * cohort_models["staging_weights"])).astype(
                np.float64
            )
            raw_lbls = cohort_models["gmm"].predict(fused)
            rank_map = cohort_models["rank_map"]
            c_order = cohort_models.get("cluster_order", list(CLUSTER_ORDER))
            ord_ranks = [int(rank_map.get(int(r), 1)) for r in raw_lbls]
            morph_clusters = [c_order[min(r, len(c_order) - 1)] for r in ord_ranks]

            if cohort_models.get("hmm") is not None:
                _, hmm_states = cohort_models["hmm"].decode(fused, algorithm="viterbi")
                hmm_ranks = [int(r) for r in hmm_states]
                hmm_clusters = [c_order[min(int(r), len(c_order) - 1)] for r in hmm_ranks]
            else:
                hmm_ranks = None
                hmm_clusters = list(morph_clusters)

            # Commit GMM/HMM assignments atomically
            pat_df["Ordinal_Rank"] = ord_ranks
            pat_df["Morphology_Cluster"] = morph_clusters
            if hmm_ranks is not None:
                pat_df["HMM_Ordinal_Rank"] = hmm_ranks
            pat_df["HMM_Morphology_Cluster"] = hmm_clusters
            projected_with_models = True

            # PaCMAP transform requires cached training basis; guard separately so GMM/HMM stay intact
            pac_model = cohort_models.get("pacmap_model")
            pac_basis = cohort_models.get("pacmap_basis")
            if pac_model is not None and hasattr(pac_model, "transform") and pac_basis is not None:
                try:
                    lat2d = pac_model.transform(fused, basis=pac_basis)
                    pat_df["Latent_X"] = lat2d[:, 0]
                    pat_df["Latent_Y"] = lat2d[:, 1]
                except Exception:
                    pass
        except Exception:
            projected_with_models = False

    if "Morphology_Cluster" not in pat_df.columns:
        stage_to_cluster = {
            "Stage I (Early)": CLUSTER_ORDER[0],
            "Stage II (Classic)": CLUSTER_ORDER[0],
            "Stage III (Severe)": CLUSTER_ORDER[1],
            "Stage IV (Terminal)": CLUSTER_ORDER[2],
        }
        pat_df["Morphology_Cluster"] = (
            pat_df["Clinical_Jabbour_Stage"].map(stage_to_cluster).fillna(CLUSTER_ORDER[1])
        )
        pat_df["HMM_Morphology_Cluster"] = pat_df["Morphology_Cluster"]

    return {
        "meta": meta,
        "df": pat_df,
        "waves": waves,
        "latents": latent_mat,
        "projected_with_models": projected_with_models,
        "differential": diff_res,
        "ckpt_meta": dict(ckpt_meta),
        "backend": engine.backend_name,
    }


# ==============================================================================
# 4. Interactive Fragments (Isolated Reruns for Sliders & HITL Controls)
# ==============================================================================
@st.fragment
def render_fhn_fragment(target_patient: str, erp_cz: np.ndarray) -> None:
    """Isolated Tab 2 FitzHugh-Nagumo ODE controls and Auto-Fit button."""
    st.subheader("Neural Mass Fit (FitzHugh-Nagumo ODE)")
    wei_key = f"fhn_wei_{target_patient}"
    shift_key = f"fhn_shift_{target_patient}"
    scale_key = f"fhn_scale_{target_patient}"

    if wei_key not in st.session_state:
        st.session_state[wei_key] = 1.20
    if shift_key not in st.session_state:
        st.session_state[shift_key] = 0.0
    if scale_key not in st.session_state:
        st.session_state[scale_key] = 1.00

    def _on_auto_fit() -> None:
        res = run_fhn_simulation(erp_cz, fs=256, auto_fit=True)
        st.session_state[wei_key] = float(np.clip(res["w_ei"], 0.1, 5.0))
        st.session_state[scale_key] = float(np.clip(res["time_scale"], 0.2, 6.0))
        st.session_state[shift_key] = 0.0

    btn_col, stat_col = st.columns([1, 2])
    with btn_col:
        st.button(
            "Auto-Fit FHN",
            key=f"btn_autofit_{target_patient}",
            on_click=_on_auto_fit,
            type="primary",
        )

    col_sl1, col_sl2, col_sl3 = st.columns(3)
    with col_sl1:
        w_ei_val = st.slider(
            "Inhibitory Coupling (w_ei)",
            min_value=0.10,
            max_value=5.00,
            step=0.05,
            key=wei_key,
        )
    with col_sl2:
        time_shift = st.slider(
            "Drive Shift (s)",
            min_value=-2.0,
            max_value=2.0,
            step=0.025,
            key=shift_key,
        )
    with col_sl3:
        time_scale_val = st.slider(
            "Time Scale",
            min_value=0.20,
            max_value=6.00,
            step=0.05,
            key=scale_key,
        )

    fhn_res = run_fhn_simulation(
        erp_cz,
        fs=256,
        w_ei=w_ei_val,
        time_scale=time_scale_val,
        time_shift=time_shift,
        auto_fit=False,
    )
    with stat_col:
        m1, m2, m3 = st.columns(3)
        m1.metric("Goodness of Fit (R²)", f"{fhn_res['r2']:.3f}")
        m2.metric("RMSE (µV)", f"{fhn_res['rmse']:.1f}")
        m3.metric("Dipole Polarity", "+" if fhn_res["polarity"] > 0 else "-")

    fig_fhn = build_fhn_overlay_figure(erp_cz, fhn_res)
    st.plotly_chart(fig_fhn, width="stretch")
    st.caption(
        "Smooth Gaussian cortical drive integrated via RK45 (`solve_ivp`). "
        "Use Auto-Fit FHN to optimize inhibitory recovery and temporal compression."
    )


@st.fragment
def render_tab3_topo_and_connectivity_fragment(
    target_patient: str,
    erp_window: np.ndarray,
    aligned_waves: np.ndarray,
) -> None:
    """Isolated Tab 3 montage display selector, 3D scalp topomap, and connectivity network."""
    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.3, 1.0])
    with ctrl1:
        montage_choice = st.selectbox(
            "Spatial Montage Display Context",
            ["Original", "Average Reference", "Surface Laplacian (CSD)"],
            key=f"t3_montage_{target_patient}",
        )
    with ctrl2:
        conn_method = st.radio(
            "Connectivity Metric",
            ["Zero-Lag Correlation", "Delta wPLI (Volume-Conduction-Immune)"],
            horizontal=True,
            key=f"t3_method_{target_patient}",
        )
    with ctrl3:
        default_thresh = 0.85 if conn_method == "Zero-Lag Correlation" else 0.45
        thresh = st.slider(
            "Edge Threshold",
            min_value=0.10,
            max_value=0.99,
            value=default_thresh,
            step=0.01,
            key=f"t3_thresh_{target_patient}_{conn_method}",
        )

    erp_disp = apply_spatial_montage(erp_window, montage_choice, fs=256)
    waves_disp = (
        apply_spatial_montage(aligned_waves, montage_choice, fs=256)
        if aligned_waves.shape[0] > 0
        else aligned_waves
    )

    col5, col6 = st.columns(2)
    with col5:
        st.subheader("3D Topological Source Map")
        fig6 = build_3d_topomap_figure(erp_disp, waves_disp, montage_label=montage_choice)
        st.plotly_chart(fig6, width="stretch")

    with col6:
        st.subheader("Cortical Connectivity Network")
        conn_mat, dead_channels = compute_connectivity_matrix(
            erp_disp, waves_disp, method=conn_method, fs=256
        )
        fig7 = build_connectivity_network_figure(conn_mat, thresh=thresh, method_label=conn_method)
        st.plotly_chart(fig7, width="stretch")
        if dead_channels:
            st.caption(
                f"Dead/flat channels zeroed (std < 1e-6): {', '.join(dead_channels)}"
            )

    with st.expander("19×19 Connectivity Matrix Heatmap", expanded=False):
        fig_mat = build_connectivity_heatmap_figure(conn_mat, method_label=conn_method)
        st.plotly_chart(fig_mat, width="stretch")


@st.fragment
def render_hitl_inspector_fragment(
    target_patient: str,
    patient_data: pd.DataFrame,
    store: WaveformStore | None,
) -> None:
    """Interactive HITL burst inspector & BIDS `*_events.tsv` exporter."""
    if patient_data.empty:
        st.info("No bursts available for the selected patient.")
        return

    if "hitl_decisions" not in st.session_state:
        st.session_state["hitl_decisions"] = {}
    pat_decisions: dict[str, dict[str, Any]] = st.session_state["hitl_decisions"].setdefault(
        target_patient, {}
    )

    # Prioritize PAZ_Warning == True bursts first, then AI_Confidence ascending (most ambiguous)
    ordered_df = patient_data.sort_values(
        by=["PAZ_Warning", "AI_Confidence", "Timestamp_s"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    burst_ids = ordered_df["Burst_ID"].astype(str).tolist()
    selected_from_tab1 = st.session_state.get("selected_burst_id")
    default_idx = 0
    if selected_from_tab1 in burst_ids:
        default_idx = burst_ids.index(selected_from_tab1)

    def _fmt_burst(bid: str) -> str:
        row = ordered_df.loc[ordered_df["Burst_ID"] == bid].iloc[0]
        paz_tag = "⚠️ PAZ" if bool(row["PAZ_Warning"]) else "OK"
        dec_tag = f" [{pat_decisions[bid]['label']}]" if bid in pat_decisions else ""
        return (
            f"{bid} | t={float(row['Timestamp_s']):.2f}s | "
            f"Conf={float(row['AI_Confidence']) * 100:.1f}% | {paz_tag}{dec_tag}"
        )

    c_sel, c_gain, c_bip = st.columns([2.2, 1.0, 0.9])
    with c_sel:
        selected_bid = st.selectbox(
            "Select Burst to Inspect (PAZ Warnings Prioritized)",
            options=burst_ids,
            index=default_idx,
            format_func=_fmt_burst,
            key=f"hitl_burst_{target_patient}",
        )
    with c_gain:
        gain = st.slider(
            "Montage Gain (×)",
            min_value=0.2,
            max_value=5.0,
            value=1.0,
            step=0.1,
            key=f"hitl_gain_{target_patient}",
        )
    with c_bip:
        bipolar_mode = st.toggle(
            "Bipolar Banana Montage",
            value=False,
            key=f"hitl_bipolar_{target_patient}",
        )

    muted_channels = st.multiselect(
        "Mute Channels (Noisy / Artifactual)",
        options=CHANNELS,
        default=[],
        key=f"hitl_mute_{target_patient}",
    )

    sel_row = ordered_df.loc[ordered_df["Burst_ID"] == selected_bid].iloc[0]
    ts_s = float(sel_row["Timestamp_s"])
    win_start_abs = max(0.0, ts_s - 4.0)

    store_id = store.path if store is not None else "none"
    wave = load_single_burst_waveform(store, store_id, selected_bid, target_patient)

    if wave is None:
        st.warning(f"Waveform `{selected_bid}` not found in waveform store.")
        return

    c_on, c_dur = st.columns(2)
    with c_on:
        onset_rel = st.slider(
            "Trim Event Onset in 8s Window (s)",
            min_value=0.0,
            max_value=7.5,
            value=3.5,
            step=0.05,
            key=f"hitl_onset_{selected_bid}",
        )
    with c_dur:
        max_dur = max(0.30, min(4.0, round(8.0 - float(onset_rel), 2)))
        dur_key = f"hitl_dur_{selected_bid}"
        if dur_key in st.session_state and float(st.session_state[dur_key]) > max_dur:
            st.session_state[dur_key] = max_dur
        duration_s = st.slider(
            "Trim Event Duration (s)",
            min_value=0.25,
            max_value=max_dur,
            value=min(2.0, max_dur),
            step=0.05,
            key=dur_key,
        )

    fig_hitl = build_hitl_eeg_figure(
        wave,
        CHANNELS,
        timestamp_s=ts_s,
        gain=gain,
        muted_channels=muted_channels,
        onset_rel=onset_rel,
        duration_s=duration_s,
        bipolar=bipolar_mode,
        fs=256,
    )
    st.plotly_chart(fig_hitl, width="stretch")

    # Clinician decision buttons
    b1, b2, b3, b4, b5 = st.columns(5)
    onset_abs = win_start_abs + float(onset_rel)
    if b1.button("Approve (SSPE)", key=f"act_sspe_{selected_bid}", type="primary"):
        pat_decisions[selected_bid] = {
            "label": "SSPE",
            "onset_abs": onset_abs,
            "duration_s": float(duration_s),
        }
        st.rerun(scope="fragment")
    if b2.button("Re-label: NON_SSPE_NEURO", key=f"act_nonsspe_{selected_bid}"):
        pat_decisions[selected_bid] = {
            "label": "NON_SSPE_NEURO",
            "onset_abs": onset_abs,
            "duration_s": float(duration_s),
        }
        st.rerun(scope="fragment")
    if b3.button("Re-label: ELECT. ARTIFACT", key=f"act_art_{selected_bid}"):
        pat_decisions[selected_bid] = {
            "label": "ELECT. ARTIFACT",
            "onset_abs": onset_abs,
            "duration_s": float(duration_s),
        }
        st.rerun(scope="fragment")
    if b4.button("Re-label: BACKGROUND", key=f"act_bg_{selected_bid}"):
        pat_decisions[selected_bid] = {
            "label": "BACKGROUND",
            "onset_abs": onset_abs,
            "duration_s": float(duration_s),
        }
        st.rerun(scope="fragment")
    if b5.button("Clear Label", key=f"act_clr_{selected_bid}"):
        pat_decisions.pop(selected_bid, None)
        st.rerun(scope="fragment")

    n_rev = len(pat_decisions)
    n_paz = int(ordered_df["PAZ_Warning"].sum())
    st.caption(
        f"Reviewed {n_rev}/{len(ordered_df)} bursts for {target_patient} "
        f"({n_paz} PAZ warnings flagged)."
    )

    tsv_text = build_bids_events_tsv(ordered_df, pat_decisions)
    st.download_button(
        label=f"Download BIDS {target_patient}_events.tsv",
        data=tsv_text.encode("utf-8"),
        file_name=f"{target_patient}_events.tsv",
        mime="text/tab-separated-values",
        key=f"dl_bids_{target_patient}",
    )


# ==============================================================================
# 5. Main Streamlit Application
# ==============================================================================
def main() -> None:
    st.set_page_config(
        page_title="SSPE Computational Neurology",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🧠 SSPE Diagnostics & Biophysical Sub-Typing")
    st.markdown(
        "Automated clinical dashboard integrating Multi-Scale CNN + FiLM-Gated Transformer AI clustering, "
        "explainable neuroimaging, and raw-EEG biophysical analysis."
    )

    try:
        df = load_data()
    except FileNotFoundError:
        st.warning(
            "⚠️ `sspe_cohort_analysis.csv` not found. Cohort tabs (1–7) require running `compneuro.py` first; "
            "**Tab 8 (Live .EDF Inference)** remains fully operational below."
        )
        df = pd.DataFrame(
            columns=[
                "Burst_ID", "Patient_ID", "Timestamp_s", "AI_Confidence", "Peak_to_Peak_uV",
                "Rolling_Median_IBI_s", "Inter_Burst_Interval_s", "IBI_Periodicity_CoV",
                "Periodicity_Index_PI", "Suppression_Ratio_SR", "Background_Index",
                "Bilateral_Synchrony_BSI", "CWT_Delta_PLV", "CWT_Suppression_dB",
                "PAC_Modulation_Index", "PAC_Patient_Pooled_MI", "Sample_Entropy_Cz",
                "Aperiodic_1f_Exponent", "PAZ_Warning", "Morphology_Cluster",
                "HMM_Morphology_Cluster", "HMM_Smoothed_Stage", "Clinical_Jabbour_Stage",
                "Latent_X", "Latent_Y",
            ]
        )

    has_cohort = not df.empty
    df_ibi = df[df["Rolling_Median_IBI_s"].notna() & (df["Rolling_Median_IBI_s"] > 0)] if has_cohort else df.iloc[0:0].copy()
    store = get_waveform_store()
    store_id = store.path if store is not None else "none"
    canonical_template, _, explained_variance = load_grammar()

    # --------------------------------------------------------------------------
    # Sidebar: Surgeon's Console
    # --------------------------------------------------------------------------
    st.sidebar.header("Clinical Controls")
    patient_list = sorted(df["Patient_ID"].unique()) if has_cohort else []

    if patient_list:
        if "target_patient_box" not in st.session_state:
            st.session_state["target_patient_box"] = patient_list[0]
        elif st.session_state["target_patient_box"] not in patient_list:
            st.session_state["target_patient_box"] = patient_list[0]

        # Sync from Tab 1 interactive Plotly selection if requested
        if st.session_state.get("pending_patient_jump") in patient_list:
            st.session_state["target_patient_box"] = st.session_state.pop("pending_patient_jump")

        target_patient = st.sidebar.selectbox(
            "Select Patient for Deep Analysis",
            patient_list,
            key="target_patient_box",
        )
    else:
        target_patient = "NO_COHORT_LOADED"
        st.sidebar.info("No cohort CSV loaded — use **Tab 8: Live .EDF Inference**.")

    burst_count = st.sidebar.slider(
        "Bursts to Average (ERP Extraction)",
        min_value=1,
        max_value=20,
        value=5,
        help="Averaging polarity-aligned bursts washes out background noise, revealing the true cortical dipole.",
    )

    patient_data = df[df["Patient_ID"] == target_patient].copy() if has_cohort else df.iloc[0:0].copy()
    dominant_cluster = (
        str(patient_data["Morphology_Cluster"].mode().iloc[0])
        if len(patient_data) > 0
        else "Unknown"
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader(f"Patient Status: {target_patient}")
    st.sidebar.info(f"**Dominant Pathology:**\n\n{dominant_cluster}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Cohort Distribution (GMM)")
    if has_cohort:
        dist = df["Morphology_Cluster"].value_counts(normalize=True) * 100.0
        for cluster_name in CLUSTER_ORDER:
            if cluster_name in dist.index:
                st.sidebar.text(f"{cluster_name}: {dist[cluster_name]:.1f}%")
    st.sidebar.markdown("---")

    st.sidebar.metric("Analyzed Bursts", len(patient_data))
    med_vol = float(patient_data["Peak_to_Peak_uV"].median()) if len(patient_data) > 0 else 0.0
    st.sidebar.metric("Median Voltage", f"{med_vol:.1f} µV")

    col_sb1, col_sb2 = st.sidebar.columns(2)
    med_sr = float(patient_data["Suppression_Ratio_SR"].median()) if len(patient_data) > 0 else 0.0
    med_bsi = float(patient_data["Bilateral_Synchrony_BSI"].median()) if len(patient_data) > 0 else 0.0
    col_sb1.metric("Median SR", f"{med_sr:.1f}%", help="Suppression Ratio (Burnout Marker)")
    col_sb2.metric("Median BSI", f"{med_bsi:.2f}", help="Double-Banana Bilateral Synchrony Index")

    col_sb3, col_sb4 = st.sidebar.columns(2)
    med_plv = float(patient_data["CWT_Delta_PLV"].median()) if len(patient_data) > 0 else 0.0
    med_drop = float(patient_data["CWT_Suppression_dB"].median()) if len(patient_data) > 0 else 0.0
    col_sb3.metric("Delta PLV", f"{med_plv:.3f}", help="Hemispheric Phase-Locking Value")
    col_sb4.metric("CWT Drop", f"{med_drop:.1f} dB", help="Post-Burst ERSP Suppression Drop")

    col_sb5, col_sb6 = st.sidebar.columns(2)
    use_sb_pooled_pac = (
        len(patient_data) > 0
        and "PAC_Patient_Pooled_MI" in patient_data.columns
        and float(pd.to_numeric(patient_data["PAC_Patient_Pooled_MI"], errors="coerce").abs().max()) > 1e-9
    )
    med_pac = (
        float(patient_data["PAC_Patient_Pooled_MI"].median())
        if use_sb_pooled_pac
        else (float(patient_data["PAC_Modulation_Index"].median()) if len(patient_data) > 0 else 0.0)
    )
    med_se = float(patient_data["Sample_Entropy_Cz"].median()) if len(patient_data) > 0 else 0.0
    col_sb5.metric(
        "Pooled PAC MI" if use_sb_pooled_pac else "PAC Mod Index",
        f"{med_pac:.4f}" if use_sb_pooled_pac else f"{med_pac:.3f}",
        help="Unbiased Patient-Pooled Tort Delta-Beta PAC MI",
    )
    if (
        len(patient_data) > 0
        and "Aperiodic_1f_Exponent" in patient_data.columns
        and float(pd.to_numeric(patient_data["Aperiodic_1f_Exponent"], errors="coerce").abs().max()) > 1e-9
    ):
        med_1f = float(patient_data["Aperiodic_1f_Exponent"].median())
        col_sb6.metric("1/f Exponent (χ)", f"{med_1f:.2f}", help="FOOOF Aperiodic Spectral Slope (Flattens in Severe SSPE)")
    else:
        col_sb6.metric("Sample Entropy", f"{med_se:.2f}", help="Nonlinear Complexity")

    paz_count = int(patient_data["PAZ_Warning"].sum()) if len(patient_data) > 0 else 0
    if paz_count > 0:
        st.sidebar.warning(
            f"⚠️ **{paz_count} PAZ Warnings!**\n"
            "AI detected ambiguous bursts requiring neurologist inspection (see Tab 7)."
        )

    # Lazy top-K ERP extraction (no np.roll, polarity-aligned)
    top_bursts = patient_data.nlargest(burst_count, "AI_Confidence") if len(patient_data) > 0 else patient_data
    top_ids = tuple(top_bursts["Burst_ID"].astype(str).tolist()) if len(top_bursts) > 0 else ()
    erp_window, aligned_waves, _ = load_patient_erp_and_waves(
        store, store_id, target_patient, top_ids
    )
    if has_cohort and store is None:
        st.warning("⚠️ Neither `waveforms/` shards nor `burst_waveforms.npz` was found.")

    # --------------------------------------------------------------------------
    # 8-Tab Layout (M6 Pillar E)
    # --------------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
        [
            "📊 Cohort Overview & Stats",
            "⚡ Burst Dynamics, FHN & XAI",
            "🧠 3D Source & Connectivity",
            "🏥 Staging, HMM & Report",
            "🔬 Decay Manifold & Longitudinal",
            "🧬 Universal Viral Archetype",
            "🩺 HITL Burst Inspector",
            "📤 Live .EDF Inference",
        ]
    )

    # ==========================================================================
    # TAB 1: COHORT OVERVIEW & PUBLICATION STATS
    # ==========================================================================
    with tab1:
        st.markdown("### Tier 1 – 3: Macro-Level Deep Learning Discovery")
        col1, col2 = st.columns(2)

        with col1:
            fig3 = build_pacmap_figure(df)
            sel_event = st.plotly_chart(
                fig3,
                width="stretch",
                key="pacmap_cohort_select",
                on_select="rerun",
            )
            pts = (
                sel_event.get("selection", {}).get("points", [])
                if isinstance(sel_event, Mapping)
                else []
            )
            if pts:
                cdata = pts[0].get("customdata") or []
                if len(cdata) >= 2:
                    sel_bid, sel_pid = str(cdata[0]), str(cdata[1])
                    st.session_state["selected_burst_id"] = sel_bid
                    st.session_state["selected_patient_id"] = sel_pid
                    st.info(
                        f"Selected Burst: **{sel_bid}** (Patient **{sel_pid}**) — "
                        "Inspect in Tab 2 (XAI) or Tab 7 (HITL)."
                    )
                    if sel_pid != target_patient and sel_pid in patient_list:
                        if st.button(f"Switch Sidebar Patient to {sel_pid}", key="btn_jump_pat"):
                            st.session_state["pending_patient_jump"] = sel_pid
                            st.rerun()

        with col2:
            prog_mode = st.selectbox(
                "IBI Trajectory View",
                [
                    "Selected Patient + Cohort IQR",
                    "Cohort IQR by Jabbour Stage",
                    "Compare Patients",
                ],
                key="tab1_ibi_prog_mode",
            )
            cmp_pids: tuple[str, ...] = ()
            if prog_mode == "Compare Patients":
                default_cmp = [target_patient] + [p for p in patient_list if p != target_patient][:4]
                picked = st.multiselect(
                    "Select up to 8 Patients to Compare",
                    options=patient_list,
                    default=default_cmp,
                    max_selections=8,
                    key="tab1_ibi_cmp_patients",
                )
                cmp_pids = tuple(picked)
            fig1 = build_progression_figure(
                df_ibi,
                target_patient=target_patient,
                compare_patients=cmp_pids,
                view_mode=prog_mode,
            )
            st.plotly_chart(fig1, width="stretch")

        st.markdown("### Classical ML Validations (SLDA Extension Features)")
        t1_log_amp = st.toggle(
            "Log-Scale Amplitude (µV) for Bubble Sizing",
            value=False,
            key="t1_log_amp",
        )
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.plotly_chart(build_bsi_sr_figure(df, log_amp=t1_log_amp), width="stretch")
        with col_c2:
            st.plotly_chart(build_paz_histogram_figure(df), width="stretch")

        st.markdown("### Deep CWT Wavelet Biomarkers (Phase & Suppression)")
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.plotly_chart(build_cwt_scatter_figure(df, log_amp=t1_log_amp), width="stretch")
        with col_w2:
            st.plotly_chart(build_plv_boxplot_figure(df), width="stretch")

        # Publication Statistical Suite
        with st.expander("📐 Patient-Level Statistical Suite & Publication Export", expanded=False):
            group_col = st.selectbox(
                "Grouping Factor",
                ["Morphology_Cluster", "Clinical_Jabbour_Stage"],
                key="stats_group_col",
            )
            stat_bundle = compute_cohort_stats_cached(df, group_col=group_col)
            stats_res = stat_bundle["stats_res"]
            st.caption(
                f"Anti-pseudoreplication patient-level inference: **N = {stats_res['n_patients']}** unique patients "
                "(Kruskal-Wallis omnibus + Mann-Whitney U pairwise with Benjamini-Hochberg FDR q-values & Cliff's δ)."
            )

            s_tab1, s_tab2, s_tab3 = st.tabs(
                ["Omnibus (Kruskal-Wallis)", "Pairwise (Cliff's δ)", "LaTeX Table 1 & Figure Export"]
            )
            with s_tab1:
                st.dataframe(stats_res["omnibus"], hide_index=True, width="stretch")
            with s_tab2:
                st.dataframe(stats_res["pairwise"], hide_index=True, width="stretch")
            with s_tab3:
                latex_str = stat_bundle["latex_table"]
                st.code(latex_str, language="latex")
                st.download_button(
                    "Download LaTeX Table 1 (.tex)",
                    data=latex_str.encode("utf-8"),
                    file_name="table1_sspe_cohort.tex",
                    mime="text/plain",
                )
                st.markdown("#### Export Cohort Figure")
                export_choice = st.selectbox(
                    "Select Figure to Export",
                    [
                        "PaCMAP Manifold",
                        "Disease Progression (IBI)",
                        "Burnout vs Synchrony (SR vs BSI)",
                        "CWT PLV vs Suppression",
                        "White Matter PLV Boxplot",
                    ],
                    key="tab1_fig_export_choice",
                )
                fig_map = {
                    "PaCMAP Manifold": fig3,
                    "Disease Progression (IBI)": fig1,
                    "Burnout vs Synchrony (SR vs BSI)": build_bsi_sr_figure(df, log_amp=t1_log_amp),
                    "CWT PLV vs Suppression": build_cwt_scatter_figure(df, log_amp=t1_log_amp),
                    "White Matter PLV Boxplot": build_plv_boxplot_figure(df),
                }
                chosen_fig = fig_map[export_choice]
                exp_c1, exp_c2 = st.columns(2)
                with exp_c1:
                    if st.button("Prepare Interactive HTML", key="btn_prep_tab1_html"):
                        st.session_state["tab1_export_html"] = (
                            export_choice,
                            chosen_fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8"),
                        )
                    cached_html = st.session_state.get("tab1_export_html")
                    if cached_html and cached_html[0] == export_choice:
                        st.download_button(
                            "Download Interactive HTML",
                            data=cached_html[1],
                            file_name=f"{export_choice.lower().replace(' ', '_')}.html",
                            mime="text/html",
                        )
                with exp_c2:
                    if st.button("Prepare Vector SVG (Kaleido)", key="btn_prep_tab1_svg"):
                        try:
                            st.session_state["tab1_export_svg"] = (
                                export_choice,
                                chosen_fig.to_image(format="svg"),
                            )
                        except Exception:
                            st.session_state["tab1_export_svg"] = None
                            st.caption("Vector SVG export requires `kaleido` (use HTML export or Plotly camera icon).")
                    cached_svg = st.session_state.get("tab1_export_svg")
                    if cached_svg and cached_svg[0] == export_choice:
                        st.download_button(
                            "Download Vector SVG",
                            data=cached_svg[1],
                            file_name=f"{export_choice.lower().replace(' ', '_')}.svg",
                            mime="image/svg+xml",
                        )

    # ==========================================================================
    # TAB 2: BURST DYNAMICS, ERSP, FHN & XAI EXPLAINABILITY
    # ==========================================================================
    with tab2:
        st.markdown(f"### Target: {target_patient} (Real Computed Dynamics & XAI)")
        if erp_window is None:
            st.error("Cannot load raw waveforms for this patient.")
        else:
            col3, col4 = st.columns(2)
            with col3:
                st.subheader("Real Event-Related Spectral Perturbation (Cz)")
                fig4 = compute_ersp_figure(erp_window[9], fs=256)
                st.plotly_chart(fig4, width="stretch")
                st.caption(
                    "Morlet CWT ERSP (`n_cycles = clip(freqs/2, 3, None)`). "
                    "Red = Massive Synchronization. Blue = Post-Burst Cortical Suppression."
                )

            with col4:
                render_fhn_fragment(target_patient, erp_window[9])

            st.markdown("---")
            st.subheader("Explainable AI (Transformer Attention Rollout & FiLM Gating)")
            xai_model, _ = load_xai_model_cached()
            if xai_model is None:
                st.warning(f"No checkpoint found ({', '.join(WEIGHTS_FALLBACK_ORDER)}); XAI panel unavailable.")
            elif patient_data.empty:
                st.info("No bursts available for XAI analysis.")
            else:
                xai_candidates = patient_data.sort_values("AI_Confidence", ascending=False)
                xai_bids = xai_candidates["Burst_ID"].astype(str).tolist()
                sel_from_t1 = st.session_state.get("selected_burst_id")
                xai_def_idx = xai_bids.index(sel_from_t1) if sel_from_t1 in xai_bids else 0

                xai_bid = st.selectbox(
                    "Select Burst for XAI Saliency Inspection",
                    options=xai_bids,
                    index=xai_def_idx,
                    key=f"xai_bid_{target_patient}",
                )
                raw_burst = load_single_burst_waveform(store, store_id, xai_bid, target_patient)
                if raw_burst is None:
                    st.warning(f"Could not load raw waveform for `{xai_bid}`.")
                else:
                    row_xai = xai_candidates.loc[xai_candidates["Burst_ID"] == xai_bid].iloc[0]
                    cond_dim = int(getattr(getattr(xai_model, "config", None), "cond_dim", 8))
                    phys_8d = np.array(
                        [
                            float(row_xai["Scaled_Absolute_V"]),
                            float(row_xai["Relative_Amplitude_SNR"]),
                            float(row_xai["Relative_Delta_Ratio"]),
                            float(row_xai["Spectral_Entropy"]),
                            float(row_xai["Burst_Width_sec"]),
                            float(row_xai["Sharpness"]),
                            float(row_xai["CWT_Delta_PLV"]),
                            float(row_xai["CWT_Suppression_dB"]),
                        ],
                        dtype=np.float32,
                    )
                    if cond_dim >= 14:
                        extra_6d = np.array(
                            [
                                float(row_xai.get("Spatial_Generality", 0.0)),
                                float(row_xai.get("Electrode_Pop_Ratio", 0.0)),
                                float(row_xai.get("Frontal_EOG_Ratio", 0.0)),
                                float(row_xai.get("EMG_HF_Ratio", 0.0)),
                                float(row_xai.get("Macro_Periodicity_4_16s", 0.0)),
                                float(row_xai.get("Fast_Rhythmicity_05_35hz", 0.0)),
                            ],
                            dtype=np.float32,
                        )
                        if float(np.sum(np.abs(extra_6d))) <= 1e-8:
                            win_sig_cfg = SignalConfig()
                            win_cwt = precompute_recording_cwt_summaries(raw_burst, cfg=win_sig_cfg)
                            win_feat = extract_window_features_batch(
                                raw_burst,
                                np.array([0], dtype=np.int64),
                                win_cwt,
                                cfg=win_sig_cfg,
                            )
                            if win_feat["physics_14d"].shape[0] > 0:
                                extra_6d = win_feat["physics_14d"][0, 8:14]
                        phys_vec = np.concatenate([phys_8d, extra_6d]).astype(np.float32)[:cond_dim]
                    else:
                        phys_vec = phys_8d[:cond_dim]

                    x_norm = normalize_eeg_window(raw_burst)
                    xai_res = compute_attention_rollout_and_film(
                        xai_model, x_norm, phys_vec, fs=256
                    )
                    probs_len = len(xai_res.get("clinical_probs", []))
                    cls_names = list(CLASS_NAMES_4) if probs_len >= 4 else list(CLASS_NAMES_3)
                    pred_idx = int(xai_res["predicted_class"])
                    pred_name = cls_names[pred_idx] if 0 <= pred_idx < len(cls_names) else f"Class {pred_idx}"
                    xm1, xm2, xm3 = st.columns(3)
                    xm1.metric("Predicted Class", pred_name)
                    xm2.metric("SSPE Probability", f"{xai_res['sspe_prob'] * 100:.1f}%")
                    xm3.metric(
                        "Top FiLM Driver",
                        max(xai_res["film_importance"].items(), key=lambda kv: kv[1])[0].replace("_", " "),
                    )

                    xc1, xc2 = st.columns([1.45, 1.0])
                    with xc1:
                        st.plotly_chart(
                            build_xai_eeg_rollout_figure(raw_burst, xai_res, CHANNELS, fs=256),
                            width="stretch",
                        )
                    with xc2:
                        st.plotly_chart(
                            build_film_attribution_figure(xai_res),
                            width="stretch",
                        )

    # ==========================================================================
    # TAB 3: 3D TOPOLOGICAL SOURCE MAP & CONNECTIVITY
    # ==========================================================================
    with tab3:
        st.markdown("### Anatomical Mapping & Network Flow (Derived from Real Waveforms)")
        if erp_window is None:
            st.error("Cannot load raw waveforms for this patient.")
        else:
            render_tab3_topo_and_connectivity_fragment(target_patient, erp_window, aligned_waves)

    # ==========================================================================
    # TAB 4: JABBOUR STAGING, HMM VITERBI & CLINICAL REPORT
    # ==========================================================================
    with tab4:
        st.markdown("### SSPE Clinical Staging (Jabbour 1969 / Risk 1976 & HMM Viterbi)")
        st.markdown(
            "Unified staging using `sspe_core.staging` (`120 × CoV` Periodicity Index and "
            "transparent rule-alignment scores matching `compneuro.py` 100%)."
        )

        stage_df = pd.DataFrame(
            {
                "STAGE": [
                    "Stage I (Early)",
                    "Stage II (Classic)",
                    "Stage III (Severe)",
                    "Stage IV (Terminal)",
                ],
                "CLINICAL FEATURES": [
                    "Subtle behavioral changes, early myoclonus, atypical or erratic burst periodicity.",
                    "Time-locked myoclonic jerks, seizures, progressive cognitive deterioration.",
                    "Rigidity, dystonia, extrapyramidal signs, stupor.",
                    "Coma, vegetative state, decerebrate posturing, autonomic instability.",
                ],
                "EEG PATTERN": [
                    "Irregular bursts or emerging complexes; background relatively preserved.",
                    "Classic Radermecker complexes q3–20s with strong periodicity and high amplitude.",
                    "Burst-suppression with declining amplitude and Suppression Ratio > 40%.",
                    "Near-isoelectric background, rare low-voltage complexes (< 25–60 µV).",
                ],
                "UNIFIED PIPELINE RULES": [
                    "Early / erratic periodicity (fallback when II–IV not met)",
                    "(PI ≥ 70, IBI 3–20s, CoV < 0.25, Amp > 150 µV) or (PI ≥ 60, Amp > 250 µV)",
                    "SR > 40% or Background Index < 0.5 or (PI 40–70 and Amp < 200 µV)",
                    "Amp < 25 µV or (Amp < 60 µV and (SR ≥ 75% or PI < 15))",
                ],
            }
        )
        st.dataframe(stage_df, hide_index=True, width="stretch")

        diff_res = _cached_patient_differential_summary(patient_data, store, store_id, target_patient)
        staging_res = compute_patient_staging_summary(patient_data, verdict=str(diff_res.get("verdict")))
        st.markdown("---")
        st.markdown(f"#### CURRENT PATIENT: {target_patient} — 4-CLASS DIFFERENTIAL & STAGE ASSESSMENT")
        render_differential_verdict_panel(diff_res)
        st.markdown("---")

        colA, colB = st.columns([1.0, 1.35])
        with colA:
            if staging_res.get("applicable", True):
                st.info(
                    f"**ASSIGNED JABBOUR STAGE**\n\n"
                    f"# Stage {staging_res['stage_code']}\n"
                    f"**{staging_res['stage']}**\n\n"
                    f"PI={staging_res['pi']:.1f} · IBI={staging_res['med_ibi']:.1f}s · "
                    f"CV={staging_res['med_cv']:.3f} · SR={staging_res['med_sr']:.1f}%\n\n"
                    f"**HMM Viterbi Dominant State:** {staging_res['hmm_stage']}"
                )
            else:
                st.warning(
                    f"**JABBOUR STAGE: NOT APPLICABLE**\n\n"
                    f"{staging_res['stage']}\n\n"
                    "Jabbour SSPE clinical staging applies only to confirmed or possible SSPE recordings."
                )
            if staging_res["hmm_posterior"]:
                post_df = pd.DataFrame(
                    [
                        {"HMM State": k, "Burst Share (%)": round(v * 100.0, 1)}
                        for k, v in staging_res["hmm_posterior"].items()
                    ]
                )
                st.dataframe(post_df, hide_index=True, width="stretch")

        with colB:
            fig_rules = build_rule_alignment_figure(staging_res)
            st.plotly_chart(fig_rules, width="stretch")

        st.plotly_chart(build_hmm_timeline_figure(patient_data), width="stretch")

        # One-Click Clinical Summary Report Download (lazy generation avoids eager WeasyPrint/HTML work)
        st.markdown("---")
        st.subheader("One-Click Clinical Summary Report")
        dl_c1, dl_c2 = st.columns(2)
        with dl_c1:
            if st.button("Build Printable Clinical Report (.html)", type="primary", key=f"btn_build_rep_{target_patient}"):
                report_figs: dict[str, Any] = {}
                if erp_window is not None:
                    report_figs["Real Event-Related Spectral Perturbation (Cz)"] = compute_ersp_figure(
                        erp_window[9], fs=256
                    )
                report_figs["HMM Viterbi Temporal Trajectory"] = build_hmm_timeline_figure(patient_data)
                st.session_state["tab4_report_html"] = (
                    target_patient,
                    generate_clinical_report_html(
                        patient_id=target_patient,
                        patient_df=patient_data,
                        cohort_df=df,
                        staging_result=staging_res,
                        figures_html=report_figs,
                        visit_meta={"n_bursts": len(patient_data), "fs": 256},
                        model_meta={"version": "sspe_core v3.0", "device": "Dashboard"},
                        differential_result=diff_res,
                    ),
                )
            cached_rep = st.session_state.get("tab4_report_html")
            if cached_rep and cached_rep[0] == target_patient:
                st.download_button(
                    "Download Printable Clinical Report (.html)",
                    data=cached_rep[1].encode("utf-8"),
                    file_name=f"{target_patient}_clinical_report.html",
                    mime="text/html",
                    type="primary",
                    key=f"dl_tab4_html_{target_patient}",
                )
        with dl_c2:
            cached_rep = st.session_state.get("tab4_report_html")
            if cached_rep and cached_rep[0] == target_patient:
                if st.button("Render Server-Side PDF (WeasyPrint)", key=f"btn_pdf_{target_patient}"):
                    pdf_bytes = try_export_pdf_bytes(cached_rep[1])
                    if pdf_bytes is not None:
                        st.session_state["tab4_report_pdf"] = (target_patient, pdf_bytes)
                    else:
                        st.info("Install `weasyprint` for direct server-side PDF, or use the HTML report's **Print / Save PDF** button.")
                cached_pdf = st.session_state.get("tab4_report_pdf")
                if cached_pdf and cached_pdf[0] == target_patient:
                    st.download_button(
                        "Download Clinical Report (.pdf)",
                        data=cached_pdf[1],
                        file_name=f"{target_patient}_clinical_report.pdf",
                        mime="application/pdf",
                        key=f"dl_tab4_pdf_{target_patient}",
                    )
            else:
                st.caption(
                    "Click **Build Printable Clinical Report (.html)** to generate an `@media print` PDF-ready report."
                )

        st.markdown("---")
        st.subheader("🔄 Cohort HMM State-Switching: Arousal/Sleep vs. Excitability Fatigue Audit")
        hmm_audit = _cached_hmm_audit(df)
        if hmm_audit["n_patients"] > 0:
            st.info(hmm_audit["mechanism_verdict"])
            hm_m1, hm_m2, hm_m3, hm_m4 = st.columns(4)
            hm_m1.metric(
                "Multi-State Patients (≥2 HMM States)",
                f"{hmm_audit['patients_multistate']}/{hmm_audit['n_patients']}",
            )
            hm_m2.metric(
                "All-3-State Patients",
                f"{hmm_audit['patients_all3']}/{hmm_audit['n_patients']}",
            )
            hm_m3.metric("Median Transitions / EEG", f"{hmm_audit['median_transitions']:.1f}")
            td_s = hmm_audit.get("time_drift_summary", {})
            hm_m4.metric(
                "Median Time-on-Task ρ",
                f"{td_s.get('median_time_vs_severity_rho', 0.0):+.3f}",
            )

            hm_c1, hm_c2 = st.columns([1.0, 1.3])
            with hm_c1:
                tmat = hmm_audit["transition_matrix"]
                short_lbls = ["Classic", "Transitional", "Burnout"]
                row_sums = np.maximum(tmat.to_numpy(dtype=float).sum(axis=1, keepdims=True), 1.0)
                tprob = tmat.to_numpy(dtype=float) / row_sums
                fig_tmat = go.Figure(
                    data=go.Heatmap(
                        z=tprob,
                        x=short_lbls,
                        y=short_lbls,
                        text=[[f"{tprob[r, c]*100:.1f}%<br>({tmat.iloc[r, c]})" for c in range(3)] for r in range(3)],
                        texttemplate="%{text}",
                        colorscale="Blues",
                        zmin=0.0,
                        zmax=1.0,
                    )
                )
                fig_tmat.update_layout(
                    title="Empirical HMM Transition Matrix",
                    xaxis_title="Next Burst State",
                    yaxis_title="Current Burst State",
                    height=330,
                    margin=dict(l=60, r=20, t=45, b=50),
                )
                st.plotly_chart(fig_tmat, width="stretch")
            with hm_c2:
                st.markdown("**Strictly Exogenous (Non-HMM) Confounder Tests (Patient-Paired)**")
                comb_tests = pd.concat(
                    [hmm_audit["arousal_tests"], hmm_audit["fatigue_tests"]],
                    ignore_index=True,
                )
                if not comb_tests.empty:
                    disp_cols = [
                        c
                        for c in (
                            "hypothesis",
                            "label",
                            "classic_median",
                            "degraded_median",
                            "cliffs_delta",
                            "effect_magnitude",
                            "q_value",
                            "significant_fdr",
                        )
                        if c in comb_tests.columns
                    ]
                    st.dataframe(comb_tests[disp_cols], hide_index=True, width="stretch")
                temp_cont = hmm_audit.get("temporal_continuity")
                if temp_cont is not None and not temp_cont.empty:
                    st.markdown("**Pre-HMM Real-Time Continuity vs. Shuffled-Order Null (Lag-1 Autocorrelation)**")
                    st.dataframe(temp_cont, hide_index=True, width="stretch")

    # ==========================================================================
    # TAB 5: 3D DECAY MANIFOLD & LONGITUDINAL TRACKING
    # ==========================================================================
    with tab5:
        st.markdown("### 🔬 Biophysical Decay Manifold & Longitudinal Tracking")
        st.markdown(
            "As SSPE progresses, **Delta Phase-Locking (PLV) collapses** while cortical recovery slows "
            "(**IBI stretches**) and post-burst suppression rises."
        )
        t5_log_amp = st.toggle(
            "Log-Scale Amplitude (µV)",
            value=False,
            key="t5_log_amp",
        )

        col_sg1, col_sg2 = st.columns(2)
        with col_sg1:
            st.plotly_chart(build_decay_manifold_figure(df_ibi, log_amp=t5_log_amp), width="stretch")
        with col_sg2:
            st.markdown("#### Multi-Dimensional Biomarker Radar")
            st.plotly_chart(build_radar_figure(df), width="stretch")

        st.markdown("---")
        st.subheader("Longitudinal Multi-Visit Trajectory Mode")
        fig_long, prog_df = build_longitudinal_3d_figure(df, log_amp=t5_log_amp)
        if fig_long is not None and not prog_df.empty:
            lc1, lc2 = st.columns([1.2, 1.0])
            with lc1:
                st.plotly_chart(fig_long, width="stretch")
            with lc2:
                st.markdown("**Progression Velocity Metrics**")
                st.dataframe(prog_df, hide_index=True, width="stretch")
        else:
            st.info(
                "No multi-visit longitudinal IDs (e.g., `sub-01_ses-20250101` / `Visit_Date` across ≥2 visits) "
                "detected in `sspe_cohort_analysis.csv`. You can upload a longitudinal multi-visit CSV below to inspect trajectories."
            )
            long_upload = st.file_uploader(
                "Optional: Upload Longitudinal Cohort CSV",
                type=["csv"],
                key="longitudinal_csv_upload",
            )
            if long_upload is not None:
                try:
                    df_long = pd.read_csv(long_upload)
                    fig_u, prog_u = build_longitudinal_3d_figure(df_long, log_amp=t5_log_amp)
                    if fig_u is not None and not prog_u.empty:
                        st.plotly_chart(fig_u, width="stretch")
                        st.dataframe(prog_u, hide_index=True, width="stretch")
                    else:
                        st.warning("Uploaded CSV does not contain ≥2 visits for any patient.")
                except Exception as exc:
                    st.error(f"Could not parse uploaded longitudinal CSV: {exc}")

        st.markdown("---")
        st.subheader("🩺 Clinical Metadata & De-Identified Demographic Correlation Engine")
        st.caption(
            "Automatically correlates patient-level EEG biomarkers against de-identified EDF header demographics "
            "(`Age_Years`, `Sex`) and any uploaded external clinical table (`NDI_Score`, `CSF_Measles_IgG`, `MRI_Lesion_Score`, etc.)."
        )
        tmpl_df = build_clinical_metadata_template(df)
        cm_c1, cm_c2 = st.columns([1.0, 1.4])
        with cm_c1:
            st.download_button(
                "Download Clinical Metadata CSV Template",
                data=tmpl_df.to_csv(index=False).encode("utf-8"),
                file_name="sspe_clinical_metadata_template.csv",
                mime="text/csv",
                key="dl_clinical_meta_template",
            )
        with cm_c2:
            meta_upload = st.file_uploader(
                "Optional: Upload External Clinical Metadata CSV (keyed by Patient_ID)",
                type=["csv"],
                key="clinical_metadata_csv_upload",
            )
        ext_meta_df = None
        if meta_upload is not None:
            try:
                ext_meta_df = pd.read_csv(meta_upload)
            except Exception as exc:
                st.error(f"Could not parse uploaded clinical metadata CSV: {exc}")
        clin_res = _cached_clinical_corr(df, ext_meta_df)
        corr_tbl = clin_res["numeric_correlations"]
        grp_tbl = clin_res["group_comparisons"]
        if not corr_tbl.empty:
            st.markdown("**Patient-Level Spearman Rank Correlations (BH FDR-Adjusted)**")
            st.dataframe(corr_tbl, hide_index=True, width="stretch")
            top_row = corr_tbl.iloc[0]
            m_df = clin_res["merged_df"]
            c_var = str(top_row["clinical_variable"])
            b_var = str(top_row["eeg_biomarker"])
            sub_sc = m_df[[c_var, b_var, "Patient_ID"]].dropna()
            if len(sub_sc) >= 5:
                fig_sc = px.scatter(
                    sub_sc,
                    x=c_var,
                    y=b_var,
                    hover_name="Patient_ID",
                    title=f"Strongest Clinical Association: {c_var} vs {b_var} (ρ={top_row['spearman_rho']:+.3f}, q={top_row['q_value']:.3g})",
                )
                fig_sc.update_layout(height=360, margin=dict(l=55, r=20, t=45, b=50))
                st.plotly_chart(fig_sc, width="stretch")
        else:
            st.info(
                "No numeric clinical variables with ≥5 patients yet — run full-cohort `compneuro.py` to populate EDF header ages or upload a clinical metadata CSV above."
            )
        if not grp_tbl.empty:
            st.markdown("**Clinical Group Comparisons (Mann-Whitney U + Cliff's δ, BH FDR)**")
            st.dataframe(grp_tbl.head(15), hide_index=True, width="stretch")

    # ==========================================================================
    # TAB 6: UNIVERSAL VIRAL ARCHETYPE
    # ==========================================================================
    with tab6:
        st.markdown("### 🧬 The Universal SSPE Archetype (Cross-Patient Mechanics)")
        st.markdown(
            "Leverages cross-patient waveform alignment, Eigenburst PCA, and 171-pair Delta wPLI NMF "
            "to isolate the pathogen's invariant electrophysiological signature."
        )

        if canonical_template is not None:
            st.subheader("The Canonical Radermecker Template")
            st.plotly_chart(build_canonical_template_figure(canonical_template), width="stretch")
            st.markdown("---")

        grammar_extras = load_grammar_extras()
        saved_arch = tuple(grammar_extras.get("delta_wpli_archetypes", ()))
        wpli_meta = compute_wpli_archetypes_cached(store, store_id, df, grammar_archetypes=saved_arch)
        arch_names = tuple(wpli_meta["archetype_names"])

        st.markdown("**Dynamically Named Delta wPLI NMF Archetypes**")
        arch_cols = st.columns(4)
        for idx, name in enumerate(arch_names):
            col_name = f"Delta_Connectivity_A{idx + 1}"
            med_score = float(df[col_name].median()) if col_name in df.columns and not df.empty else 0.0
            arch_cols[idx].metric(f"Archetype A{idx + 1}", name, f"Median: {med_score:.3f}")

        if explained_variance is not None and len(explained_variance) > 0:
            st.plotly_chart(build_eigenburst_variance_figure(explained_variance), width="stretch")

        st.markdown("---")
        col_inv1, col_inv2 = st.columns(2)
        with col_inv1:
            st.subheader("1. Thalamocortical Integrity (PAC vs Complexity)")
            st.plotly_chart(build_pac_entropy_figure(df), width="stretch")
        with col_inv2:
            st.subheader("2. Universal Shape Grammar (Eigenbursts)")
            st.plotly_chart(build_eigenburst_scatter_figure(df), width="stretch")

        st.markdown("---")
        col_inv3, col_inv4 = st.columns(2)
        with col_inv3:
            st.subheader("3. The Delta-Entropy Constant")
            st.plotly_chart(build_delta_entropy_figure(df), width="stretch")
        with col_inv4:
            st.subheader("4. Global Feature Interconnectivity")
            st.plotly_chart(build_correlation_heatmap_figure(df, arch_names), width="stretch")

        fig_comod = build_pac_comodulogram_figure(grammar_extras)
        fig_aper = build_aperiodic_psd_figure(grammar_extras)
        if fig_comod is not None or fig_aper is not None:
            st.markdown("---")
            st.subheader("5. Multi-Frequency PAC Comodulogram & FOOOF 1/f Spectral Decomposition")
            cm_col1, cm_col2 = st.columns(2)
            with cm_col1:
                if fig_comod is not None:
                    st.plotly_chart(fig_comod, width="stretch")
            with cm_col2:
                if fig_aper is not None:
                    st.plotly_chart(fig_aper, width="stretch")
            if "Aperiodic_1f_Exponent" in df.columns and "Beta_Excess_Over_1f_dB" in df.columns:
                ap_m1, ap_m2 = st.columns(2)
                ap_m1.metric(
                    "Cohort Median 1/f Aperiodic Exponent (χ)",
                    f"{float(df['Aperiodic_1f_Exponent'].median()):.2f}",
                )
                ap_m2.metric(
                    "Cohort Median Beta Excess Over 1/f Floor (13–26 Hz)",
                    f"{float(df['Beta_Excess_Over_1f_dB'].median()):+.2f} dB",
                )

        st.markdown("---")
        st.subheader("🧭 Quantitative Differential Diagnosis Biomarker Atlas (SSPE vs. Non-SSPE Cohorts)")
        atlas = _cached_diff_atlas("eval_results/benchmark_neuro_report.json", df)
        if not atlas["recordings_df"].empty:
            st.markdown(
                "Quantitative decision boundaries separating **held-out SSPE** from real hospital **Siena Epilepsy**, "
                "**RepOD Clinical Schizophrenia & Controls**, **PhysioNet EEGMAT/EEGMMIDB Controls**, and **6 Neurological Mimics**."
            )
            at_c1, at_c2 = st.columns([1.2, 1.0])
            with at_c1:
                rec_atlas = atlas["recordings_df"]
                fig_atlas = px.box(
                    rec_atlas,
                    x="Cohort_Group",
                    y="SSPE_Score",
                    color="Cohort_Group",
                    points="all",
                    hover_name="Recording_ID",
                    hover_data=["Verdict", "Recording_Stereotypy_R", "Mimic_Score"],
                    title="Composite SSPE Score Separation Across Clinical Cohorts",
                )
                fig_atlas.update_layout(
                    showlegend=False,
                    xaxis_title="",
                    yaxis_title="Composite SSPE Score",
                    height=390,
                    margin=dict(l=50, r=20, t=45, b=85),
                )
                st.plotly_chart(fig_atlas, width="stretch")
            with at_c2:
                st.markdown("**Cohort-Level Separation Summary**")
                st.dataframe(atlas["group_summary_df"], hide_index=True, width="stretch")
            if not atlas["boundary_table_df"].empty:
                st.markdown("**Optimal Decision Boundaries (ROC-AUC, Youden Cutoff, Cliff's δ, BH FDR)**")
                st.dataframe(atlas["boundary_table_df"], hide_index=True, width="stretch")
        else:
            st.info(
                "Run `python benchmark_neuro.py` to generate `eval_results/benchmark_neuro_report.json` and populate the Differential Biomarker Atlas."
            )

    # ==========================================================================
    # TAB 7: HITL BURST INSPECTOR & BIDS REVIEW
    # ==========================================================================
    with tab7:
        st.markdown(f"### 🩺 Human-in-the-Loop Burst Inspector & BIDS Review ({target_patient})")
        st.markdown(
            "Prioritizes `PAZ_Warning == True` bursts (0.40 ≤ P(SSPE) < 0.60). "
            "Inspect the 19-channel or bipolar banana montage, trim onset/duration, "
            "approve or re-label detections, and export BIDS `*_events.tsv`."
        )
        render_hitl_inspector_fragment(target_patient, patient_data, store)

    # ==========================================================================
    # TAB 8: LIVE SINGLE-PATIENT .EDF UPLOAD & INFERENCE
    # ==========================================================================
    with tab8:
        st.markdown("### 📤 Live Single-Patient `.edf` Upload & Inference")
        st.markdown(
            "Upload a raw `.edf` EEG recording to run 10-20 standardization, channel QC, "
            "block-max sieve, Morlet CWT, OpenVINO/PyTorch Multi-Scale CNN + FiLM-Gated Transformer inference, "
            "4-class differential verification, Jabbour staging (when SSPE is confirmed), and Clinical Report export."
        )

        _, ckpt_preview_meta = load_xai_model_cached()
        default_thresh = float(
            ((ckpt_preview_meta or {}).get("calibration") or {}).get("optimal_threshold", 0.50)
        )
        default_thresh = float(np.clip(round(default_thresh / 0.05) * 0.05, 0.20, 0.90))
        montage_opts = ["average", "original", "laplacian"]
        default_montage = str(
            ((ckpt_preview_meta or {}).get("preprocessing_config") or {}).get("montage_mode", "average")
        ).strip().lower()
        default_montage_idx = montage_opts.index(default_montage) if default_montage in montage_opts else 0

        up_col1, up_col2, up_col3 = st.columns([2.0, 1.0, 1.0])
        with up_col1:
            uploaded_edf = st.file_uploader("Upload Patient EEG (.edf)", type=["edf"], key="live_edf_up")
        with up_col2:
            live_thresh = st.slider("Detection Threshold", 0.20, 0.90, default_thresh, 0.05, key="live_thresh")
            live_interp = st.checkbox("Interpolate ≤4 Bad Channels", value=True, key="live_interp")
        with up_col3:
            live_montage = st.selectbox(
                "Preprocessing Montage",
                montage_opts,
                index=default_montage_idx,
                key="live_montage",
            )

        if uploaded_edf is not None:
            run_clicked = st.button("Run Clinical EEG Inference", type="primary", key="btn_run_live_edf")
            if run_clicked:
                engine, ckpt_meta = get_inference_engine_cached()
                if engine is None or ckpt_meta is None:
                    st.error(f"No model checkpoint found ({', '.join(WEIGHTS_FALLBACK_ORDER)}).")
                else:
                    cohort_models = load_cohort_models_cached()
                    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.basename(uploaded_edf.name)) or "uploaded.edf"
                    if not safe_name.lower().endswith(".edf"):
                        safe_name = f"{safe_name}.edf"
                    try:
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            tmp_path = os.path.join(tmp_dir, safe_name)
                            with open(tmp_path, "wb") as f_out:
                                f_out.write(uploaded_edf.getbuffer())
                            with st.spinner("Preprocessing EDF & running Multi-Scale CNN + FiLM-Gated Transformer inference..."):
                                live_res = run_single_edf_inference(
                                    tmp_path,
                                    threshold=live_thresh,
                                    montage=live_montage,
                                    interpolate_bads=live_interp,
                                    engine=engine,
                                    ckpt_meta=ckpt_meta,
                                    cohort_models=cohort_models,
                                )
                        live_res["uploaded_filename"] = uploaded_edf.name
                        st.session_state["live_edf_result"] = live_res
                    except Exception as exc:
                        st.error(f"Failed to process EDF `{uploaded_edf.name}`: {exc}")

        live_res = st.session_state.get("live_edf_result")
        if live_res is not None:
            meta = live_res["meta"]
            live_df = live_res["df"]
            st.markdown(
                f"**Recording:** `{live_res.get('uploaded_filename', meta.get('recording_id'))}` | "
                f"**Duration:** {meta.get('duration_sec', 0.0):.1f}s | "
                f"**Backend:** `{live_res.get('backend', 'PyTorch')}` | "
                f"**Bad Channels:** {', '.join(meta.get('bad_channels', [])) or 'None'}"
            )

            qc_rows = [
                {
                    "Channel": ch,
                    "Max |uV|": round(float(info["max_abs_uv"]), 1),
                    "Std (uV)": round(float(info["std_uv"]), 2),
                    "PTP (uV)": round(float(info["ptp_uv"]), 1),
                    "Bad": bool(info["is_bad"]),
                    "Reason": info["reason"] or "OK",
                }
                for ch, info in meta.get("channel_qc", {}).items()
            ]
            with st.expander("10-20 Channel Quality Control (QC) Table", expanded=True):
                st.dataframe(pd.DataFrame(qc_rows), hide_index=True, width="stretch")

            live_diff = live_res.get("differential") or verify_recording_sspe_differential([])
            live_verdict = str(live_diff.get("verdict", "NORMAL_OR_NONSPECIFIC"))
            st.markdown("#### Recording-Level 4-Class Differential Diagnosis")
            render_differential_verdict_panel(live_diff)

            is_sspe_live = (not live_df.empty) and (live_verdict in ("CONFIRMED_SSPE", "POSSIBLE_ATYPICAL_SSPE"))
            live_stage = compute_patient_staging_summary(live_df, verdict=live_verdict)

            if live_df.empty:
                st.info(
                    f"No Radermecker complexes detected above threshold (`{live_verdict}`). "
                    "**Jabbour SSPE Staging: Not Applicable.**"
                )
            elif not is_sspe_live:
                st.warning(
                    f"Recording classified as **`{live_verdict}`** ({len(live_df)} candidate window(s) inspected). "
                    "**Jabbour SSPE Clinical Staging and SSPE Decay Manifold Projection are suppressed** "
                    "because SSPE was not confirmed."
                )
            else:
                lm1, lm2, lm3, lm4 = st.columns(4)
                lm1.metric("Detected Bursts", len(live_df))
                lm2.metric("Assigned Jabbour Stage", f"Stage {live_stage['stage_code']}")
                lm3.metric("Periodicity Index (PI)", f"{live_stage['pi']:.1f}")
                lm4.metric("PAZ Warnings", int(live_df["PAZ_Warning"].sum()))

                # Project onto Reference 3D Decay Manifold (confirmed/possible SSPE only)
                live_plot = live_df[live_df["Rolling_Median_IBI_s"].notna()].copy()
                if not live_plot.empty and not df_ibi.empty:
                    fig_proj = build_decay_manifold_figure(df_ibi)
                    fig_proj.add_trace(
                        go.Scatter3d(
                            x=live_plot["CWT_Delta_PLV"],
                            y=live_plot["Rolling_Median_IBI_s"],
                            z=live_plot["Peak_to_Peak_uV"],
                            mode="markers",
                            name=f"Uploaded ({meta.get('patient_id')})",
                            marker=dict(
                                size=7,
                                color="#00e5ff",
                                symbol="diamond",
                                line=dict(color="black", width=1),
                            ),
                        )
                    )
                    st.plotly_chart(fig_proj, width="stretch")

                display_cols = [
                    c
                    for c in (
                        "Burst_ID",
                        "Timestamp_s",
                        "AI_Confidence",
                        "P_SSPE",
                        "P_NonSSPE_Neuro",
                        "P_Artifact",
                        "PAZ_Warning",
                        "Peak_to_Peak_uV",
                        "Rolling_Median_IBI_s",
                        "Periodicity_Index_PI",
                        "Suppression_Ratio_SR",
                        "CWT_Delta_PLV",
                        "Clinical_Jabbour_Stage",
                    )
                    if c in live_df.columns
                ]
                st.dataframe(
                    live_df[display_cols],
                    hide_index=True,
                    width="stretch",
                )

            live_figs = (
                {"HMM Viterbi Trajectory": build_hmm_timeline_figure(live_df)}
                if is_sspe_live
                else {}
            )
            live_html = generate_clinical_report_html(
                patient_id=str(meta.get("patient_id") or "UPLOADED"),
                patient_df=live_df,
                cohort_df=df if has_cohort else None,
                staging_result=live_stage,
                figures_html=live_figs,
                visit_meta={
                    "visit_date": meta.get("visit_date"),
                    "recording_id": meta.get("recording_id"),
                    "qc_status": (
                        f"Interpolated ({len(meta.get('bad_channels', []))} bad)"
                        if meta.get("interpolated")
                        else f"Passed ({19 - len(meta.get('bad_channels', []))}/19 good)"
                    ),
                    "good_channels": f"{19 - len(meta.get('bad_channels', []))} / 19",
                    "fs": meta.get("fs", 256),
                    "n_bursts": len(live_df),
                },
                model_meta={
                    "version": "sspe_core v3.0",
                    "device": live_res.get("backend", "PyTorch"),
                    "norm_mode": live_res.get("ckpt_meta", {}).get("model_config", {}).get("norm_mode", "zscore"),
                    "temperature": live_res.get("ckpt_meta", {}).get("calibration", {}).get("temperature", 1.0),
                },
                differential_result=live_diff,
            )
            st.download_button(
                "Download Live Patient Clinical Report (.html)",
                data=live_html.encode("utf-8"),
                file_name=f"{meta.get('recording_id', 'uploaded')}_clinical_report.html",
                mime="text/html",
                type="primary",
                key="dl_live_report_html",
            )


if __name__ == "__main__":
    main()
