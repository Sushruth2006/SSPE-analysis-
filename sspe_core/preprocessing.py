"""EEG preprocessing, BIDS event parsing, patient-grouped splits, and O(N) window sieve."""

from __future__ import annotations

import datetime as dt
import gc
import json
import logging
import os
import re
from typing import Any

import mne
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit, train_test_split

from sspe_core.config import SignalConfig
from sspe_core.utils import (
    compute_deidentified_subject_hash,
    deduplicate_edf_paths,
    extract_visit_metadata,
)


logger = logging.getLogger("sspe_core.preprocessing")

_CHANNEL_ALIASES: dict[str, str] = {
    "FP1": "Fp1",
    "FP2": "Fp2",
    "T7": "T3",
    "T8": "T4",
    "P7": "T5",
    "P8": "T6",
}

_MNE_1020_TEMP_MAP: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}
_MNE_1020_REV_MAP: dict[str, str] = {v: k for k, v in _MNE_1020_TEMP_MAP.items()}

_ARTIFACT_EXACT: frozenset[str] = frozenset(
    {
        "ELECT. ARTIFACT",
        "ELECT_POP",
        "PHOTO ELECTRICAL ARTIFACT",
        "BODY MOVEMENT",
        "HEAD MOVEMENT",
        "MOVEMENT",
        "MOVEMENT_DRIFT",
        "EYE BLINK",
        "EYEBALL MOVEMENT",
        "EMG_MUSCLE",
        "SWALLOWING",
        "BITING",
        "OHMETER",
        "OHMETER MEASURE",
        "DISCONTINUITY",
        "EDF+D DISCONTINUITY",
        "BAD_ACQ_SKIP",
        "FLATLINE_SKIP",
        "ARTIFACT",
        "EMG",
        "EOG",
        "MUSCLE",
    }
)

_ARTIFACT_TOKENS: frozenset[str] = frozenset(
    {
        "ARTIFACT",
        "ELECT_POP",
        "MOVEMENT",
        "MOVEMENT_DRIFT",
        "BLINK",
        "EYEBALL",
        "EMG_MUSCLE",
        "SWALLOWING",
        "BITING",
        "OHMETER",
        "DISCONTINUITY",
        "BAD_ACQ_SKIP",
        "FLATLINE_SKIP",
        "EMG",
        "EOG",
        "MUSCLE",
    }
)

_ARTIFACT_SUBSTRINGS: tuple[str, ...] = (
    "ARTIFACT",
    "ELECT_POP",
    "MOVEMENT",
    "BLINK",
    "EYEBALL",
    "SWALLOW",
    "BITING",
    "OHMETER",
    "DISCONTINUITY",
    "BAD_ACQ_SKIP",
    "FLATLINE_SKIP",
    "MUSCLE",
)

_NON_SSPE_EXACT: frozenset[str] = frozenset(
    {
        "NON_SSPE_NEURO",
        "EPILEPTIC_SEIZURE",
        "SEIZURE",
        "IED",
        "GPD",
        "LPD",
        "ABSENCE",
        "CJD",
        "TRIPHASIC",
        "BURST_SUPPRESSION",
        "PHOTIC",
    }
)

_NON_SSPE_TOKENS: frozenset[str] = frozenset(
    {
        "NON_SSPE_NEURO",
        "EPILEPTIC_SEIZURE",
        "SEIZURE",
        "IED",
        "GPD",
        "LPD",
        "ABSENCE",
        "CJD",
        "TRIPHASIC",
        "BURST_SUPPRESSION",
        "PHOTIC",
    }
)

_NON_SSPE_SUBSTRINGS: tuple[str, ...] = (
    "NON_SSPE",
    "SEIZURE",
    "ABSENCE",
    "TRIPHASIC",
    "BURST_SUPPRESSION",
    "PHOTIC",
)

_BACKGROUND_EXACT: frozenset[str] = frozenset(
    {
        "BACKGROUND",
        "INTERICTAL_BACKGROUND",
        "BACKGROUND_HV",
        "SLEEPING",
        "AWAKE",
        "EYES OPEN",
        "EYES CLOSE",
        "EYES CLOSED",
        "H V",
        "HV",
        "POST H V",
        "POST HV",
    }
)

_BACKGROUND_TOKENS: frozenset[str] = frozenset(
    {
        "BACKGROUND",
        "INTERICTAL_BACKGROUND",
        "BACKGROUND_HV",
        "SLEEPING",
        "AWAKE",
    }
)

_BACKGROUND_SUBSTRINGS: tuple[str, ...] = (
    "BACKGROUND",
    "SLEEPING",
    "AWAKE",
    "EYES OPEN",
    "EYES CLOSE",
    "POST H V",
)


def clean_channel_name(ch_name: str) -> str:
    """Normalize an EDF channel label into canonical legacy 10-20 notation."""
    clean = ch_name.upper().strip()
    clean = re.sub(r"^EEG\s*", "", clean)
    clean = clean.rstrip(". ")
    changed = True
    while changed:
        changed = False
        for suffix in ("-REF", "-LE", "-AVG", "-AR", "-RF", "-M1", "-M2", "-A1", "-A2"):
            if clean.endswith(suffix):
                clean = clean[: -len(suffix)].rstrip(". ")
                changed = True
                break
    clean = clean.strip()
    clean = _CHANNEL_ALIASES.get(clean, clean)
    if len(clean) >= 2 and clean[1].isalpha():
        clean = clean[0] + clean[1:].lower()
    return clean


def _apply_rename_safe_montage(raw: mne.io.BaseRaw) -> None:
    """Attach MNE standard_1020 coordinates while preserving T3/T4/T5/T6 channel names."""
    temp_fwd = {k: v for k, v in _MNE_1020_TEMP_MAP.items() if k in raw.ch_names}
    temp_rev = {v: k for k, v in temp_fwd.items()}
    if temp_fwd:
        raw.rename_channels(temp_fwd)
    try:
        montage = mne.channels.make_standard_montage("standard_1020")
        raw.set_montage(montage, on_missing="ignore", verbose="ERROR")
    finally:
        if temp_rev:
            raw.rename_channels(temp_rev)


def load_and_preprocess_edf(
    edf_path: str,
    cfg: SignalConfig | None = None,
    interpolate_bads: bool = True,
    montage: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Load an EDF recording, standardize 19-channel 10-20 montage, filter, resample,
    perform channel QC + bounded spherical-spline interpolation, and optional re-referencing.

    Returns
    -------
    data_uv : np.ndarray of shape (19, N), float64
        Preprocessed EEG in microvolts (or uV/m^2 when montage_mode=='csd').
    meta : dict
        Recording metadata including bad_channels, meas_date, duration_sec, channel_qc.
    """
    cfg = cfg or SignalConfig()
    effective_montage = (montage if montage is not None else cfg.montage_mode).strip().lower()

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    try:
        visit_meta = extract_visit_metadata(edf_path, raw=raw)

        # Select first matching canonical channel per 10-20 target BEFORE renaming
        # so alias collisions (e.g., recording containing both 'T7' and 'T3') never crash rename_channels.
        selected_orig: list[str] = []
        rename_mapping: dict[str, str] = {}
        mapped_targets: set[str] = set()
        for ch in raw.ch_names:
            clean = clean_channel_name(ch)
            if clean in cfg.standard_10_20 and clean not in mapped_targets:
                selected_orig.append(ch)
                if ch != clean:
                    rename_mapping[ch] = clean
                mapped_targets.add(clean)

        missing = [ch for ch in cfg.standard_10_20 if ch not in mapped_targets]
        if missing:
            raise ValueError(
                f"EDF '{os.path.basename(edf_path)}' missing required 10-20 channels: {missing}"
            )

        ordered_channels = list(cfg.standard_10_20)
        raw.pick(selected_orig)
        if rename_mapping:
            raw.rename_channels(rename_mapping)
        raw.reorder_channels(ordered_channels)

        # Sanitize any non-finite samples BEFORE FFT filtering so NaNs cannot corrupt all 19 channels
        raw_pre_data = raw.get_data()
        pre_nonfinite_chs: set[str] = set()
        if not np.all(np.isfinite(raw_pre_data)):
            for idx, ch_name in enumerate(ordered_channels):
                if not np.all(np.isfinite(raw_pre_data[idx])):
                    pre_nonfinite_chs.add(ch_name)
            raw._data = np.nan_to_num(raw_pre_data, nan=0.0, posinf=0.0, neginf=0.0)
        del raw_pre_data

        orig_sfreq = float(raw.info["sfreq"])
        nyquist = orig_sfreq / 2.0
        if cfg.notch_hz > 0 and cfg.notch_hz < nyquist:
            raw.notch_filter(freqs=cfg.notch_hz, n_jobs=1, verbose="ERROR")

        # Lightweight pre-LPF 30-70 Hz RMS muscle envelope before 0.5-30 Hz bandpass
        hf_rms_orig: np.ndarray | None = None
        n_orig = int(raw.n_times)
        hf_hi = min(70.0, nyquist - 2.0)
        has_wideband_emg = bool(orig_sfreq >= 130.0 and hf_hi > 32.0 and n_orig > 32)
        if has_wideband_emg:
            try:
                sos_hf = butter(4, [30.0 / nyquist, hf_hi / nyquist], btype="band", output="sos")
                raw_orig_uv = raw.get_data() * 1e6
                good_hf_rows: list[np.ndarray] = []
                for idx in range(raw_orig_uv.shape[0]):
                    sig_ch = raw_orig_uv[idx]
                    if (
                        np.all(np.isfinite(sig_ch))
                        and float(np.ptp(sig_ch)) >= cfg.flat_channel_std_uv
                        and float(np.max(np.abs(sig_ch))) <= cfg.broken_channel_uv * 5.0
                    ):
                        filt_ch = sosfiltfilt(sos_hf, sig_ch.astype(np.float64, copy=False))
                        good_hf_rows.append((filt_ch * filt_ch).astype(np.float32, copy=False))
                if good_hf_rows:
                    hf_sq_stack = np.stack(good_hf_rows, axis=0)
                    med_sq = np.median(hf_sq_stack, axis=0).astype(np.float64, copy=False)
                    win_rms = max(1, int(round(0.25 * orig_sfreq)))
                    smooth_sq = uniform_filter1d(med_sq, size=win_rms, mode="nearest")
                    hf_rms_orig = np.sqrt(np.maximum(smooth_sq, 0.0)).astype(np.float32)
                    del hf_sq_stack, good_hf_rows
                else:
                    has_wideband_emg = False
                del raw_orig_uv
            except Exception as exc:
                logger.warning("Pre-LPF wideband EMG extraction failed (%s); disabling.", exc)
                hf_rms_orig = None
                has_wideband_emg = False

        h_freq = min(cfg.h_freq_hz, nyquist - 0.5) if nyquist > cfg.l_freq_hz + 1.0 else None
        raw.filter(l_freq=cfg.l_freq_hz, h_freq=h_freq, n_jobs=1, verbose="ERROR")

        if float(raw.info["sfreq"]) != float(cfg.fs):
            raw.resample(sfreq=cfg.fs, n_jobs=1, verbose="ERROR")

        pre_data_uv = raw.get_data() * 1e6
        bad_channels: list[str] = []
        channel_qc: dict[str, dict[str, Any]] = {}

        for idx, ch_name in enumerate(ordered_channels):
            sig = pre_data_uv[idx]
            finite_ok = bool(np.all(np.isfinite(sig)))
            max_abs = float(np.nanmax(np.abs(sig))) if finite_ok and sig.size > 0 else float("inf")
            std_val = float(np.nanstd(sig)) if finite_ok and sig.size > 0 else 0.0
            ptp_val = float(np.nanmax(sig) - np.nanmin(sig)) if finite_ok and sig.size > 0 else 0.0

            reason = None
            if (not finite_ok) or (ch_name in pre_nonfinite_chs):
                reason = "non_finite"
            elif max_abs > cfg.broken_channel_uv:
                reason = "over_voltage"
            elif std_val < cfg.flat_channel_std_uv:
                reason = "flatline"

            is_bad = reason is not None
            if is_bad:
                bad_channels.append(ch_name)

            channel_qc[ch_name] = {
                "max_abs_uv": max_abs,
                "std_uv": std_val,
                "ptp_uv": ptp_val,
                "is_bad": is_bad,
                "reason": reason,
            }

        interpolated = False
        if bad_channels:
            raw.info["bads"] = list(bad_channels)
        if interpolate_bads and 0 < len(bad_channels) <= 4:
            _apply_rename_safe_montage(raw)
            raw.interpolate_bads(reset_bads=True, verbose="ERROR")
            interpolated = True

        if effective_montage in ("average", "avg"):
            # Exclude remaining uninterpolated bad channels from CAR so broken pins cannot poison good channels
            if len(raw.info["bads"]) < len(ordered_channels):
                raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        elif effective_montage in ("csd", "laplacian"):
            _apply_rename_safe_montage(raw)
            raw = mne.preprocessing.compute_current_source_density(raw, verbose="ERROR")
        elif effective_montage != "original":
            raise ValueError(
                f"Unsupported montage_mode '{effective_montage}'. "
                "Expected 'original', 'average', or 'csd'."
            )

        data_uv = (raw.get_data() * 1e6).astype(np.float64, copy=False)
        n_out = int(data_uv.shape[1])
        duration_sec = float(n_out) / float(cfg.fs)

        emg_hf_rms_uv: np.ndarray | None = None
        if has_wideband_emg and hf_rms_orig is not None and n_out > 0:
            if hf_rms_orig.shape[0] == n_out:
                emg_hf_rms_uv = hf_rms_orig.astype(np.float32, copy=False)
            else:
                src_x = np.arange(hf_rms_orig.shape[0], dtype=np.float64)
                dst_x = np.linspace(0.0, float(hf_rms_orig.shape[0] - 1), n_out, dtype=np.float64)
                emg_hf_rms_uv = np.interp(dst_x, src_x, hf_rms_orig.astype(np.float64)).astype(np.float32)

        # Strictly de-identified header demographics (no PII/names ever extracted/stored)
        rec_date_str: str | None = None
        age_years: float | None = None
        sex_label = "Unknown"
        subject_anon_id: str | None = None
        meas_date = raw.info.get("meas_date")
        if meas_date is not None:
            try:
                rec_date_str = meas_date.strftime("%Y-%m-%d")
            except Exception:
                rec_date_str = None
        subj_info = raw.info.get("subject_info") or {}
        sex_code = subj_info.get("sex")
        if sex_code == 1:
            sex_label = "M"
        elif sex_code == 2:
            sex_label = "F"
        bday = subj_info.get("birthday")
        if meas_date is not None and bday is not None:
            try:
                if isinstance(bday, dt.datetime):
                    bdate = bday.date()
                elif isinstance(bday, dt.date):
                    bdate = bday
                else:
                    bdate = dt.date(*bday[:3])
                calc_age = (meas_date.date() - bdate).days / 365.25
                if 0.5 <= calc_age <= 85.0:
                    age_years = round(float(calc_age), 2)
            except Exception:
                age_years = None
        try:
            subject_anon_id = compute_deidentified_subject_hash(subj_info, fallback_id=None)
        except Exception:
            subject_anon_id = None

        meta: dict[str, Any] = {
            "edf_path": os.path.abspath(edf_path),
            "patient_id": visit_meta["patient_id"],
            "base_patient_id": subject_anon_id or visit_meta["patient_id"],
            "recording_id": visit_meta["recording_id"],
            "session_id": visit_meta["session_id"],
            "visit_date": visit_meta["visit_date"] or rec_date_str,
            "meas_date": visit_meta["meas_date"] or rec_date_str,
            "recording_date": rec_date_str,
            "age_years": age_years,
            "sex": sex_label,
            "fs": int(cfg.fs),
            "orig_sfreq": float(orig_sfreq),
            "n_samples": n_out,
            "duration_sec": duration_sec,
            "channels": ordered_channels,
            "bad_channels": bad_channels,
            "interpolated": interpolated,
            "montage_mode": effective_montage,
            "channel_qc": channel_qc,
            "has_wideband_emg": bool(has_wideband_emg and emg_hf_rms_uv is not None),
            "emg_hf_rms_uv": emg_hf_rms_uv,
        }
        return data_uv, meta
    finally:
        del raw
        gc.collect()


def preprocess_mimic_array(
    data_uv: np.ndarray,
    cfg: SignalConfig | None = None,
    montage: str | None = None,
    apply_montage: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Apply clinical signal conditioning to in-memory synthetic mimic arrays `(19, N)`:
    pre-LPF 30–70 Hz wideband EMG envelope, 50 Hz notch, and 0.5–30 Hz SOS bandpass.
    By default (`apply_montage=False`, matching training), spatial re-referencing is skipped
    because synthetic mimics are already generated in an idealized zero-reference frame
    (applying CAR cancels uniform synthetic generalized discharges). Pass `apply_montage=True`
    or an explicit `montage` (`"average"` / `"csd"`) to opt into re-referencing.
    Returns `(filtered_data_uv, emg_hf_rms_uv)`.
    """
    cfg = cfg or SignalConfig()
    do_montage = bool(apply_montage or (montage is not None))
    effective_montage = (
        (montage if montage is not None else cfg.montage_mode).strip().lower()
        if do_montage
        else "original"
    )
    arr = np.nan_to_num(np.asarray(data_uv, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(cfg.fs)
    nyq = 0.5 * fs
    n_samples = int(arr.shape[1])

    # 1. Pre-LPF wideband 30-70 Hz EMG envelope
    emg_hf_rms_uv: np.ndarray | None = None
    hf_hi = min(70.0, nyq - 2.0)
    if fs >= 130.0 and hf_hi > 32.0 and n_samples > 32:
        try:
            sos_hf = butter(4, [30.0 / nyq, hf_hi / nyq], btype="band", output="sos")
            hf_filt = sosfiltfilt(sos_hf, arr, axis=1)
            med_sq = np.median(hf_filt * hf_filt, axis=0)
            win_rms = max(1, int(round(0.25 * fs)))
            smooth_sq = uniform_filter1d(med_sq, size=win_rms, mode="nearest")
            emg_hf_rms_uv = np.sqrt(np.maximum(smooth_sq, 0.0)).astype(np.float32)
        except Exception:
            emg_hf_rms_uv = None

    # 2. 50 Hz notch + 0.5-30 Hz zero-phase SOS bandpass
    if cfg.notch_hz > 0 and cfg.notch_hz < nyq - 1.0 and n_samples > 32:
        sos_notch = butter(2, [(cfg.notch_hz - 1.0) / nyq, (cfg.notch_hz + 1.0) / nyq], btype="bandstop", output="sos")
        arr = sosfiltfilt(sos_notch, arr, axis=1)

    if n_samples > 32 and nyq > cfg.l_freq_hz + 1.0:
        hi_f = min(cfg.h_freq_hz, nyq - 0.5)
        sos_bp = butter(4, [cfg.l_freq_hz / nyq, hi_f / nyq], btype="band", output="sos")
        arr = sosfiltfilt(sos_bp, arr, axis=1)

    # 3. Montage parity (CAR / CSD / original)
    if effective_montage in ("average", "avg"):
        ch_std = np.std(arr, axis=1)
        good = (ch_std >= cfg.flat_channel_std_uv) & (np.max(np.abs(arr), axis=1) <= cfg.broken_channel_uv)
        if np.any(good):
            ref = np.mean(arr[good], axis=0, keepdims=True)
            arr = arr - ref
    elif effective_montage in ("csd", "laplacian"):
        try:
            ch_mapped = [_MNE_1020_TEMP_MAP.get(ch, ch) for ch in cfg.standard_10_20[: arr.shape[0]]]
            info = mne.create_info(ch_names=ch_mapped, sfreq=fs, ch_types="eeg")
            info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore", verbose="ERROR")
            raw_tmp = mne.io.RawArray(arr * 1e-6, info, verbose="ERROR")
            raw_tmp = mne.preprocessing.compute_current_source_density(raw_tmp, verbose="ERROR")
            arr = raw_tmp.get_data() * 1e6
        except Exception:
            arr = arr - np.mean(arr, axis=0, keepdims=True)

    return arr.astype(np.float64, copy=False), emg_hf_rms_uv


def _classify_trial_type(trial_type_upper: str) -> int:
    """
    Map normalized uppercase trial_type string to:
    `{0: SSPE, 1: Artifact, 2: Background, 3: Non-SSPE Neuro, -1: Skip/Other}`.
    """
    if not trial_type_upper or trial_type_upper in ("NAN", "NONE", "AMBIGUOUS_SKIP", "AMBIGUOUS", "SKIP"):
        return -1

    tokens = set(re.split(r"[^A-Z0-9]+", trial_type_upper)) - {""}
    if "AMBIGUOUS" in tokens or "AMBIGUOUS_SKIP" in trial_type_upper:
        return -1

    # Explicit photic electrical artifact maps to Artifact (1), not Non-SSPE photic driving (3)
    if ("PHOTIC" in trial_type_upper or "PHOTO" in trial_type_upper) and "ARTIFACT" in trial_type_upper:
        return 1

    # Check NON_SSPE_NEURO before SSPE so "NON_SSPE_NEURO" never matches "SSPE"
    if (
        trial_type_upper in _NON_SSPE_EXACT
        or bool(tokens & _NON_SSPE_TOKENS)
        or any(sub in trial_type_upper for sub in _NON_SSPE_SUBSTRINGS)
    ):
        return 3

    if (
        trial_type_upper in ("SSPE", "RADERMECKER")
        or "SSPE" in tokens
        or "RADERMECKER" in tokens
        or "RADERMECKER" in trial_type_upper
        or ("SSPE" in trial_type_upper and "NON_SSPE" not in trial_type_upper)
    ):
        return 0

    if (
        trial_type_upper in _ARTIFACT_EXACT
        or bool(tokens & _ARTIFACT_TOKENS)
        or any(sub in trial_type_upper for sub in _ARTIFACT_SUBSTRINGS)
    ):
        return 1

    if (
        trial_type_upper in _BACKGROUND_EXACT
        or bool(tokens & _BACKGROUND_TOKENS)
        or any(sub in trial_type_upper for sub in _BACKGROUND_SUBSTRINGS)
    ):
        return 2

    return -1


def parse_bids_events(tsv_path: str) -> pd.DataFrame:
    """
    Parse a BIDS `*_events.tsv` file with case-insensitive trial_type normalization.

    Returns DataFrame with columns:
    `['onset', 'duration', 'center', 'end', 'label', 'raw_trial_type']`.
    """
    df = pd.read_csv(tsv_path, sep="\t")
    cols_lower = {c.lower(): c for c in df.columns}

    onset_col = cols_lower.get("onset") or next(
        (c for c in df.columns if "onset" in c.lower()), df.columns[0]
    )
    dur_col = cols_lower.get("duration") or next(
        (c for c in df.columns if "duration" in c.lower()), None
    )
    type_col = (
        cols_lower.get("trial_type")
        or next(
            (
                c
                for c in df.columns
                if any(k in c.lower() for k in ("trial_type", "desc", "label"))
            ),
            None,
        )
    )

    onset_raw = pd.to_numeric(df[onset_col], errors="coerce")
    valid_onset = onset_raw.notna() & np.isfinite(onset_raw.to_numpy(dtype=np.float64))
    df = df.loc[valid_onset].reset_index(drop=True)
    onset = onset_raw.loc[valid_onset].reset_index(drop=True).astype(float)
    if dur_col is not None:
        duration = pd.to_numeric(df[dur_col], errors="coerce").fillna(0.0).clip(lower=0.0).astype(float)
    else:
        duration = pd.Series(0.0, index=df.index, dtype=float)

    if type_col is not None:
        raw_series = df[type_col].astype(str)
    else:
        raw_series = pd.Series("SSPE", index=df.index, dtype=str)

    normalized = raw_series.str.strip().str.upper()
    labels = normalized.map(_classify_trial_type).astype(int)

    out = pd.DataFrame(
        {
            "onset": onset,
            "duration": duration,
            "center": onset + duration / 2.0,
            "end": onset + duration,
            "label": labels,
            "raw_trial_type": raw_series.str.strip(),
        }
    )
    return out


def build_patient_split_manifest(
    train_dir: str,
    output_path: str = "splits/patient_split_manifest.json",
    test_size: float = 0.2,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Scan `train_dir` read-only for EDF + `*_events.tsv` pairs, group by canonical Patient_ID,
    stratify by cohort prefix (`SUB_` vs `sub_c_`) and burst-burden quantile, and write a
    patient-level outer test split + 5-fold StratifiedGroupKFold manifest JSON.
    """
    edf_files = deduplicate_edf_paths(train_dir)
    patient_records: dict[str, dict[str, Any]] = {}

    for edf_path in edf_files:
        stem = os.path.splitext(edf_path)[0]
        tsv_path = f"{stem}_events.tsv"
        if not os.path.exists(tsv_path):
            continue

        visit_meta = extract_visit_metadata(edf_path)
        pat_id = visit_meta["patient_id"]
        events = parse_bids_events(tsv_path)

        n_sspe = int((events["label"] == 0).sum())
        n_art = int((events["label"] == 1).sum())
        n_bg = int((events["label"] == 2).sum())
        n_non_sspe = int((events["label"] == 3).sum())

        if pat_id not in patient_records:
            cohort = "sub_c" if pat_id.lower().startswith("sub_c_") else "SUB"
            patient_records[pat_id] = {
                "patient_id": pat_id,
                "cohort": cohort,
                "edf_files": [],
                "tsv_files": [],
                "n_sspe": 0,
                "n_artifact": 0,
                "n_background": 0,
                "n_non_sspe": 0,
            }

        rec = patient_records[pat_id]
        rec["edf_files"].append(os.path.basename(edf_path))
        rec["tsv_files"].append(os.path.basename(tsv_path))
        rec["n_sspe"] += n_sspe
        rec["n_artifact"] += n_art
        rec["n_background"] += n_bg
        rec["n_non_sspe"] += n_non_sspe

    if len(patient_records) < 2:
        raise ValueError(
            f"Need at least 2 labeled patients in '{train_dir}' to build split manifest; "
            f"found {len(patient_records)}."
        )

    patients = sorted(patient_records.keys())
    pat_df = pd.DataFrame([patient_records[p] for p in patients])

    try:
        burden_q = pd.qcut(
            pat_df["n_sspe"].rank(method="first"),
            q=min(3, len(pat_df)),
            labels=False,
        )
    except ValueError:
        burden_q = pd.Series(0, index=pat_df.index)

    pat_df["stratum"] = pat_df["cohort"].astype(str) + "_q" + burden_q.astype(str)
    stratum_counts = pat_df["stratum"].value_counts()
    strat_labels = pat_df["stratum"].where(
        pat_df["stratum"].map(stratum_counts) >= 2,
        pat_df["cohort"],
    )
    cohort_counts = strat_labels.value_counts()
    if (cohort_counts < 2).any():
        strat_for_split = None
    else:
        strat_for_split = strat_labels.values

    idx_all = np.arange(len(patients))
    n_test_slots = max(1, int(np.floor(len(patients) * test_size)))
    if strat_for_split is not None and n_test_slots < len(np.unique(strat_for_split)):
        cohort_only_counts = pat_df["cohort"].value_counts()
        if not (cohort_only_counts < 2).any() and n_test_slots >= len(cohort_only_counts):
            strat_for_split = pat_df["cohort"].values
        else:
            strat_for_split = None

    if strat_for_split is not None and n_test_slots >= len(np.unique(strat_for_split)):
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_pos, test_pos = next(splitter.split(idx_all, strat_for_split))
    else:
        train_pos, test_pos = train_test_split(
            idx_all, test_size=test_size, random_state=seed, stratify=strat_for_split
        )

    train_patients = sorted(patients[i] for i in train_pos)
    test_patients = sorted(patients[i] for i in test_pos)

    train_df = pat_df.iloc[train_pos].reset_index(drop=True)
    effective_splits = min(n_splits, len(train_patients))
    folds: list[dict[str, Any]] = []

    if effective_splits >= 2:
        inner_strat = train_df["stratum"].values
        _, counts = np.unique(inner_strat, return_counts=True)
        if np.any(counts < effective_splits):
            inner_strat = train_df["cohort"].values
            _, counts_c = np.unique(inner_strat, return_counts=True)
            if np.any(counts_c < effective_splits):
                inner_strat = np.zeros(len(train_df), dtype=int)

        sgkf = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
        for fold_idx, (tr_idx, va_idx) in enumerate(
            sgkf.split(
                X=np.zeros(len(train_df)),
                y=inner_strat,
                groups=train_df["patient_id"].values,
            )
        ):
            folds.append(
                {
                    "fold": int(fold_idx),
                    "train_patients": sorted(train_df.iloc[tr_idx]["patient_id"].tolist()),
                    "val_patients": sorted(train_df.iloc[va_idx]["patient_id"].tolist()),
                }
            )
    else:
        folds.append(
            {
                "fold": 0,
                "train_patients": list(train_patients),
                "val_patients": list(train_patients),
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": int(seed),
        "test_size": float(test_size),
        "n_splits": int(effective_splits),
        "train_dir": os.path.abspath(train_dir),
        "total_patients": len(patients),
        "train_patients": train_patients,
        "test_patients": test_patients,
        "folds": folds,
        "patient_summary": patient_records,
    }

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def fast_block_max_sieve(
    data_uv: np.ndarray,
    window_samples: int = 2048,
    step_samples: int = 64,
    broken_uv: float = 2000.0,
    amp_threshold_uv: float = 120.0,
    flat_std_uv: float = 1e-6,
) -> np.ndarray:
    """
    O(N) block-max/min sliding-window sieve avoiding full (W, C, T) memory allocation.

    Partitions the recording into step_samples-sized blocks (K = window_samples // step_samples = 32
    blocks per window), filters out windows with >= 8 broken channels (> broken_uv), silence
    frames, sub-threshold amplitude frames, and stationary/flat segments (window_peak < q75 * 1.2).

    Returns
    -------
    start_indices : np.ndarray of int64
        Surviving window start sample indices.
    """
    n_channels, n_samples = data_uv.shape
    if n_samples < window_samples:
        return np.empty(0, dtype=np.int64)

    if window_samples % step_samples != 0:
        # Exact fallback for non-divisible step sizes
        num_windows = (n_samples - window_samples) // step_samples + 1
        survivors: list[int] = []
        for w in range(num_windows):
            s = w * step_samples
            win = data_uv[:, s : s + window_samples]
            max_ch = np.max(np.abs(win), axis=1)
            ptp_ch = np.ptp(win, axis=1)
            good = (max_ch <= broken_uv) & (ptp_ch > flat_std_uv)
            if int(np.sum(max_ch > broken_uv)) >= 8 or not np.any(good):
                continue
            if float(np.median(np.where(good, max_ch, 0.0))) < 5.0:
                continue
            if float(np.max(ptp_ch[good])) < amp_threshold_uv:
                continue
            env = np.median(np.abs(win[good]), axis=0)
            if float(np.max(env)) >= float(np.percentile(env, 75)) * 1.2:
                survivors.append(s)
        return np.asarray(survivors, dtype=np.int64)

    k_blocks = window_samples // step_samples
    n_blocks = n_samples // step_samples
    if n_blocks < k_blocks:
        return np.empty(0, dtype=np.int64)

    trimmed = np.nan_to_num(data_uv[:, : n_blocks * step_samples], nan=0.0, posinf=0.0, neginf=0.0)
    blocks = trimmed.reshape(n_channels, n_blocks, step_samples)

    blk_max = blocks.max(axis=2)                                # (C, B)
    blk_min = blocks.min(axis=2)                                # (C, B)
    blk_abs_max = np.maximum(np.abs(blk_max), np.abs(blk_min))  # (C, B)
    blk_med_abs = np.median(np.abs(blocks), axis=0)             # (B, step_samples)
    blk_env_q75_proxy = np.percentile(blk_med_abs, 75, axis=1)  # (B,)
    blk_env_peak = np.max(blk_med_abs, axis=1)                  # (B,)

    # Sliding views across blocks: O(N / step_samples) memory
    win_abs_max = sliding_window_view(blk_abs_max, window_shape=k_blocks, axis=1)  # (C, W, K)
    win_blk_max = sliding_window_view(blk_max, window_shape=k_blocks, axis=1)      # (C, W, K)
    win_blk_min = sliding_window_view(blk_min, window_shape=k_blocks, axis=1)      # (C, W, K)

    max_per_channel = np.swapaxes(win_abs_max.max(axis=2), 0, 1)                   # (W, C)
    ptp_per_channel = np.swapaxes(win_blk_max.max(axis=2) - win_blk_min.min(axis=2), 0, 1)

    broken_counts = np.sum(max_per_channel > broken_uv, axis=1)
    good_mask = (max_per_channel <= broken_uv) & (ptp_per_channel > flat_std_uv)

    valid_broken = broken_counts < 8
    valid_has_good = np.any(good_mask, axis=1)

    max_good_only = np.where(good_mask, max_per_channel, 0.0)
    median_peak_all = np.median(max_good_only, axis=1)
    valid_silence = median_peak_all >= 5.0

    ptp_good_only = np.where(good_mask, ptp_per_channel, 0.0)
    max_good_ptp = np.max(ptp_good_only, axis=1)
    valid_amp = max_good_ptp >= amp_threshold_uv

    win_env_proxy = sliding_window_view(blk_env_q75_proxy, window_shape=k_blocks)   # (W, K)
    win_env_peak = sliding_window_view(blk_env_peak, window_shape=k_blocks)         # (W, K)
    q75_val = np.percentile(win_env_proxy, 75, axis=1)
    window_peak = np.max(win_env_peak, axis=1)
    valid_nonstationary = window_peak >= (q75_val * 1.2)

    keep = valid_broken & valid_has_good & valid_silence & valid_amp & valid_nonstationary
    survivor_window_idxs = np.where(keep)[0].astype(np.int64)
    return survivor_window_idxs * int(step_samples)
