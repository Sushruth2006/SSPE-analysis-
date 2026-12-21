"""Shared utilities: seeding, structured logging, path deduplication, and ID/visit metadata."""

from __future__ import annotations

import datetime as dt
import glob
import logging
import os
import random
import re
from typing import Any, Sequence

import numpy as np
import torch


_BIDS_SUB_SES_RE = re.compile(
    r"^(sub-[A-Za-z0-9]+)(?:_ses-(\d{8}))?",
    flags=re.IGNORECASE,
)


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def configure_logging(
    level: int | str = logging.INFO,
    log_file: str | None = None,
    name: str = "sspe_core",
) -> logging.Logger:
    """Configure and return a structured logger without duplicating handlers."""
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        abs_log = os.path.abspath(log_file)
        existing_files = {
            os.path.abspath(getattr(h, "baseFilename", ""))
            for h in logger.handlers
            if isinstance(h, logging.FileHandler)
        }
        if abs_log not in existing_files:
            parent = os.path.dirname(abs_log)
            if parent:
                os.makedirs(parent, exist_ok=True)
            file_handler = logging.FileHandler(abs_log, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def deduplicate_edf_paths(paths_or_dir: str | Sequence[str]) -> list[str]:
    """Deduplicate EDF paths case-insensitively (Windows NTFS safe) and sort."""
    if isinstance(paths_or_dir, (str, os.PathLike)):
        directory = os.fspath(paths_or_dir)
        candidates = glob.glob(os.path.join(directory, "*.edf")) + glob.glob(
            os.path.join(directory, "*.EDF")
        )
    else:
        candidates = [os.fspath(p) for p in paths_or_dir]

    unique: dict[str, str] = {}
    for path in candidates:
        key = os.path.abspath(path).lower()
        if key not in unique:
            unique[key] = os.path.abspath(path)
    return sorted(unique.values(), key=lambda p: os.path.basename(p).lower())


def extract_patient_id(filepath: str) -> str:
    """Extract recording/patient identifier from filepath using os.path.splitext."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    if stem.lower().endswith("_events"):
        stem = stem[: -len("_events")]
    return stem


def _format_meas_date(meas_date: Any) -> str | None:
    """Convert MNE raw.info['meas_date'] into an ISO-8601 string if present."""
    if meas_date is None:
        return None
    if isinstance(meas_date, dt.datetime):
        return meas_date.isoformat()
    if isinstance(meas_date, dt.date):
        return meas_date.isoformat()
    if isinstance(meas_date, (tuple, list)) and len(meas_date) >= 1:
        try:
            sec = float(meas_date[0])
            usec = float(meas_date[1]) if len(meas_date) > 1 else 0.0
            parsed = dt.datetime.fromtimestamp(sec + usec * 1e-6, tz=dt.timezone.utc)
            return parsed.isoformat()
        except Exception:
            return None
    if isinstance(meas_date, (int, float)):
        try:
            return dt.datetime.fromtimestamp(float(meas_date), tz=dt.timezone.utc).isoformat()
        except Exception:
            return None
    return str(meas_date)


def extract_visit_metadata(filepath: str, raw: Any = None) -> dict[str, Any]:
    """Parse canonical Patient_ID and visit date from BIDS filename and/or EDF meas_date."""
    recording_id = extract_patient_id(filepath)
    match = _BIDS_SUB_SES_RE.match(recording_id)

    patient_id = recording_id
    session_id: str | None = None
    visit_date: str | None = None

    if match and match.group(2):
        # BIDS longitudinal naming: sub-<ID>_ses-<YYYYMMDD>
        patient_id = match.group(1)
        session_id = match.group(2)
        try:
            visit_date = dt.datetime.strptime(session_id, "%Y%m%d").date().isoformat()
        except ValueError:
            visit_date = session_id

    meas_date_iso: str | None = None
    if raw is not None and hasattr(raw, "info"):
        meas_date_iso = _format_meas_date(raw.info.get("meas_date"))
        if visit_date is None and meas_date_iso is not None:
            visit_date = meas_date_iso[:10]

    return {
        "patient_id": patient_id,
        "recording_id": recording_id,
        "session_id": session_id,
        "visit_date": visit_date,
        "meas_date": meas_date_iso,
    }
