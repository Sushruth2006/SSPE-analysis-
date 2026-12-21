"""Download and prepare PhysioNet Siena Epilepsy & EEGMMIDB Healthy Control benchmarks.

Creates:
- `data/benchmarks/siena_epilepsy/<EDF>` + `<stem>_events.tsv`
- `data/benchmarks/eegmmidb_controls/<EDF>` + `<stem>_events.tsv`
- `data/benchmarks/benchmark_manifest.json`

Supports resume/skip on existing files, HTTP retries, User-Agent headers, BIDS
`_events.tsv` generation with midnight wrap-around handling, and MNE EDF verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import mne
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Ensure repo root is importable when invoked as `python scripts/fetch_benchmarks.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.config import STANDARD_10_20
from sspe_core.preprocessing import clean_channel_name


SIENA_BASE_URL = "https://physionet.org/files/siena-scalp-eeg/1.0.0/"
EEGMMIDB_BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0/"
EEGMAT_BASE_URL = "https://physionet.org/files/eegmat/1.0.0/"
REPOD_DATASET_API_URL = (
    "https://repod.icm.edu.pl/api/datasets/:persistentId/"
    "?persistentId=doi:10.18150/repod.0107441"
)
REPOD_FILE_BASE_URL = "https://repod.icm.edu.pl/api/access/datafile/"
OPENNEURO_DS004504_BASE_URL = "https://s3.amazonaws.com/openneuro.org/ds004504/"

# OpenNeuro ds004504 (Miltiadous et al., Data 2023): 500 Hz 19-ch Nihon Kohden EEG
# Strict patient-disjoint split across Alzheimer's Disease (A), Frontotemporal Dementia (F),
# and age-matched Healthy Controls (C).
OPENNEURO_DEMENTIA_TARGETS: tuple[tuple[str, str, str], ...] = (
    # Alzheimer's Disease (Group A)
    ("sub-001", "ad", "train_control"),
    ("sub-002", "ad", "train_control"),
    ("sub-003", "ad", "train_control"),
    ("sub-004", "ad", "train_control"),
    ("sub-005", "ad", "train_control"),
    ("sub-006", "ad", "train_control"),
    ("sub-007", "ad", "train_control"),
    ("sub-008", "ad", "train_control"),
    ("sub-009", "ad", "test_control"),
    ("sub-010", "ad", "test_control"),
    ("sub-011", "ad", "test_control"),
    ("sub-012", "ad", "test_control"),
    ("sub-013", "ad", "test_control"),
    ("sub-014", "ad", "test_control"),
    # Frontotemporal Dementia (Group F)
    ("sub-066", "ftd", "train_control"),
    ("sub-067", "ftd", "train_control"),
    ("sub-068", "ftd", "train_control"),
    ("sub-069", "ftd", "train_control"),
    ("sub-070", "ftd", "train_control"),
    ("sub-071", "ftd", "train_control"),
    ("sub-072", "ftd", "test_control"),
    ("sub-073", "ftd", "test_control"),
    ("sub-074", "ftd", "test_control"),
    ("sub-075", "ftd", "test_control"),
    # Age-Matched Controls (Group C)
    ("sub-037", "ctrl", "train_control"),
    ("sub-038", "ctrl", "train_control"),
    ("sub-039", "ctrl", "train_control"),
    ("sub-040", "ctrl", "train_control"),
    ("sub-041", "ctrl", "test_control"),
    ("sub-042", "ctrl", "test_control"),
    ("sub-043", "ctrl", "test_control"),
    ("sub-044", "ctrl", "test_control"),
)

SIENA_CANDIDATE_PATIENTS: tuple[str, ...] = (
    "PN00", "PN01", "PN05", "PN06", "PN07", "PN09",
    "PN10", "PN11", "PN12", "PN13", "PN14", "PN16", "PN17",
)

EEGMMIDB_TRAIN_SUBJECTS: tuple[str, ...] = (
    "S001", "S002", "S003", "S004", "S005",
    "S009", "S010", "S011", "S012", "S013",
)
EEGMMIDB_TEST_SUBJECTS: tuple[str, ...] = (
    "S006", "S007", "S008", "S014", "S015", "S016",
)
EEGMMIDB_R03_SUBJECTS: tuple[str, ...] = ("S001", "S006")

EEGMAT_TRAIN_SUBJECTS: tuple[str, ...] = tuple(f"Subject{i:02d}" for i in range(0, 8))
EEGMAT_TEST_SUBJECTS: tuple[str, ...] = tuple(f"Subject{i:02d}" for i in range(8, 12))

REPOD_TRAIN_FILES: tuple[str, ...] = (
    "h01.edf", "h02.edf", "h03.edf", "h04.edf", "h05.edf", "h06.edf",
    "s01.edf", "s02.edf", "s03.edf", "s04.edf", "s05.edf", "s06.edf",
)
REPOD_TEST_FILES: tuple[str, ...] = (
    "h07.edf", "h08.edf", "s07.edf", "s08.edf",
)

USER_AGENT = "SSPE-Transformer-Benchmark-Fetcher/1.0 (+https://physionet.org)"

_TIME_RE = re.compile(r"(\d{1,2})[.:](\d{2})[.:](\d{2})")
_FILENAME_RE = re.compile(r"File\s*name\s*:\s*([^\s\r\n]+)", flags=re.IGNORECASE)
_REG_START_RE = re.compile(
    r"^\s*Registration\s*start\s*time\s*:\s*(.+)", flags=re.IGNORECASE | re.MULTILINE
)
_REG_END_RE = re.compile(
    r"^\s*Registration\s*end\s*time\s*:\s*(.+)", flags=re.IGNORECASE | re.MULTILINE
)
_SZ_START_RE = re.compile(
    r"^\s*(?:Seizure\s+)?Start\s*time\s*:\s*(.+)", flags=re.IGNORECASE | re.MULTILINE
)
_SZ_END_RE = re.compile(
    r"^\s*(?:Seizure\s+)?End\s*time\s*:\s*(.+)", flags=re.IGNORECASE | re.MULTILINE
)


def configure_logger(level: str = "INFO") -> logging.Logger:
    """Configure clean console logging for benchmark fetching."""
    log = logging.getLogger("fetch_benchmarks")
    log.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        )
        log.addHandler(handler)
    log.propagate = False
    return log


def create_http_session() -> requests.Session:
    """Build a requests.Session with retries and polite User-Agent headers."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("HEAD", "GET"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _hms_to_sec(text: str) -> int | None:
    """Extract first HH:MM:SS or HH.MM.SS timestamp in `text` as seconds since midnight."""
    m = _TIME_RE.search(text)
    if not m:
        return None
    hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    return hh * 3600 + mm * 60 + ss


def _normalize_siena_filename(raw_name: str, patient_records: list[str]) -> str | None:
    """Resolve typos like `PNO6-1.edf`, `PN01.edf`, or `PN11-.edf` against RECORDS."""
    base_name = os.path.basename(raw_name.strip())
    by_lower = {os.path.basename(r).lower(): r for r in patient_records}
    if base_name.lower() in by_lower:
        return by_lower[base_name.lower()]
    fixed_o = re.sub(r"^(PN)O(\d)", r"\g<1>0\2", base_name, flags=re.IGNORECASE)
    if fixed_o.lower() in by_lower:
        return by_lower[fixed_o.lower()]
    if len(patient_records) == 1:
        return patient_records[0]
    stem = os.path.splitext(base_name)[0].rstrip("-")
    for r in patient_records:
        if os.path.splitext(os.path.basename(r))[0].lower().startswith(stem.lower()):
            return r
    return None


def parse_siena_seizure_list(
    text: str,
    patient_id: str,
    patient_records: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """
    Parse a `Seizures-list-PNxx.txt` file into per-record seizure onset/duration dicts,
    handling Siena format quirks and midnight wrap-around.
    """
    blocks = re.split(r"(?=Seizure\s*n\s*\d+|File\s*name\s*:)", text, flags=re.IGNORECASE)
    file_reg_times: dict[str, tuple[int, int]] = {}
    parsed_by_record: dict[str, list[dict[str, Any]]] = {}
    last_record: str | None = None

    for block in blocks:
        if not block.strip():
            continue
        fn_match = _FILENAME_RE.search(block)
        if fn_match:
            rec_path = _normalize_siena_filename(fn_match.group(1), patient_records)
            if rec_path is not None:
                last_record = rec_path
        rec_path = last_record
        if rec_path is None:
            continue

        reg_s_m = _REG_START_RE.search(block)
        reg_e_m = _REG_END_RE.search(block)
        if reg_s_m and reg_e_m:
            rs = _hms_to_sec(reg_s_m.group(1))
            re_sec = _hms_to_sec(reg_e_m.group(1))
            if rs is not None and re_sec is not None:
                if re_sec < rs:
                    re_sec += 86400
                file_reg_times[rec_path] = (rs, re_sec)

        sz_s_m = _SZ_START_RE.search(block)
        sz_e_m = _SZ_END_RE.search(block)
        if not (sz_s_m and sz_e_m) or rec_path not in file_reg_times:
            continue

        sz_s = _hms_to_sec(sz_s_m.group(1))
        sz_e = _hms_to_sec(sz_e_m.group(1))
        if sz_s is None or sz_e is None:
            continue

        reg_start, reg_end = file_reg_times[rec_path]
        if sz_s < reg_start:
            sz_s += 86400
        if sz_e < sz_s:
            sz_e += 86400

        onset = float(sz_s - reg_start)
        duration = float(sz_e - sz_s)
        reg_dur = float(reg_end - reg_start)

        # Reject malformed timestamps outside recording bounds (e.g., typo in PN00-3)
        if onset < 0.0 or duration <= 0.0 or onset + duration > reg_dur + 5.0:
            continue

        parsed_by_record.setdefault(rec_path, []).append(
            {
                "patient_id": patient_id,
                "record": rec_path,
                "onset": onset,
                "duration": duration,
                "reg_duration_sec": reg_dur,
            }
        )

    return parsed_by_record


def head_content_length(
    session: requests.Session,
    url: str,
    timeout: float = 15.0,
) -> int:
    """Return remote Content-Length in bytes via HTTP HEAD, or -1 if unavailable."""
    try:
        resp = session.head(url, timeout=timeout, allow_redirects=True)
        if resp.status_code == 200:
            return int(resp.headers.get("Content-Length", -1))
    except Exception:
        pass
    return -1


def download_file_with_resume(
    session: requests.Session,
    url: str,
    dest_path: Path,
    log: logging.Logger,
    expected_bytes: int = -1,
    chunk_size: int = 1024 * 512,
) -> Path:
    """
    Download `url` to `dest_path` with skip-if-complete, `.part` HTTP Range resume,
    and clean progress logging.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if expected_bytes <= 0:
        expected_bytes = head_content_length(session, url)

    if dest_path.exists():
        cur_size = dest_path.stat().st_size
        if expected_bytes > 0 and cur_size == expected_bytes:
            log.info("Skip existing (verified %.2f MB): %s", cur_size / 1e6, dest_path.name)
            return dest_path
        if expected_bytes <= 0 and cur_size > 0:
            log.info("Skip existing (%.2f MB): %s", cur_size / 1e6, dest_path.name)
            return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    max_attempts = 4
    for attempt in range(1, max_attempts + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        headers: dict[str, str] = {}
        mode = "wb"
        if existing > 0 and (expected_bytes <= 0 or existing < expected_bytes):
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"

        try:
            with session.get(url, headers=headers, stream=True, timeout=(15, 60)) as resp:
                if resp.status_code == 416 and expected_bytes > 0 and existing == expected_bytes:
                    part_path.replace(dest_path)
                    return dest_path
                resp.raise_for_status()
                if resp.status_code == 200 and mode == "ab":
                    # Server ignored Range header; restart clean
                    existing = 0
                    mode = "wb"

                total_bytes = expected_bytes
                if total_bytes <= 0:
                    cl = int(resp.headers.get("Content-Length", 0))
                    total_bytes = existing + cl if cl > 0 else -1

                downloaded = existing
                last_pct_logged = -10
                with open(part_path, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if total_bytes > 0:
                            pct = int((downloaded * 100) / total_bytes)
                            if pct >= last_pct_logged + 25:
                                last_pct_logged = pct
                                log.info(
                                    "  %s: %3d%% (%.1f / %.1f MB)",
                                    dest_path.name,
                                    min(pct, 100),
                                    downloaded / 1e6,
                                    total_bytes / 1e6,
                                )

            final_size = part_path.stat().st_size
            if expected_bytes > 0 and final_size != expected_bytes:
                raise IOError(
                    f"Incomplete download for {dest_path.name}: {final_size} != {expected_bytes}"
                )
            part_path.replace(dest_path)
            log.info("Downloaded %.2f MB -> %s", final_size / 1e6, dest_path.name)
            return dest_path
        except Exception as exc:
            log.warning(
                "Attempt %d/%d failed for %s: %s",
                attempt,
                max_attempts,
                dest_path.name,
                exc,
            )
            if attempt == max_attempts:
                raise
            time.sleep(2.0 * attempt)

    return dest_path


def verify_edf_channel_compatibility(edf_path: Path) -> dict[str, Any]:
    """
    Verify EDF readability with `mne.io.read_raw_edf(..., preload=False)` and check
    19-channel 10-20 mapping (both direct `clean_channel_name` and dot-stripped).
    """
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR")
    try:
        sfreq = float(raw.info["sfreq"])
        n_times = int(raw.n_times)
        duration_sec = float(raw.times[-1]) if n_times > 0 else 0.0
        ch_names = list(raw.ch_names)

        direct_mapped = {clean_channel_name(c): c for c in ch_names}
        stripped_mapped = {clean_channel_name(c.rstrip(".")): c for c in ch_names}

        missing_direct = [ch for ch in STANDARD_10_20 if ch not in direct_mapped]
        missing_stripped = [ch for ch in STANDARD_10_20 if ch not in stripped_mapped]

        annotations = [
            {
                "onset": float(ann["onset"]),
                "duration": float(ann["duration"]),
                "description": str(ann["description"]),
            }
            for ann in raw.annotations
        ]
    finally:
        raw.close()

    return {
        "sfreq_hz": sfreq,
        "n_times": n_times,
        "duration_sec": round(duration_sec, 4),
        "n_channels": len(ch_names),
        "compatible_10_20_direct": len(missing_direct) == 0,
        "compatible_10_20_dot_stripped": len(missing_stripped) == 0,
        "requires_dot_strip": len(missing_direct) > 0 and len(missing_stripped) == 0,
        "missing_direct": missing_direct,
        "missing_dot_stripped": missing_stripped,
        "n_edf_annotations": len(annotations),
        "annotations": annotations,
    }


def write_siena_events_tsv(
    edf_path: Path,
    seizures: list[dict[str, Any]],
    duration_sec: float,
    buffer_sec: float = 60.0,
) -> tuple[Path, list[dict[str, Any]]]:
    """
    Validate seizure intervals against `[0, raw.times[-1]]`, compute distant
    `INTERICTAL_BACKGROUND` intervals, and write BIDS `<stem>_events.tsv`.
    """
    rows: list[dict[str, Any]] = []
    excluded: list[tuple[float, float]] = []

    for sz in seizures:
        onset = max(0.0, float(sz["onset"]))
        end = min(duration_sec, onset + float(sz["duration"]))
        dur = end - onset
        if onset >= duration_sec or dur <= 0.0:
            continue
        rows.append(
            {
                "onset": round(onset, 4),
                "duration": round(dur, 4),
                "trial_type": "EPILEPTIC_SEIZURE",
            }
        )
        excluded.append((max(0.0, onset - buffer_sec), min(duration_sec, end + buffer_sec)))

    if not rows:
        raise ValueError(f"No valid in-bounds seizures for {edf_path.name} (dur={duration_sec:.2f}s)")

    # Merge excluded seizure + buffer zones to carve clean interictal background segments
    excluded.sort()
    merged: list[tuple[float, float]] = []
    for s, e in excluded:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    cursor = 0.0
    for s, e in merged:
        if s - cursor >= 10.0:
            rows.append(
                {
                    "onset": round(cursor, 4),
                    "duration": round(s - cursor, 4),
                    "trial_type": "INTERICTAL_BACKGROUND",
                }
            )
        cursor = max(cursor, e)
    if duration_sec - cursor >= 10.0:
        rows.append(
            {
                "onset": round(cursor, 4),
                "duration": round(duration_sec - cursor, 4),
                "trial_type": "INTERICTAL_BACKGROUND",
            }
        )

    rows.sort(key=lambda r: float(r["onset"]))
    tsv_path = edf_path.with_name(f"{edf_path.stem}_events.tsv")
    pd.DataFrame(rows, columns=["onset", "duration", "trial_type"]).to_csv(
        tsv_path, sep="\t", index=False
    )
    return tsv_path, rows


def write_eegmmidb_events_tsv(
    edf_path: Path,
    run_code: str,
    edf_info: dict[str, Any],
) -> tuple[Path, list[dict[str, Any]]]:
    """Write BIDS `<stem>_events.tsv` for EEGMMIDB R01/R02/R03 labeling BACKGROUND & MOVEMENT."""
    duration_sec = float(edf_info["duration_sec"])
    anns = edf_info.get("annotations", [])
    rows: list[dict[str, Any]] = []

    if run_code == "R03" and anns:
        for ann in anns:
            onset = max(0.0, float(ann["onset"]))
            end = min(duration_sec, onset + float(ann["duration"]))
            dur = end - onset
            if dur <= 0.0:
                continue
            desc = str(ann["description"]).strip().upper()
            trial_type = "MOVEMENT" if desc in ("T1", "T2") else "BACKGROUND"
            rows.append(
                {
                    "onset": round(onset, 4),
                    "duration": round(dur, 4),
                    "trial_type": trial_type,
                }
            )

    if not rows:
        rows.append(
            {
                "onset": 0.0,
                "duration": round(duration_sec, 4),
                "trial_type": "BACKGROUND",
            }
        )

    rows.sort(key=lambda r: float(r["onset"]))
    tsv_path = edf_path.with_name(f"{edf_path.stem}_events.tsv")
    pd.DataFrame(rows, columns=["onset", "duration", "trial_type"]).to_csv(
        tsv_path, sep="\t", index=False
    )
    return tsv_path, rows


def fetch_siena_benchmarks(
    session: requests.Session,
    out_dir: Path,
    log: logging.Logger,
    n_patients: int = 4,
) -> list[dict[str, Any]]:
    """Discover, select smallest seizure-bearing Siena EDFs across distinct patients, and fetch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Fetching Siena RECORDS from %s", SIENA_BASE_URL)
    records_resp = session.get(SIENA_BASE_URL + "RECORDS", timeout=20)
    records_resp.raise_for_status()
    all_records = [r.strip() for r in records_resp.text.splitlines() if r.strip()]

    by_patient: dict[str, list[str]] = {}
    for rec in all_records:
        pat = rec.split("/")[0]
        if pat in SIENA_CANDIDATE_PATIENTS:
            by_patient.setdefault(pat, []).append(rec)

    def _fetch_patient_seizures(pat: str) -> dict[str, list[dict[str, Any]]]:
        url = f"{SIENA_BASE_URL}{pat}/Seizures-list-{pat}.txt"
        try:
            r = session.get(url, timeout=15)
            if r.status_code != 200:
                return {}
            return parse_siena_seizure_list(r.text, pat, by_patient.get(pat, []))
        except Exception as exc:
            log.warning("Failed seizure list for %s: %s", pat, exc)
            return {}

    seizure_map: dict[str, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_fetch_patient_seizures, sorted(by_patient.keys())):
            seizure_map.update(res)

    candidates = sorted(seizure_map.keys())
    log.info("Checking Content-Length for %d seizure-bearing Siena EDFs...", len(candidates))

    def _head_rec(rec: str) -> tuple[int, str]:
        cl = head_content_length(session, SIENA_BASE_URL + rec)
        return (cl, rec)

    with ThreadPoolExecutor(max_workers=6) as pool:
        sized = list(pool.map(_head_rec, candidates))

    # Keep 1 smallest valid seizure-bearing EDF per distinct patient
    best_per_patient: dict[str, tuple[int, str]] = {}
    for cl, rec in sized:
        if cl <= 0:
            continue
        pat = rec.split("/")[0]
        if pat not in best_per_patient or cl < best_per_patient[pat][0]:
            best_per_patient[pat] = (cl, rec)

    selected = sorted(best_per_patient.values(), key=lambda x: x[0])[:n_patients]
    total_mb = sum(cl for cl, _ in selected) / 1e6
    log.info(
        "Selected %d smallest distinct-patient Siena EDFs (%.2f MB total): %s",
        len(selected),
        total_mb,
        [rec for _, rec in selected],
    )

    # Split: alternating smallest-to-largest so train & test both span sizes cleanly
    # With 4 patients: index 0, 2 -> train_epilepsy (train_mimic); index 1, 3 -> test_epilepsy
    entries: list[dict[str, Any]] = []
    for idx, (cl, rec) in enumerate(selected):
        pat = rec.split("/")[0]
        split = "train_epilepsy" if (idx % 2 == 0 or (n_patients >= 5 and idx == n_patients - 1)) else "test_epilepsy"
        role = "train_mimic" if split == "train_epilepsy" else "test_epilepsy"
        dest_edf = out_dir / os.path.basename(rec)
        download_file_with_resume(session, SIENA_BASE_URL + rec, dest_edf, log, expected_bytes=cl)

        edf_info = verify_edf_channel_compatibility(dest_edf)
        tsv_path, ev_rows = write_siena_events_tsv(
            dest_edf, seizure_map[rec], edf_info["duration_sec"]
        )
        n_sz = sum(1 for r in ev_rows if r["trial_type"] == "EPILEPTIC_SEIZURE")
        n_bg = sum(1 for r in ev_rows if r["trial_type"] == "INTERICTAL_BACKGROUND")
        entries.append(
            {
                "dataset": "siena_scalp_eeg",
                "patient_id": pat,
                "remote_path": rec,
                "edf_path": dest_edf.relative_to(_REPO_ROOT).as_posix(),
                "events_tsv_path": tsv_path.relative_to(_REPO_ROOT).as_posix(),
                "size_mb": round(dest_edf.stat().st_size / 1e6, 3),
                "split": split,
                "role": role,
                "n_seizures": n_sz,
                "n_interictal_bg": n_bg,
                "seizures": [r for r in ev_rows if r["trial_type"] == "EPILEPTIC_SEIZURE"],
                **{k: v for k, v in edf_info.items() if k != "annotations"},
            }
        )

    return entries


def fetch_eegmmidb_controls(
    session: requests.Session,
    out_dir: Path,
    log: logging.Logger,
) -> list[dict[str, Any]]:
    """Download 18 small EDFs across S001-S008 (R01, R02 + R03 for S001/S006) & verify."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets: list[tuple[str, str, str]] = []
    for sub in EEGMMIDB_TRAIN_SUBJECTS:
        targets.append((sub, "R01", "train_control"))
        targets.append((sub, "R02", "train_control"))
        if sub in EEGMMIDB_R03_SUBJECTS:
            targets.append((sub, "R03", "train_control"))
    for sub in EEGMMIDB_TEST_SUBJECTS:
        targets.append((sub, "R01", "test_control"))
        targets.append((sub, "R02", "test_control"))
        if sub in EEGMMIDB_R03_SUBJECTS:
            targets.append((sub, "R03", "test_control"))

    log.info("Fetching %d EEGMMIDB healthy control EDFs...", len(targets))
    entries: list[dict[str, Any]] = []
    for sub, run, split in targets:
        fname = f"{sub}{run}.edf"
        remote = f"{sub}/{fname}"
        dest_edf = out_dir / fname
        download_file_with_resume(session, EEGMMIDB_BASE_URL + remote, dest_edf, log)

        edf_info = verify_edf_channel_compatibility(dest_edf)
        tsv_path, ev_rows = write_eegmmidb_events_tsv(dest_edf, run, edf_info)
        n_mv = sum(1 for r in ev_rows if r["trial_type"] == "MOVEMENT")
        n_bg = sum(1 for r in ev_rows if r["trial_type"] == "BACKGROUND")
        entries.append(
            {
                "dataset": "eegmmidb",
                "patient_id": sub,
                "run": run,
                "remote_path": remote,
                "edf_path": dest_edf.relative_to(_REPO_ROOT).as_posix(),
                "events_tsv_path": tsv_path.relative_to(_REPO_ROOT).as_posix(),
                "size_mb": round(dest_edf.stat().st_size / 1e6, 3),
                "split": split,
                "n_movement_events": n_mv,
                "n_background_events": n_bg,
                **{k: v for k, v in edf_info.items() if k != "annotations"},
            }
        )

    return entries


def write_background_events_tsv(
    edf_path: Path,
    duration_sec: float,
    trial_type: str = "BACKGROUND",
) -> tuple[Path, list[dict[str, Any]]]:
    """Write a BIDS `_events.tsv` marking the full non-SSPE recording as `trial_type`."""
    rows = [
        {
            "onset": 0.0,
            "duration": round(max(1.0, float(duration_sec)), 3),
            "trial_type": trial_type,
        }
    ]
    tsv_path = edf_path.with_name(f"{edf_path.stem}_events.tsv")
    pd.DataFrame(rows, columns=["onset", "duration", "trial_type"]).to_csv(
        tsv_path, sep="\t", index=False
    )
    return tsv_path, rows


def fetch_eegmat_controls(
    session: requests.Session,
    out_dir: Path,
    log: logging.Logger,
) -> list[dict[str, Any]]:
    """Download PhysioNet EEGMAT (500 Hz, 19-ch 10-20 rest + mental arithmetic) & verify."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets: list[tuple[str, str, str]] = []
    for sub in EEGMAT_TRAIN_SUBJECTS:
        targets.append((sub, "1", "train_control"))
        targets.append((sub, "2", "train_control"))
    for sub in EEGMAT_TEST_SUBJECTS:
        targets.append((sub, "1", "test_control"))
        targets.append((sub, "2", "test_control"))

    log.info("Fetching %d PhysioNet EEGMAT 19-ch EDFs...", len(targets))
    entries: list[dict[str, Any]] = []
    for sub, cond, split in targets:
        fname = f"{sub}_{cond}.edf"
        dest_edf = out_dir / fname
        download_file_with_resume(session, EEGMAT_BASE_URL + fname, dest_edf, log)
        edf_info = verify_edf_channel_compatibility(dest_edf)
        if not edf_info["compatible_10_20_dot_stripped"]:
            log.warning("Skipping %s: missing 10-20 channels %s", fname, edf_info["missing_dot_stripped"])
            continue
        tsv_path, _ = write_background_events_tsv(dest_edf, edf_info["duration_sec"], "BACKGROUND")
        entries.append(
            {
                "dataset": "physionet_eegmat",
                "patient_id": f"EEGMAT_{sub}",
                "condition": "rest" if cond == "1" else "mental_arithmetic",
                "remote_path": fname,
                "edf_path": dest_edf.relative_to(_REPO_ROOT).as_posix(),
                "events_tsv_path": tsv_path.relative_to(_REPO_ROOT).as_posix(),
                "size_mb": round(dest_edf.stat().st_size / 1e6, 3),
                "split": split,
                **{k: v for k, v in edf_info.items() if k != "annotations"},
            }
        )
    return entries


def fetch_repod_clinical(
    session: requests.Session,
    out_dir: Path,
    log: logging.Logger,
) -> list[dict[str, Any]]:
    """Download RepOD 19-ch 250 Hz clinical neuropsychiatric EEG (schizophrenia + controls)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Fetching RepOD clinical 19-ch EEG metadata (doi:10.18150/repod.0107441)...")
    resp = session.get(REPOD_DATASET_API_URL, timeout=20)
    resp.raise_for_status()
    files_meta = resp.json()["data"]["latestVersion"]["files"]
    id_by_name = {
        f["dataFile"]["filename"].lower(): (int(f["dataFile"]["id"]), int(f["dataFile"].get("filesize", -1)))
        for f in files_meta
    }

    targets: list[tuple[str, str]] = (
        [(fn, "train_control") for fn in REPOD_TRAIN_FILES]
        + [(fn, "test_control") for fn in REPOD_TEST_FILES]
    )
    log.info("Fetching %d RepOD 19-ch clinical EDFs (schizophrenia + matched controls)...", len(targets))
    entries: list[dict[str, Any]] = []
    for fname, split in targets:
        key = fname.lower()
        if key not in id_by_name:
            log.warning("RepOD file %s not found in metadata; skipping.", fname)
            continue
        file_id, fsize = id_by_name[key]
        dest_edf = out_dir / fname
        download_file_with_resume(
            session, f"{REPOD_FILE_BASE_URL}{file_id}", dest_edf, log, expected_bytes=fsize
        )
        edf_info = verify_edf_channel_compatibility(dest_edf)
        if not edf_info["compatible_10_20_dot_stripped"]:
            log.warning("Skipping %s: missing 10-20 channels %s", fname, edf_info["missing_dot_stripped"])
            continue
        cohort_tag = "schizophrenia" if key.startswith("s") else "healthy_control"
        tsv_path, _ = write_background_events_tsv(dest_edf, edf_info["duration_sec"], "BACKGROUND")
        entries.append(
            {
                "dataset": "repod_clinical_19ch",
                "patient_id": f"REPOD_{os.path.splitext(fname)[0].upper()}",
                "clinical_group": cohort_tag,
                "remote_path": f"datafile/{file_id}/{fname}",
                "edf_path": dest_edf.relative_to(_REPO_ROOT).as_posix(),
                "events_tsv_path": tsv_path.relative_to(_REPO_ROOT).as_posix(),
                "size_mb": round(dest_edf.stat().st_size / 1e6, 3),
                "split": split,
                **{k: v for k, v in edf_info.items() if k != "annotations"},
            }
        )
    return entries


def fetch_openneuro_dementia(
    session: requests.Session,
    out_dir: Path,
    log: logging.Logger,
) -> list[dict[str, Any]]:
    """
    Download OpenNeuro ds004504 (Miltiadous et al. 2023) 19-ch 500 Hz clinical EEG
    (Alzheimer's Disease, Frontotemporal Dementia, and age-matched Healthy Controls),
    convert EEGLAB `.set` -> standard `.edf` via MNE/edfio (removing temporary `.set`),
    and generate BIDS `_events.tsv`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info(
        "Fetching %d OpenNeuro ds004504 clinical dementia/control EEGs (AD + FTD + Controls)...",
        len(OPENNEURO_DEMENTIA_TARGETS),
    )

    # Fetch participants.tsv once for Age / Gender / MMSE provenance metadata
    meta_by_sub: dict[str, dict[str, str]] = {}
    try:
        resp = session.get(OPENNEURO_DS004504_BASE_URL + "participants.tsv", timeout=20)
        if resp.status_code == 200:
            lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
            if len(lines) > 1:
                hdr = lines[0].split("\t")
                for ln in lines[1:]:
                    parts = ln.split("\t")
                    if len(parts) >= len(hdr):
                        row_d = dict(zip(hdr, parts))
                        meta_by_sub[row_d["participant_id"]] = row_d
    except Exception as exc:
        log.warning("Could not fetch ds004504 participants.tsv (%s); continuing without metadata.", exc)

    group_label_map = {
        "ad": "alzheimers_disease",
        "ftd": "frontotemporal_dementia",
        "ctrl": "healthy_control",
    }

    entries: list[dict[str, Any]] = []
    for sub, prefix, split in OPENNEURO_DEMENTIA_TARGETS:
        edf_name = f"{prefix}_{sub}.edf"
        dest_edf = out_dir / edf_name
        remote_rel = f"{sub}/eeg/{sub}_task-eyesclosed_eeg.set"
        if not dest_edf.exists() or dest_edf.stat().st_size == 0:
            tmp_set = out_dir / f"{prefix}_{sub}.set"
            try:
                download_file_with_resume(
                    session, OPENNEURO_DS004504_BASE_URL + remote_rel, tmp_set, log
                )
                mne.set_log_level("ERROR")
                raw = mne.io.read_raw_eeglab(str(tmp_set), preload=True, verbose="ERROR")
                try:
                    mne.export.export_raw(
                        str(dest_edf), raw, fmt="edf", overwrite=True, verbose="ERROR"
                    )
                finally:
                    raw.close()
            finally:
                if tmp_set.exists():
                    try:
                        tmp_set.unlink()
                    except OSError:
                        pass
        else:
            log.info("Skip existing (%.2f MB): %s", dest_edf.stat().st_size / 1e6, dest_edf.name)

        edf_info = verify_edf_channel_compatibility(dest_edf)
        if not edf_info["compatible_10_20_dot_stripped"]:
            log.warning(
                "Skipping %s: missing 10-20 channels %s",
                edf_name,
                edf_info["missing_dot_stripped"],
            )
            continue

        tsv_path, _ = write_background_events_tsv(dest_edf, edf_info["duration_sec"], "BACKGROUND")
        sub_meta = meta_by_sub.get(sub, {})
        entries.append(
            {
                "dataset": "openneuro_ds004504",
                "patient_id": f"DS004504_{prefix.upper()}_{sub}",
                "clinical_group": group_label_map[prefix],
                "age": sub_meta.get("Age", ""),
                "sex": sub_meta.get("Gender", ""),
                "mmse": sub_meta.get("MMSE", ""),
                "remote_path": remote_rel,
                "edf_path": dest_edf.relative_to(_REPO_ROOT).as_posix(),
                "events_tsv_path": tsv_path.relative_to(_REPO_ROOT).as_posix(),
                "size_mb": round(dest_edf.stat().st_size / 1e6, 3),
                "split": split,
                **{k: v for k, v in edf_info.items() if k != "annotations"},
            }
        )
    return entries


def build_benchmark_manifest(
    siena_entries: list[dict[str, Any]],
    eegmmidb_entries: list[dict[str, Any]],
    manifest_path: Path,
    eegmat_entries: list[dict[str, Any]] | None = None,
    repod_entries: list[dict[str, Any]] | None = None,
    openneuro_dementia_entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble and save `benchmark_manifest.json` with exact split assignments."""
    eegmat_entries = eegmat_entries or []
    repod_entries = repod_entries or []
    openneuro_dementia_entries = openneuro_dementia_entries or []
    all_entries = (
        siena_entries
        + eegmmidb_entries
        + eegmat_entries
        + repod_entries
        + openneuro_dementia_entries
    )
    splits: dict[str, list[str]] = {
        "train_epilepsy": [],
        "test_epilepsy": [],
        "train_control": [],
        "test_control": [],
    }
    for entry in all_entries:
        splits[entry["split"]].append(entry["edf_path"])

    manifest: dict[str, Any] = {
        "schema_version": "1.2",
        "standard_10_20": list(STANDARD_10_20),
        "splits": splits,
        "summary": {
            "siena_files": len(siena_entries),
            "siena_total_mb": round(sum(e["size_mb"] for e in siena_entries), 3),
            "siena_total_seizures": sum(e["n_seizures"] for e in siena_entries),
            "eegmmidb_files": len(eegmmidb_entries),
            "eegmmidb_total_mb": round(sum(e["size_mb"] for e in eegmmidb_entries), 3),
            "eegmat_files": len(eegmat_entries),
            "eegmat_total_mb": round(sum(e["size_mb"] for e in eegmat_entries), 3),
            "repod_files": len(repod_entries),
            "repod_total_mb": round(sum(e["size_mb"] for e in repod_entries), 3),
            "openneuro_dementia_files": len(openneuro_dementia_entries),
            "openneuro_dementia_total_mb": round(
                sum(e["size_mb"] for e in openneuro_dementia_entries), 3
            ),
        },
        "recordings": all_entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch public 19-ch 10-20 EEG benchmarks (Siena, EEGMMIDB, EEGMAT, RepOD, OpenNeuro ds004504)."
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="data/benchmarks",
        help="Root directory for downloaded benchmark datasets and manifest.",
    )
    parser.add_argument(
        "--n-siena",
        type=int,
        default=10,
        help="Number of smallest distinct-patient Siena EDFs to download (default 10).",
    )
    parser.add_argument("--skip-eegmat", action="store_true", help="Skip PhysioNet EEGMAT download.")
    parser.add_argument("--skip-repod", action="store_true", help="Skip RepOD clinical 19-ch EEG download.")
    parser.add_argument(
        "--skip-openneuro-dementia",
        action="store_true",
        help="Skip OpenNeuro ds004504 (AD + FTD + Controls) download.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    log = configure_logger(args.log_level)
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = _REPO_ROOT / out_root

    session = create_http_session()
    siena_entries = fetch_siena_benchmarks(
        session, out_root / "siena_epilepsy", log, n_patients=args.n_siena
    )
    eegmmidb_entries = fetch_eegmmidb_controls(
        session, out_root / "eegmmidb_controls", log
    )
    eegmat_entries = (
        [] if args.skip_eegmat else fetch_eegmat_controls(session, out_root / "eegmat_controls", log)
    )
    repod_entries = (
        [] if args.skip_repod else fetch_repod_clinical(session, out_root / "repod_clinical", log)
    )
    openneuro_dementia_entries = (
        []
        if args.skip_openneuro_dementia
        else fetch_openneuro_dementia(session, out_root / "openneuro_dementia", log)
    )
    manifest_path = out_root / "benchmark_manifest.json"
    manifest = build_benchmark_manifest(
        siena_entries,
        eegmmidb_entries,
        manifest_path,
        eegmat_entries=eegmat_entries,
        repod_entries=repod_entries,
        openneuro_dementia_entries=openneuro_dementia_entries,
    )
    log.info(
        "Wrote manifest %s | Siena: %d (%.1f MB, %d seizures) | EEGMMIDB: %d (%.1f MB) | EEGMAT: %d (%.1f MB) | RepOD: %d (%.1f MB) | OpenNeuro AD/FTD: %d (%.1f MB)",
        manifest_path,
        manifest["summary"]["siena_files"],
        manifest["summary"]["siena_total_mb"],
        manifest["summary"]["siena_total_seizures"],
        manifest["summary"]["eegmmidb_files"],
        manifest["summary"]["eegmmidb_total_mb"],
        manifest["summary"]["eegmat_files"],
        manifest["summary"]["eegmat_total_mb"],
        manifest["summary"]["repod_files"],
        manifest["summary"]["repod_total_mb"],
        manifest["summary"]["openneuro_dementia_files"],
        manifest["summary"]["openneuro_dementia_total_mb"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
