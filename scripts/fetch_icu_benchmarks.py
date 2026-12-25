"""Download and prepare Real Hospital ICU Continuous EEG Mimics (Helsinki NICU, Zenodo 4940267, CC-BY-4.0).

Fetches 16 real hospital ICU 19-channel 10-20 referential EEGs (256 Hz, Stevenson et al.,
Scientific Data 2019) covering two ultra-hard clinical SSPE mimic cohorts:
  1. Severe Hypoxic-Ischemic Encephalopathy (HIE / severe asphyxia, diffuse cerebral edema,
     burst-suppression / discontinuous slow-wave bursts) — 8 patients.
  2. Acute ICU CNS Infection (meningitis/sepsis), Stroke/Infarction, Hemorrhage & Cortical
     Anomaly with 3/3 unanimous neurologist-annotated electrographic seizures — 8 patients.

Outputs:
- `data/benchmarks/helsinki_icu/<eeg>.edf` + `<eeg>_events.tsv`
- `data/benchmarks/helsinki_icu/icu_manifest.json`
- `data/benchmarks/icu_mimics/README.md` (drop-in directory for optional credentialed TUH / BDSP I-CARE EDFs)

Does NOT alter existing `data/benchmarks/benchmark_manifest.json` (61-EEG locked suite).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.config import SignalConfig
from sspe_core.preprocessing import load_and_preprocess_edf

ZENODO_BASE = "https://zenodo.org/records/4940267/files/"
USER_AGENT = "SSPE-Transformer-ICU-Benchmark/1.0 (+https://zenodo.org/records/4940267)"

# 16 diverse, clinically severe hospital ICU EEGs (100% zero-shot unseen by sspe_transformer_v3.pth)
HELSINKI_ICU_TARGETS: tuple[tuple[str, str, str], ...] = (
    # Group 1: Severe Hypoxic-Ischemic Encephalopathy (HIE / Severe Asphyxia / Burst-Suppression & Edema)
    ("eeg10.edf", "ICU_HIE_Severe", "Severe asphyxia; diffuse bilateral cerebral edema"),
    ("eeg44.edf", "ICU_HIE_Severe", "Severe asphyxia; bilateral thalamic & corticospinal ischemia"),
    ("eeg51.edf", "ICU_HIE_Severe", "Severe asphyxia; corona radiata, basal ganglia, brainstem ischemia"),
    ("eeg53.edf", "ICU_HIE_Severe", "Severe asphyxia; discontinuous ICU background"),
    ("eeg56.edf", "ICU_HIE_Severe", "Severe asphyxia; bilateral basal ganglia & thalami ischemia"),
    ("eeg63.edf", "ICU_HIE_Severe", "Severe asphyxia; right MCA infarction & left thalamic ischemia"),
    ("eeg73.edf", "ICU_HIE_Severe", "Severe bilateral asphyxia; 3/3 unanimous ICU seizures"),
    ("eeg79.edf", "ICU_HIE_Severe", "Severe asphyxia + convulsions; basal ganglia/thalamus/pons ischemia"),
    # Group 2: Acute ICU Meningitis, Sepsis, Stroke/Infarction, Hemorrhage & Cortical Anomaly (3/3 seizures)
    ("eeg22.edf", "ICU_Infection_Stroke_Seizure", "Meningitis; bilateral frontal/parietal/occipital ischemia (3/3 sz)"),
    ("eeg69.edf", "ICU_Infection_Stroke_Seizure", "Sepsis; superior sagittal sinus thrombosis & subdural effusions (3/3 sz)"),
    ("eeg31.edf", "ICU_Infection_Stroke_Seizure", "Brain infarction & subarachnoid hemorrhage (3/3 sz)"),
    ("eeg7.edf", "ICU_Infection_Stroke_Seizure", "Right MCA & ACA infarction (3/3 sz)"),
    ("eeg4.edf", "ICU_Infection_Stroke_Seizure", "Bilateral watershed infarction & asphyxia (3/3 sz)"),
    ("eeg5.edf", "ICU_Infection_Stroke_Seizure", "Intraventricular & subarachnoid hemorrhage + convulsions (3/3 sz)"),
    ("eeg14.edf", "ICU_Infection_Stroke_Seizure", "Developmental cortical anomaly & microcephaly (3/3 sz)"),
    ("eeg9.edf", "ICU_Infection_Stroke_Seizure", "Mild/moderate asphyxia; left fronto-central seizures (3/3 sz)"),
)

ANNOTATION_FILES: tuple[str, ...] = (
    "clinical_information.csv",
    "annotations_2017_A_fixed.csv",
    "annotations_2017_B.csv",
    "annotations_2017_C.csv",
)


def _create_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("HEAD", "GET"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=6, pool_maxsize=6)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _download_file(filename: str, dst: Path, log: logging.Logger) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        log.info("  [SKIP] %s already exists (%.1f MB)", dst.name, dst.stat().st_size / (1024 * 1024))
        return dst
    url = f"{ZENODO_BASE}{filename}?download=1"
    tmp = dst.with_suffix(dst.suffix + ".part")
    with _create_session() as sess:
        with sess.get(url, stream=True, timeout=90) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
    os.replace(tmp, dst)
    log.info("  [OK]   %s downloaded (%.1f MB)", dst.name, dst.stat().st_size / (1024 * 1024))
    return dst


def _binary_runs_to_intervals(mask_1hz: np.ndarray) -> list[tuple[float, float]]:
    """Convert a 1-Hz boolean mask into contiguous `(onset_s, duration_s)` intervals."""
    if mask_1hz.size == 0 or not np.any(mask_1hz):
        return []
    padded = np.concatenate(([False], mask_1hz.astype(bool), [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(float(s), float(e - s)) for s, e in zip(starts, ends) if e > s]


def _build_bids_events_tsv(
    edf_stem: str,
    duration_sec: float,
    ann_dfs: list[pd.DataFrame],
    out_tsv: Path,
) -> dict[str, Any]:
    """Generate BIDS `_events.tsv` from 3-neurologist 1-Hz consensus seizure annotations."""
    # Columns in Helsinki annotation CSVs are patient ID strings ("1".."79")
    pat_num = "".join(ch for ch in edf_stem if ch.isdigit())
    n_sec = max(1, int(round(duration_sec)))
    votes = np.zeros(n_sec, dtype=np.int32)
    matched_raters = 0
    for df_a in ann_dfs:
        col_match = None
        for c in df_a.columns:
            if str(c).strip() == pat_num:
                col_match = c
                break
        if col_match is None:
            continue
        vals = pd.to_numeric(df_a[col_match], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
        L = min(len(vals), n_sec)
        votes[:L] += (vals[:L] > 0).astype(np.int32)
        matched_raters += 1

    consensus_sz = votes >= 2  # Majority/consensus >= 2 of 3 independent neurologists
    sz_intervals = _binary_runs_to_intervals(consensus_sz)
    bg_intervals = _binary_runs_to_intervals(~consensus_sz)

    rows: list[dict[str, Any]] = []
    for onset, dur in sz_intervals:
        rows.append({"onset": round(onset, 3), "duration": round(dur, 3), "trial_type": "SEIZURE_MIMIC"})
    for onset, dur in bg_intervals:
        if dur >= 4.0:
            rows.append({"onset": round(onset, 3), "duration": round(dur, 3), "trial_type": "BACKGROUND"})
    rows.sort(key=lambda r: float(r["onset"]))

    pd.DataFrame(rows, columns=["onset", "duration", "trial_type"]).to_csv(
        out_tsv, sep="\t", index=False
    )
    return {
        "n_seizure_intervals": len(sz_intervals),
        "total_seizure_sec": float(np.sum(consensus_sz)),
        "matched_raters": matched_raters,
    }


def _write_optional_icu_readme(icu_dir: Path) -> None:
    icu_dir.mkdir(parents=True, exist_ok=True)
    readme = """# Optional Credentialed ICU Periodic-Discharge Mimics Drop-In Folder

This folder accepts additional real hospital ICU `.edf` recordings from credentialed
clinical repositories (such as **Temple University Hospital TUEV/TUSZ** or **BDSP I-CARE**)
for zero-shot differential specificity evaluation.

## How to Use
1. Obtain authorized access from [NEDC/TUH](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
   or [BDSP I-CARE](https://bdsp.io/) under their respective Data Use Agreements.
2. Copy any 19-channel 10-20 `.edf` files (e.g., GPDs, LPDs, Burst Suppression, Status Epilepticus)
   into this folder (`data/benchmarks/icu_mimics/`).
3. Run:
   ```powershell
   .\\.venv\\Scripts\\python.exe scripts\\benchmark_icu_mimics.py --extra-edf-dir data/benchmarks/icu_mimics
   ```
   Every `.edf` in this folder will be evaluated zero-shot using `sspe_transformer_v3.pth`
   and the recording-level biophysical differential gate under Common Average Reference.
"""
    (icu_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch 16 Real Hospital ICU EEGs (Helsinki NICU, Zenodo 4940267).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-files", type=int, default=16)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("fetch_icu")

    out_dir = _REPO_ROOT / "data" / "benchmarks" / "helsinki_icu"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_optional_icu_readme(_REPO_ROOT / "data" / "benchmarks" / "icu_mimics")

    log.info("Downloading Helsinki ICU metadata & 3-neurologist consensus annotations...")
    for fn in ANNOTATION_FILES:
        _download_file(fn, out_dir / fn, log)

    ann_dfs = [
        pd.read_csv(out_dir / fn)
        for fn in ("annotations_2017_A_fixed.csv", "annotations_2017_B.csv", "annotations_2017_C.csv")
    ]

    targets = HELSINKI_ICU_TARGETS[: max(1, int(args.max_files))]
    log.info("Downloading %d real hospital ICU 19-ch EDFs from Zenodo 4940267 (CC-BY-4.0)...", len(targets))
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_download_file, edf_name, out_dir / edf_name, log) for edf_name, _, _ in targets]
        for fut in futs:
            fut.result()

    sig_cfg = SignalConfig(montage_mode="average")
    records: list[dict[str, Any]] = []
    for edf_name, subgroup, clinical_note in targets:
        edf_path = out_dir / edf_name
        tsv_path = edf_path.with_name(f"{edf_path.stem}_events.tsv")
        data_uv, meta = load_and_preprocess_edf(str(edf_path), cfg=sig_cfg)
        dur_sec = float(data_uv.shape[1]) / float(sig_cfg.fs)
        ev_stats = _build_bids_events_tsv(edf_path.stem, dur_sec, ann_dfs, tsv_path)
        rec_info = {
            "edf_path": str(edf_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "tsv_path": str(tsv_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "recording_id": f"icu_{edf_path.stem}",
            "subgroup": subgroup,
            "clinical_note": clinical_note,
            "duration_sec": round(dur_sec, 1),
            "orig_sfreq": float(meta.get("orig_sfreq", 256.0)),
            "interpolated_channels": list(meta.get("bad_channels", [])) if meta.get("interpolated") else [],
            "bad_channels": list(meta.get("bad_channels", [])),
            **ev_stats,
        }
        records.append(rec_info)
        log.info(
            "  [VERIFIED] %-9s | %-28s | %.0fs | sz_intervals=%d (%.0fs) | interp=%d",
            edf_name, subgroup, dur_sec, ev_stats["n_seizure_intervals"],
            ev_stats["total_seizure_sec"], len(rec_info["interpolated_channels"]),
        )
        del data_uv

    manifest = {
        "dataset": "Helsinki University Hospital NICU Continuous EEG (Stevenson et al., Scientific Data 2019)",
        "source_url": "https://zenodo.org/records/4940267",
        "license": "CC-BY-4.0",
        "zero_shot_unseen": True,
        "montage_mode": "average",
        "n_recordings": len(records),
        "records": records,
    }
    manifest_path = out_dir / "icu_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Saved verified ICU manifest (%d recordings) -> %s", len(records), manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
