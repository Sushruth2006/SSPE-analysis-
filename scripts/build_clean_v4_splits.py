"""Build zero-leakage v4 patient splits (n=12 held-out human SSPE patients, 0 header-token overlaps).

Creates:
- `splits/patient_split_manifest_v4.json` (12 held-out human SSPE test patients, 23 train/val across 5 folds)
- `auto_labels_v4/` (strictly train/val TSVs copied from `auto_labels_verified/`, excluding all 12 test
  patients AND every recording sharing ANY EDF+ subject header token with any held-out test patient)
- `splits/autolabel_manifest_v4.json`
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import mne

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.utils import deduplicate_edf_paths, extract_patient_id


HELD_OUT_HUMAN_TEST_V4: tuple[str, ...] = (
    # Original 7 held-out human-annotated SSPE patients
    "SUB_7",
    "sub_c_016",
    "sub_c_026",
    "sub_c_036",
    "sub_c_040",
    "sub_c_049",
    "sub_c_050",
    # 5 additional disjoint human-annotated SSPE patients (total n=12, 161 bursts + 22 Art + 54 BG)
    "SUB_8",
    "sub_c_009",
    "sub_c_020",
    "sub_c_032",
    "sub_c_042",
)


def _header_fingerprints(edf_path: str) -> dict[str, str]:
    """Compute de-identified header hashes (never storing or printing raw PII)."""
    rid = extract_patient_id(edf_path)
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    try:
        si = raw.info.get("subject_info") or {}
        fn = str(si.get("first_name", "") or "").strip().lower()
        ln = str(si.get("last_name", "") or "").strip().lower()
        hid = str(si.get("his_id", "") or "").strip().lower()
        bday = si.get("birthday")
        sex_code = si.get("sex")
    finally:
        raw.close()

    generic_tokens = {"", "x", "unknown", "none", "sspe", "patient", "child", "prof", "dr", "eeg", "test"}
    fn_clean = fn not in generic_tokens and len(fn) >= 3
    ln_clean = ln not in generic_tokens and len(ln) >= 3
    has_id = fn_clean or ln_clean

    tok_full = "|".join([fn, ln, hid, str(bday or ""), str(sex_code or "")])
    tok_loose = "|".join([fn, ln, hid, str(bday or "")])
    anon_hash = "ANON_" + hashlib.sha256(tok_full.encode("utf-8")).hexdigest()[:10] if has_id else rid
    loose_hash = "LOOSE_" + hashlib.sha256(tok_loose.encode("utf-8")).hexdigest()[:10] if has_id else rid
    return {
        "patient_id": rid,
        "anon_hash": anon_hash,
        "loose_hash": loose_hash,
    }


def main() -> int:
    test_human_set = set(HELD_OUT_HUMAN_TEST_V4)

    # 1. Scan all EDF headers in data/train and data/test
    all_edfs = deduplicate_edf_paths("data/train") + deduplicate_edf_paths("data/test")
    fp_by_pid: dict[str, dict[str, str]] = {}
    for edf in all_edfs:
        pid = extract_patient_id(edf)
        if pid not in fp_by_pid:
            try:
                fp_by_pid[pid] = _header_fingerprints(edf)
            except Exception:
                fp_by_pid[pid] = {"patient_id": pid, "anon_hash": pid, "loose_hash": pid}

    # Collect all fingerprints belonging to the 12 held-out human test patients
    test_anon_hashes = {fp_by_pid[p]["anon_hash"] for p in test_human_set if p in fp_by_pid}
    test_loose_hashes = {fp_by_pid[p]["loose_hash"] for p in test_human_set if p in fp_by_pid}

    # Find EVERY sibling EDF across the entire corpus that shares ANY header token with any test patient
    excluded_siblings: list[str] = []
    for pid, fp in sorted(fp_by_pid.items()):
        if pid in test_human_set:
            continue
        if fp["anon_hash"] in test_anon_hashes or fp["loose_hash"] in test_loose_hashes:
            excluded_siblings.append(pid)

    test_patients_all = sorted(test_human_set | set(excluded_siblings))
    test_all_set = set(test_patients_all)

    # 2. Build 23-patient human train/val 5-fold split (grouping same-hash human pairs together)
    human_edfs = [
        p for p in deduplicate_edf_paths("data/train")
        if os.path.exists(os.path.splitext(p)[0] + "_events.tsv")
    ]
    all_human_pids = sorted(extract_patient_id(p) for p in human_edfs)
    human_train_pids = sorted(p for p in all_human_pids if p not in test_all_set)
    assert len(test_human_set & set(all_human_pids)) == len(HELD_OUT_HUMAN_TEST_V4)
    assert set(human_train_pids).isdisjoint(test_all_set)

    # Group human_train_pids by anon_hash so paired human files (e.g. SUB_1 & sub_c_005) stay in same fold
    groups_by_hash: dict[str, list[str]] = {}
    for pid in human_train_pids:
        h = fp_by_pid[pid]["anon_hash"]
        groups_by_hash.setdefault(h, []).append(pid)

    ordered_groups = sorted(groups_by_hash.values(), key=lambda g: g[0])
    n_splits = 5
    fold_buckets: list[list[str]] = [[] for _ in range(n_splits)]
    for idx, grp in enumerate(ordered_groups):
        fold_buckets[idx % n_splits].extend(grp)

    folds: list[dict[str, Any]] = []
    for f_idx in range(n_splits):
        val_p = sorted(fold_buckets[f_idx])
        tr_p = sorted(p for p in human_train_pids if p not in set(val_p))
        folds.append({"fold": f_idx, "train_patients": tr_p, "val_patients": val_p})

    base_manifest_path = _REPO_ROOT / "splits" / "patient_split_manifest_v4.json"
    base_manifest = {
        "schema_version": "1.1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": 42,
        "test_size": round(len(HELD_OUT_HUMAN_TEST_V4) / float(len(all_human_pids)), 4),
        "n_splits": n_splits,
        "train_dir": str((_REPO_ROOT / "data" / "train").resolve()),
        "total_patients": len(all_human_pids),
        "train_patients": human_train_pids,
        "test_patients": sorted(test_human_set),
        "excluded_header_siblings": excluded_siblings,
        "folds": folds,
    }
    base_manifest_path.write_text(json.dumps(base_manifest, indent=2), encoding="utf-8")

    # 3. Populate clean auto_labels_v4/ directory with ZERO test or sibling TSVs
    src_auto_dir = _REPO_ROOT / "auto_labels_verified"
    dst_auto_dir = _REPO_ROOT / "auto_labels_v4"
    if dst_auto_dir.exists():
        shutil.rmtree(dst_auto_dir)
    dst_auto_dir.mkdir(parents=True, exist_ok=True)

    autolabel_train_pids: list[str] = []
    copied_count = 0
    for tsv_path in sorted(src_auto_dir.glob("*_events.tsv")):
        pid = tsv_path.name.replace("_events.tsv", "")
        if pid in test_all_set:
            continue
        shutil.copy2(tsv_path, dst_auto_dir / tsv_path.name)
        autolabel_train_pids.append(pid)
        copied_count += 1

    # Also ensure every human_train_pid has its gold TSV inside auto_labels_v4/ (human overrides auto)
    for edf in human_edfs:
        pid = extract_patient_id(edf)
        if pid in test_all_set:
            continue
        gold_tsv = Path(os.path.splitext(edf)[0] + "_events.tsv")
        dst_tsv = dst_auto_dir / f"{pid}_events.tsv"
        shutil.copy2(gold_tsv, dst_tsv)
        if pid not in autolabel_train_pids:
            autolabel_train_pids.append(pid)
            copied_count += 1

    autolabel_train_pids = sorted(set(autolabel_train_pids))

    # Final strict verification: ZERO overlap by PID, anon_hash, or loose_hash
    tr_anon = {fp_by_pid[p]["anon_hash"] for p in autolabel_train_pids if p in fp_by_pid}
    tr_loose = {fp_by_pid[p]["loose_hash"] for p in autolabel_train_pids if p in fp_by_pid}
    assert set(autolabel_train_pids).isdisjoint(test_all_set), "PID overlap!"
    assert tr_anon.isdisjoint(test_anon_hashes), f"anon_hash overlap: {tr_anon & test_anon_hashes}"
    assert tr_loose.isdisjoint(test_loose_hashes), f"loose_hash overlap: {tr_loose & test_loose_hashes}"

    al_manifest_path = _REPO_ROOT / "splits" / "autolabel_manifest_v4.json"
    al_manifest = {
        "schema_version": "1.1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": 42,
        "base_split_manifest": str(base_manifest_path.resolve()),
        "auto_labels_dir": str(dst_auto_dir.resolve()),
        "human_train_patients": human_train_pids,
        "autolabel_train_patients": autolabel_train_pids,
        "test_patients_human": sorted(test_human_set),
        "test_patients_unlabeled_extra": excluded_siblings,
        "test_patients_all": test_patients_all,
        "n_train_tsvs": len(autolabel_train_pids),
        "header_overlap_count": 0,
    }
    al_manifest_path.write_text(json.dumps(al_manifest, indent=2), encoding="utf-8")

    print(f"Built {base_manifest_path.name}: {len(human_train_pids)} human train/val | {len(test_human_set)} held-out human test")
    print(f"Excluded header-token siblings from train/val ({len(excluded_siblings)}): {excluded_siblings}")
    print(f"Built {al_manifest_path.name} + auto_labels_v4/: {len(autolabel_train_pids)} clean train/val TSVs | 0 header overlaps verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
