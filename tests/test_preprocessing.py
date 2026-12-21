"""Tests for sspe_core.preprocessing and sspe_core.utils."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from sspe_core.preprocessing import (
    build_patient_split_manifest,
    clean_channel_name,
    fast_block_max_sieve,
    parse_bids_events,
)
from sspe_core.utils import deduplicate_edf_paths, extract_visit_metadata


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("EEG T7-REF", "T3"),
        ("T7-LE", "T3"),
        ("T8-REF", "T4"),
        ("P7-AVG", "T5"),
        ("EEG P8-LE", "T6"),
        ("EEG FP1-REF", "Fp1"),
        ("FP2-LE", "Fp2"),
        ("EEG CZ-REF", "Cz"),
        ("  f3 -ref ", "F3"),
        ("C4-LE", "C4"),
    ],
)
def test_clean_channel_name_normalization(raw_name: str, expected: str) -> None:
    assert clean_channel_name(raw_name) == expected


def test_deduplicate_edf_paths_case_insensitive_windows(tmp_path: Path) -> None:
    # Directory scan on Windows matches both *.edf and *.EDF for the same NTFS file
    f1 = tmp_path / "SUB_1.EDF"
    f2 = tmp_path / "sub_c_2.edf"
    f1.write_bytes(b"EDF_HEADER_1")
    f2.write_bytes(b"EDF_HEADER_2")

    dedup_dir = deduplicate_edf_paths(str(tmp_path))
    assert len(dedup_dir) == 2
    assert {os.path.basename(p).lower() for p in dedup_dir} == {"sub_1.edf", "sub_c_2.edf"}

    # Explicit list with mixed-case duplicates pointing to the same path
    mixed_list = [
        str(tmp_path / "SUB_1.EDF"),
        str(tmp_path / "sub_1.edf"),
        str(tmp_path / "Sub_1.Edf"),
        str(tmp_path / "sub_c_2.EDF"),
        str(tmp_path / "sub_c_2.edf"),
    ]
    dedup_list = deduplicate_edf_paths(mixed_list)
    assert len(dedup_list) == 2


def test_parse_bids_events_mixed_case_classes(mixed_case_bids_tsv: Path) -> None:
    df = parse_bids_events(str(mixed_case_bids_tsv))
    assert list(df.columns) == ["onset", "duration", "center", "end", "label", "raw_trial_type"]

    by_raw = dict(zip(df["raw_trial_type"], df["label"]))
    assert by_raw["SSPE"] == 0
    assert by_raw["Radermecker"] == 0
    assert by_raw["BODY MOVEMENT"] == 1
    assert by_raw["ELECT. ARTIFACT"] == 1
    assert by_raw["Eye Blink"] == 1
    assert by_raw["Background"] == 2
    assert by_raw["BACKGROUND"] == 2

    assert np.allclose(df["center"], df["onset"] + df["duration"] / 2.0)
    assert np.allclose(df["end"], df["onset"] + df["duration"])


def test_fast_block_max_sieve_accuracy_and_shape(synthetic_eeg_19ch: dict[str, object]) -> None:
    clean = synthetic_eeg_19ch["clean"]
    dirty = synthetic_eeg_19ch["dirty"]
    fs = int(synthetic_eeg_19ch["fs"])
    burst_centers = synthetic_eeg_19ch["burst_centers_sec"]

    assert isinstance(clean, np.ndarray)
    assert isinstance(dirty, np.ndarray)

    starts = fast_block_max_sieve(clean, window_samples=2048, step_samples=64)
    assert starts.dtype == np.int64
    assert starts.ndim == 1
    assert len(starts) > 0
    assert np.all(starts % 64 == 0)
    assert np.all(starts + 2048 <= clean.shape[1])

    # Every embedded Radermecker burst center must be captured by at least one surviving window
    for c_sec in burst_centers:  # type: ignore[union-attr]
        c_samp = int(c_sec * fs)
        covered = np.any((starts <= c_samp) & (c_samp < starts + 2048))
        assert covered, f"Burst at {c_sec}s was missed by fast_block_max_sieve"

    # Dirty recording with 1 flatline + 1 broken channel (< 8 broken) must still survive
    starts_dirty = fast_block_max_sieve(dirty, window_samples=2048, step_samples=64)
    assert len(starts_dirty) > 0

    # >= 8 broken channels must be rejected completely
    many_broken = clean.copy()
    many_broken[:8, :] = 3000.0
    assert len(fast_block_max_sieve(many_broken, window_samples=2048, step_samples=64)) == 0

    # Stationary high-amplitude sine wave must be rejected by non-stationarity check
    t = np.arange(4096, dtype=np.float32) / float(fs)
    stationary = np.tile(200.0 * np.sin(2.0 * np.pi * 2.0 * t), (19, 1))
    assert len(fast_block_max_sieve(stationary, window_samples=2048, step_samples=64)) == 0

    # Short recording (< window_samples) returns empty array
    assert len(fast_block_max_sieve(clean[:, :1024], window_samples=2048, step_samples=64)) == 0

    # Non-divisible step_samples fallback path matches cleanly
    starts_odd = fast_block_max_sieve(clean, window_samples=2048, step_samples=65)
    assert starts_odd.dtype == np.int64
    assert len(starts_odd) > 0


def test_build_patient_split_manifest_synthetic_no_leakage(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    train_dir.mkdir()

    # Create 12 synthetic patients across SUB_ and sub_c_, including multi-visit BIDS sessions
    patients = [
        ("SUB_1", "SUB_1", 12),
        ("SUB_2", "SUB_2", 25),
        ("SUB_3", "SUB_3", 40),
        ("SUB_4", "SUB_4", 8),
        ("SUB_5", "SUB_5", 30),
        ("SUB_6", "SUB_6", 18),
        ("sub_c_1", "sub_c_1", 15),
        ("sub_c_2", "sub_c_2", 35),
        ("sub-09_ses-20250101", "sub-09", 10),
        ("sub-09_ses-20250215", "sub-09", 14),
        ("sub-10_ses-20250105", "sub-10", 22),
        ("sub-11_ses-20250301", "sub-11", 5),
        ("sub-12_ses-20250401", "sub-12", 28),
    ]

    for stem, _, n_sspe in patients:
        (train_dir / f"{stem}.edf").write_bytes(b"DUMMY_EDF")
        rows = ["onset\tduration\ttrial_type"]
        for i in range(n_sspe):
            rows.append(f"{i * 5.0:.1f}\t1.0\tSSPE")
        rows.append("100.0\t2.0\tBackground")
        (train_dir / f"{stem}_events.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Verify longitudinal BIDS grouping metadata
    meta = extract_visit_metadata(str(train_dir / "sub-09_ses-20250101.edf"))
    assert meta["patient_id"] == "sub-09"
    assert meta["visit_date"] == "2025-01-01"

    manifest_path = tmp_path / "splits" / "manifest.json"
    manifest = build_patient_split_manifest(
        train_dir=str(train_dir),
        output_path=str(manifest_path),
        test_size=0.25,
        n_splits=3,
        seed=42,
    )
    assert manifest_path.is_file()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_pats = set(loaded["train_patients"])
    test_pats = set(loaded["test_patients"])
    assert len(train_pats) > 0 and len(test_pats) > 0
    assert train_pats.isdisjoint(test_pats)
    assert "sub-09" in (train_pats | test_pats)
    # Multi-visit sub-09 must be grouped into a single patient record with 2 EDFs
    assert len(loaded["patient_summary"]["sub-09"]["edf_files"]) == 2

    all_val_pats: set[str] = set()
    for fold in loaded["folds"]:
        f_tr = set(fold["train_patients"])
        f_va = set(fold["val_patients"])
        assert f_tr.isdisjoint(f_va)
        assert f_tr.isdisjoint(test_pats)
        assert f_va.isdisjoint(test_pats)
        assert f_tr | f_va == train_pats
        all_val_pats |= f_va
    assert all_val_pats == train_pats


def test_build_patient_split_manifest_real_data_train_readonly(tmp_path: Path) -> None:
    data_train = Path("data/train")
    if not data_train.is_dir():
        pytest.skip("data/train directory not present")

    out_manifest = tmp_path / "real_manifest.json"
    manifest = build_patient_split_manifest(
        train_dir=str(data_train),
        output_path=str(out_manifest),
        test_size=0.2,
        n_splits=5,
        seed=42,
    )

    train_pats = set(manifest["train_patients"])
    test_pats = set(manifest["test_patients"])
    assert train_pats.isdisjoint(test_pats)
    assert manifest["total_patients"] == len(train_pats) + len(test_pats)

    seen_val: set[str] = set()
    for fold in manifest["folds"]:
        f_tr = set(fold["train_patients"])
        f_va = set(fold["val_patients"])
        assert f_tr.isdisjoint(f_va)
        assert f_tr.isdisjoint(test_pats)
        assert f_va.isdisjoint(test_pats)
        seen_val |= f_va
    assert seen_val == train_pats
