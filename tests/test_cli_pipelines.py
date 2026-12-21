"""Tests for evalmetric.py matching/calibration metrics and CLI --help entrypoints."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evalmetric
from sspe_core.preprocessing import parse_bids_events


def test_evalmetric_sspe_filtering_and_strict_one_to_one_matching(
    mixed_case_bids_tsv: Path,
) -> None:
    events_df = parse_bids_events(str(mixed_case_bids_tsv))
    sspe_df = events_df[events_df["label"] == 0].reset_index(drop=True)
    art_df = events_df[events_df["label"] == 1].reset_index(drop=True)
    bg_df = events_df[events_df["label"] == 2].reset_index(drop=True)

    # mixed_case_bids_tsv has 2 SSPE/Radermecker rows (2.0..3.5s, 48.0..49.6s),
    # 3 artifact rows (26.0..27.2, 32.0..32.8, 40.0..41.0), 2 background rows (10.0..12.0, 18.0..21.0)
    assert len(sspe_df) == 2
    assert len(art_df) == 3
    assert len(bg_df) == 2

    # Two duplicate predictions near the first SSPE burst (2.0..3.5s), one near the second (at onset - tol edge),
    # one false positive inside BODY MOVEMENT (26.5s), one inside Background (10.8s), one unlabeled (70.0s)
    preds = [
        {"true_burst_time": 2.75, "conf": 0.95},
        {"true_burst_time": 3.10, "conf": 0.85},   # duplicate near GT #0 -> must count as FP, NOT 2nd TP!
        {"true_burst_time": 47.00, "conf": 0.80},  # within [48.0 - 1.5, 49.6 + 1.5]
        {"true_burst_time": 26.50, "conf": 0.70},  # inside ARTIFACT
        {"true_burst_time": 10.80, "conf": 0.65},  # inside BACKGROUND
        {"true_burst_time": 70.00, "conf": 0.60},  # unlabeled
    ]

    match = evalmetric._match_predictions_to_events(preds, sspe_df, art_df, bg_df, tol_sec=1.5)
    assert match["tp"] == 2
    assert match["fn"] == 0
    assert match["fp"] == 4
    assert match["fp_in_artifact"] == 1
    assert match["fp_in_background"] == 1
    assert match["fp_unlabeled"] == 2
    recall = match["tp"] / (match["tp"] + match["fn"])
    assert recall <= 1.0


def test_evalmetric_calibration_ece_brier_temp_scaling_paz_and_fpr_hr() -> None:
    rng = np.random.default_rng(42)
    n = 90
    y_true = np.repeat(np.array([0, 1, 2], dtype=np.int64), n // 3)

    # Construct slightly overconfident logits (high scale -> T* > 1.0 expected)
    logits = np.zeros((n, 3), dtype=np.float32)
    for i, lbl in enumerate(y_true):
        logits[i, lbl] = 4.0
        logits[i] += rng.normal(0.0, 1.4, size=3).astype(np.float32)

    # Inject explicit PAZ examples with p_sspe in [0.40, 0.60)
    logits[0] = np.array([0.1, -0.1, -2.0], dtype=np.float32)
    logits[35] = np.array([0.0, 0.05, -2.0], dtype=np.float32)

    probs = evalmetric.softmax_np(logits, temperature=1.0)
    cal = evalmetric.compute_calibration_and_paz(
        y_true=y_true,
        logits=logits,
        probs=probs,
        threshold=0.40,
        paz_low=0.40,
        paz_high=0.60,
        n_bins=15,
    )

    assert cal["n_samples"] == n
    assert 0.0 <= cal["ece"] <= 1.0
    assert 0.0 <= cal["brier_score"] <= 1.0
    assert cal["nll_multiclass"] > 0.0
    assert cal["fitted_temperature"] > 0.05
    assert cal["nll_calibrated"] <= cal["nll_multiclass"] + 1e-6
    assert 0.0 <= cal["aurc"] <= 1.0
    assert cal["paz"]["paz_range"] == [0.40, 0.60]
    assert cal["paz"]["paz_zone"]["count"] >= 2

    # Verify patient-level FPR/hr and bounded sensitivity
    events_df = pd.DataFrame(
        {
            "onset": [10.0, 30.0, 50.0],
            "duration": [1.0, 1.0, 2.0],
            "center": [10.5, 30.5, 51.0],
            "end": [11.0, 31.0, 52.0],
            "label": [0, 1, 2],
            "raw_trial_type": ["SSPE", "ELECT. ARTIFACT", "BACKGROUND"],
        }
    )
    sieve_records = [
        {"true_burst_time": 10.5, "conf": 0.90},
        {"true_burst_time": 10.7, "conf": 0.85},  # within NMS refractory 2.5s -> merged
        {"true_burst_time": 30.5, "conf": 0.75},  # FP in artifact
    ]
    evt_probs = np.array([[0.90, 0.05, 0.05], [0.75, 0.20, 0.05], [0.05, 0.10, 0.85]], dtype=np.float32)
    pat_rec = {
        "patient_id": "SUB_TEST",
        "evt_y_true": np.array([0, 1, 2], dtype=np.int64),
        "evt_probs": evt_probs,
        "recordings": [
            {
                "duration_sec": 1800.0,  # 0.5 hours -> 1 FP = 2.0 FPR/hr
                "events_df": events_df,
                "sieve_records": sieve_records,
                "labeled_df": events_df,
                "evt_probs": evt_probs,
            }
        ],
    }
    pm = evalmetric._compute_patient_metrics(pat_rec, threshold=0.40, tol_sec=1.5, refractory_sec=2.5)
    assert pm["tp"] == 1
    assert pm["fp"] == 1
    assert pm["fn"] == 0
    assert pm["sensitivity"] == pytest.approx(1.0)
    assert pm["fpr_per_hr"] == pytest.approx(2.0)


@pytest.mark.parametrize("script_name", ["train.py", "compneuro.py", "evalmetric.py"])
def test_cli_scripts_help_exit_zero(script_name: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / script_name
    assert script_path.is_file(), f"Missing CLI script {script_path}"

    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} --help failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()
