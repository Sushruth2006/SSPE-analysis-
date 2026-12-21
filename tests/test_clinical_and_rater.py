"""Unit tests for Upgrade B (clinical metadata linkage + zero-PII guard) and Upgrade C (inter-rater kappa)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_upgrade_b_clinical_linkage_and_zero_pii_guard() -> None:
    mod = _load_script("scripts/link_clinical_metadata.py", "link_clinical_metadata")
    rng = np.random.default_rng(7)
    n = 40
    stage_num = np.repeat([1, 2, 3, 3], 10)
    pat_u = pd.DataFrame(
        {
            "Base_Patient_ID": [f"P{i:03d}" for i in range(n)],
            "Clinical_Jabbour_Stage": [
                "Stage I (Early)" if s == 1 else ("Stage II (Classic)" if s == 2 else "Stage III (Severe)")
                for s in stage_num
            ],
            "Aperiodic_1f_Exponent": 3.8 - 0.5 * stage_num + rng.normal(0, 0.15, n),
            "Suppression_Ratio_SR": 10.0 + 18.0 * stage_num + rng.normal(0, 3.0, n),
            "Peak_to_Peak_uV": 800.0 - 150.0 * stage_num + rng.normal(0, 40.0, n),
            "Inter_Burst_Interval_s": 5.5 + 0.8 * stage_num + rng.normal(0, 0.3, n),
            "Periodicity_Index_PI": 65.0 + rng.normal(0, 5.0, n),
            "Bilateral_Synchrony_BSI": 0.55 + rng.normal(0, 0.08, n),
            "CWT_Delta_PLV": 0.27 + rng.normal(0, 0.04, n),
            "Sample_Entropy_Cz": 0.40 + 0.10 * stage_num + rng.normal(0, 0.05, n),
            "PAC_Patient_Pooled_MI": 0.0003 + rng.normal(0, 0.00005, n),
            "Recording_Stereotypy_R": 0.45 + rng.normal(0, 0.10, n),
        }
    )
    clin = pd.DataFrame(
        {
            "Base_Patient_ID": pat_u["Base_Patient_ID"],
            "Clinical_Jabbour_Stage_True": stage_num,
            "MRI_White_Matter_Grade": stage_num - 1,
        }
    )
    res = mod.run_linkage(pat_u, clin)
    assert res["n_merged_patients"] == n
    assert res["eeg_vs_bedside_stage_quadratic_kappa"] == 1.0
    assert res["severe_bedside_stage_roc_auc"]["Aperiodic_1f_Exponent"] > 0.90

    # Zero-PII guard must reject accidental Patient_Name / MRN columns
    clin_pii = clin.copy()
    clin_pii["Patient_Name"] = "REDACTED"
    with pytest.raises(ValueError, match="Zero-PII Guard"):
        mod.run_linkage(pat_u, clin_pii)


def test_upgrade_c_interrater_kappa_ac1_and_bootstrap_ci() -> None:
    mod = _load_script("scripts/compute_interrater_kappa.py", "compute_interrater_kappa")
    rng = np.random.default_rng(123)
    g1s, g2s = [], []
    for _ in range(12):
        y1 = (rng.random(200) < 0.15).astype(np.int32)
        y2 = y1.copy()
        flips = rng.random(200) < 0.03
        y2[flips] = 1 - y2[flips]
        g1s.append(y1)
        g2s.append(y2)
    m = mod._agreement_metrics(np.concatenate(g1s), np.concatenate(g2s))
    lo, hi = mod._cluster_bootstrap_kappa_ci(g1s, g2s, n_boot=300, seed=42)
    assert 0.75 < m["cohen_kappa"] < 0.96
    assert m["gwet_ac1"] > 0.90
    assert lo <= m["cohen_kappa"] <= hi

    # Event F1 tolerance check
    ev1 = pd.DataFrame({"center": [10.0, 20.0, 30.0], "label": [0, 0, 0]})
    ev2 = pd.DataFrame({"center": [10.8, 20.4, 50.0], "label": [0, 0, 0]})
    f1 = mod._event_f1_tolerance(ev1, ev2, tol_sec=1.5, target_label=0)
    assert abs(f1 - (2.0 / 3.0)) < 1e-6
