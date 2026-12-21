"""Tests for sspe_core.storage (WaveformStore lazy ZipFile & float32 sharding)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from sspe_core.storage import WaveformStore, load_cohort_models, save_cohort_models


def test_waveform_store_float32_sharded_roundtrip(tmp_path: Path) -> None:
    store_dir = tmp_path / "waveforms"
    rng = np.random.default_rng(12)

    # Provide float64 arrays to confirm save_all casts down to float32
    w_p1_a = rng.normal(0.0, 10.0, size=(19, 2048)).astype(np.float64)
    w_p1_b = rng.normal(0.0, 12.0, size=(19, 2048)).astype(np.float64)
    w_p2_a = rng.normal(0.0, 8.0, size=(19, 2048)).astype(np.float64)

    waveforms = {
        "SUB_1_12.500": w_p1_a,
        "SUB_1_20.250": w_p1_b,
        "SUB_2_5.000": w_p2_a,
    }

    with WaveformStore(str(store_dir)) as store:
        shards = store.save_all(waveforms)
        assert len(shards) == 2
        assert (store_dir / "index.parquet").is_file()

    with WaveformStore(str(store_dir)) as reader:
        assert set(reader.list_burst_ids()) == set(waveforms.keys())
        assert set(reader.list_burst_ids("SUB_1")) == {"SUB_1_12.500", "SUB_1_20.250"}

        loaded_1 = reader.get_waveform("SUB_1_12.500")
        assert loaded_1 is not None
        assert loaded_1.dtype == np.float32
        assert np.allclose(loaded_1, w_p1_a.astype(np.float32), atol=1e-6)

        pat2_waves = reader.get_patient_waveforms("SUB_2")
        assert list(pat2_waves.keys()) == ["SUB_2_5.000"]
        assert pat2_waves["SUB_2_5.000"].dtype == np.float32
        assert np.allclose(pat2_waves["SUB_2_5.000"], w_p2_a.astype(np.float32), atol=1e-6)

        assert reader.get_waveform("NONEXISTENT_999.000") is None

        # Per-patient incremental shard write
        w_p3 = rng.normal(0.0, 5.0, size=(19, 2048)).astype(np.float64)
        reader.save_patient_waveforms("SUB_3", {"SUB_3_1.000": w_p3})
        assert "SUB_3_1.000" in reader.list_burst_ids("SUB_3")
        assert reader.get_waveform("SUB_3_1.000") is not None


def test_waveform_store_lazy_zipfile_read_real_npz() -> None:
    npz_path = Path("burst_waveforms.npz")
    if not npz_path.is_file():
        pytest.skip("burst_waveforms.npz not present in workspace")

    t0 = time.perf_counter()
    with WaveformStore(str(npz_path)) as store:
        assert store.is_legacy_npz is True
        all_ids = store.list_burst_ids()
        assert len(all_ids) >= 5
        sample_ids = all_ids[:5]
        loaded = [store.get_waveform(bid) for bid in sample_ids]
    elapsed = time.perf_counter() - t0

    assert all(arr is not None and arr.dtype == np.float32 and arr.shape[0] == 19 for arr in loaded)
    assert elapsed < 0.5, f"Lazy ZipFile read of 5 bursts took {elapsed:.3f}s (expected < 0.5s)"


def test_cohort_models_joblib_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "cohort_models.joblib"
    payload = {"cluster_order": ["A", "B", "C"], "phys_mean": np.array([1.0, 2.0])}
    saved = save_cohort_models(payload, path=str(path))
    reloaded = load_cohort_models(saved)
    assert reloaded["cluster_order"] == ["A", "B", "C"]
    assert np.allclose(reloaded["phys_mean"], np.array([1.0, 2.0]))
