"""Lazy sharded float32 waveform storage, legacy ZipFile reader, and joblib cohort model persistence."""

from __future__ import annotations

import os
import threading
import zipfile
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from numpy.lib import format as np_format


class WaveformStore:
    """
    Unified waveform reader/writer supporting:
    1. Per-patient float32 sharded archives (`waveforms/<Patient_ID>.npz` + `index.parquet`)
    2. Lazy selective reads from legacy monolithic `burst_waveforms.npz` via `zipfile.ZipFile`
       (never loading the full ~932 MB archive into memory).
    """

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        self.is_legacy_npz = self.path.lower().endswith(".npz") and os.path.isfile(self.path)
        self._zip_file: zipfile.ZipFile | None = None
        self._zip_names: set[str] | None = None
        self._zip_lock = threading.Lock()
        self._index_df: pd.DataFrame | None = None
        self._bid_to_shard: dict[str, str] = {}
        self._pat_to_shard: dict[str, str] = {}

        if self.is_legacy_npz:
            self._zip_file = zipfile.ZipFile(self.path, mode="r")
            self._zip_names = set(self._zip_file.namelist())
        else:
            index_path = os.path.join(self.path, "index.parquet")
            if os.path.isfile(index_path):
                self._index_df = pd.read_parquet(index_path)
                self._rebuild_lookup_caches()

    def _rebuild_lookup_caches(self) -> None:
        if self._index_df is None or self._index_df.empty:
            self._bid_to_shard = {}
            self._pat_to_shard = {}
            return
        self._bid_to_shard = dict(
            zip(self._index_df["Burst_ID"].astype(str), self._index_df["shard_file"].astype(str))
        )
        dedup_p = self._index_df.drop_duplicates(subset=["Patient_ID"], keep="last")
        self._pat_to_shard = dict(
            zip(dedup_p["Patient_ID"].astype(str), dedup_p["shard_file"].astype(str))
        )

    def __enter__(self) -> WaveformStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if self._zip_file is not None:
            with self._zip_lock:
                if self._zip_file is not None:
                    self._zip_file.close()
                    self._zip_file = None

    @staticmethod
    def _atomic_write_parquet(df: pd.DataFrame, path: str) -> None:
        tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            df.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def _atomic_savez_compressed(path: str, arrays: Mapping[str, np.ndarray]) -> None:
        tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}.npz"
        try:
            np.savez_compressed(tmp_path, **arrays)
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def _patient_from_burst_id(burst_id: str) -> str:
        # Burst_ID convention: "<Patient_ID>_<Timestamp_s:.3f>"
        if "_" in burst_id:
            return burst_id.rsplit("_", 1)[0]
        return burst_id

    @staticmethod
    def _sanitize_shard_name(patient_id: str) -> str:
        safe = "".join(c if (c.isalnum() or c in ("-", "_", ".")) else "_" for c in patient_id)
        return f"{safe}.npz"

    def save_patient_waveforms(
        self,
        patient_id: str,
        waveforms_by_id: Mapping[str, np.ndarray],
    ) -> str:
        """Write one patient's waveforms as a compressed float32 `.npz` shard and update `index.parquet`."""
        if self.is_legacy_npz:
            raise RuntimeError("Cannot write shards to a read-only legacy .npz file.")

        os.makedirs(self.path, exist_ok=True)
        shard_name = self._sanitize_shard_name(patient_id)
        shard_path = os.path.join(self.path, shard_name)

        cast_dict = {
            str(bid): np.asarray(arr, dtype=np.float32)
            for bid, arr in waveforms_by_id.items()
        }
        self._atomic_savez_compressed(shard_path, cast_dict)

        new_rows = pd.DataFrame(
            {
                "Burst_ID": list(cast_dict.keys()),
                "Patient_ID": [str(patient_id)] * len(cast_dict),
                "shard_file": [shard_name] * len(cast_dict),
            }
        )

        index_path = os.path.join(self.path, "index.parquet")
        if self._index_df is None and os.path.isfile(index_path):
            self._index_df = pd.read_parquet(index_path)

        if self._index_df is not None and len(self._index_df) > 0:
            kept = self._index_df[self._index_df["Patient_ID"] != str(patient_id)]
            self._index_df = pd.concat([kept, new_rows], ignore_index=True)
        else:
            self._index_df = new_rows

        self._rebuild_lookup_caches()
        self._atomic_write_parquet(self._index_df, index_path)
        return shard_path

    def save_all(
        self,
        waveforms_by_id: Mapping[str, np.ndarray],
        burst_to_patient: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Partition a dictionary of waveforms by Patient_ID and write float32 shards + index.parquet."""
        if self.is_legacy_npz:
            raise RuntimeError("Cannot write shards to a read-only legacy .npz file.")

        grouped: dict[str, dict[str, np.ndarray]] = {}
        for bid, arr in waveforms_by_id.items():
            pat = (
                str(burst_to_patient[bid])
                if burst_to_patient is not None and bid in burst_to_patient
                else self._patient_from_burst_id(bid)
            )
            grouped.setdefault(pat, {})[bid] = np.asarray(arr, dtype=np.float32)

        os.makedirs(self.path, exist_ok=True)
        shard_paths: list[str] = []
        index_rows: list[dict[str, str]] = []

        for pat, pat_waves in sorted(grouped.items()):
            shard_name = self._sanitize_shard_name(pat)
            shard_path = os.path.join(self.path, shard_name)
            self._atomic_savez_compressed(shard_path, pat_waves)
            shard_paths.append(shard_path)
            for bid in pat_waves:
                index_rows.append(
                    {
                        "Burst_ID": bid,
                        "Patient_ID": pat,
                        "shard_file": shard_name,
                    }
                )

        self._index_df = pd.DataFrame(
            index_rows, columns=["Burst_ID", "Patient_ID", "shard_file"]
        )
        self._rebuild_lookup_caches()
        self._atomic_write_parquet(self._index_df, os.path.join(self.path, "index.parquet"))
        return shard_paths

    def list_burst_ids(self, patient_id: str | None = None) -> list[str]:
        """List available Burst_IDs (optionally filtered by Patient_ID)."""
        if self.is_legacy_npz:
            assert self._zip_names is not None
            bids = [n[:-4] for n in sorted(self._zip_names) if n.endswith(".npy")]
            if patient_id is not None:
                prefix = f"{patient_id}_"
                bids = [b for b in bids if b.startswith(prefix)]
            return bids

        if self._index_df is None:
            return []
        if patient_id is not None:
            sub = self._index_df[self._index_df["Patient_ID"] == str(patient_id)]
            return sub["Burst_ID"].tolist()
        return self._index_df["Burst_ID"].tolist()

    def _read_from_legacy_zip(self, burst_id: str) -> np.ndarray | None:
        if self._zip_file is None or self._zip_names is None:
            return None
        entry = f"{burst_id}.npy"
        if entry not in self._zip_names:
            return None
        with self._zip_lock:
            if self._zip_file is None:
                return None
            with self._zip_file.open(entry, mode="r") as member:
                arr = np_format.read_array(member, allow_pickle=False)
        return np.asarray(arr, dtype=np.float32)

    def get_waveform(self, burst_id: str, patient_id: str | None = None) -> np.ndarray | None:
        """Lazily load a single burst waveform as float32 via O(1) index lookup."""
        if self.is_legacy_npz:
            return self._read_from_legacy_zip(burst_id)

        shard_name: str | None = self._bid_to_shard.get(str(burst_id))
        if shard_name is None:
            pat = patient_id or self._patient_from_burst_id(burst_id)
            shard_name = self._pat_to_shard.get(str(pat)) or self._sanitize_shard_name(pat)

        shard_path = os.path.join(self.path, shard_name)
        if not os.path.isfile(shard_path):
            return None

        with zipfile.ZipFile(shard_path, mode="r") as zf:
            entry = f"{burst_id}.npy"
            if entry not in zf.namelist():
                return None
            with zf.open(entry, mode="r") as member:
                arr = np_format.read_array(member, allow_pickle=False)
        return np.asarray(arr, dtype=np.float32)

    def get_patient_waveforms(
        self,
        patient_id: str,
        burst_ids: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Load waveforms for one patient (optionally restricted to `burst_ids`)."""
        result: dict[str, np.ndarray] = {}
        if self.is_legacy_npz:
            target_ids = list(burst_ids) if burst_ids is not None else self.list_burst_ids(patient_id)
            for bid in target_ids:
                arr = self._read_from_legacy_zip(bid)
                if arr is not None:
                    result[bid] = arr
            return result

        shard_name = self._pat_to_shard.get(str(patient_id)) or self._sanitize_shard_name(patient_id)

        shard_path = os.path.join(self.path, shard_name)
        if not os.path.isfile(shard_path):
            return result

        wanted = set(burst_ids) if burst_ids is not None else None
        with zipfile.ZipFile(shard_path, mode="r") as zf:
            for entry in zf.namelist():
                if not entry.endswith(".npy"):
                    continue
                bid = entry[:-4]
                if wanted is not None and bid not in wanted:
                    continue
                with zf.open(entry, mode="r") as member:
                    result[bid] = np.asarray(
                        np_format.read_array(member, allow_pickle=False),
                        dtype=np.float32,
                    )
        return result


def save_cohort_models(cohort_models: Mapping[str, Any], path: str = "cohort_models.joblib") -> str:
    """Persist fitted cohort clustering / PCA / GMM / HMM / PaCMAP models atomically via joblib."""
    abs_path = os.path.abspath(path)
    out_dir = os.path.dirname(abs_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        joblib.dump(dict(cohort_models), tmp_path, compress=3)
        os.replace(tmp_path, abs_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return abs_path


def load_cohort_models(path: str = "cohort_models.joblib") -> dict[str, Any]:
    """Load fitted cohort clustering / HMM models from disk via joblib."""
    return dict(joblib.load(path))
