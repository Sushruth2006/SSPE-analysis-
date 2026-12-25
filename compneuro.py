"""SSPE Computational Neurology Suite: Automated Inference, HITL Validation & BIDS Labelling."""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import logging
import multiprocessing
import os
import queue
import signal
import sys
import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.widgets import Button

from sspe_core.biophysics import (
    compute_cross_patient_features,
    extract_window_features_batch,
    precompute_recording_context_features,
    precompute_recording_cwt_summaries,
)
from sspe_core.checkpoint import build_signal_config_from_meta, load_checkpoint
from sspe_core.config import (
    InferenceConfig,
    SignalConfig,
    StagingConfig,
)
from sspe_core.preprocessing import fast_block_max_sieve, load_and_preprocess_edf
from sspe_core.runtime import InferenceEngine
from sspe_core.staging import (
    add_temporal_staging_metrics,
    classify_jabbour_dataframe,
    deduplicate_and_compute_ibi,
    fit_cohort_clustering_and_hmm,
    verify_recording_sspe_differential,
)
from sspe_core.storage import WaveformStore, save_cohort_models
from sspe_core.utils import (
    configure_logging,
    deduplicate_edf_paths,
    extract_patient_id,
    extract_visit_metadata,
)


logger = logging.getLogger("compneuro")
SPACING_UV = 400.0
DEFAULT_WEIGHTS_PATH = "sspe_transformer_v3.pth"
WEIGHTS_FALLBACK_ORDER: tuple[str, ...] = (
    "sspe_transformer_v3.pth",
    "sspe_transformer_v2.pth",
    "sspe_transformer_weights.pth",
)
_NON_SSPE_VERDICTS: frozenset[str] = frozenset(
    {
        "NON_SSPE_EPILEPTIFORM_MIMIC",
        "ARTIFACT_DOMINATED",
        "NORMAL_OR_NONSPECIFIC",
    }
)
_STOP_EVENT = threading.Event()


def _resolve_weights_path(weights_path: str | None = None) -> str:
    """Resolve `--weights` defaulting to v3 with graceful fallback to v2/v1 if absent."""
    requested = (weights_path or "").strip()
    if not requested or os.path.normpath(requested) == os.path.normpath(DEFAULT_WEIGHTS_PATH):
        if os.path.isfile(DEFAULT_WEIGHTS_PATH):
            return DEFAULT_WEIGHTS_PATH
        for candidate in WEIGHTS_FALLBACK_ORDER[1:]:
            if os.path.isfile(candidate):
                logger.warning(
                    "Default weights '%s' not found; falling back to '%s'.",
                    DEFAULT_WEIGHTS_PATH,
                    candidate,
                )
                return candidate
        return DEFAULT_WEIGHTS_PATH
    return requested


def _sanitize_ckpt_id(identifier: str) -> str:
    return "".join(c if (c.isalnum() or c in ("-", "_", ".")) else "_" for c in identifier)


def _compute_file_sha256_short(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _save_recording_checkpoint(
    meta_dir: str,
    recording_id: str,
    edf_path: str,
    weights_basename: str,
    pat_rows: list[dict[str, Any]],
    pat_latents: dict[str, np.ndarray],
    run_fingerprint: Mapping[str, Any] | None = None,
) -> None:
    """Atomically persist per-recording completion metadata and latent vectors for `--resume`."""
    os.makedirs(meta_dir, exist_ok=True)
    safe_id = _sanitize_ckpt_id(recording_id)
    json_path = os.path.join(meta_dir, f"{safe_id}.json")
    latents_path = os.path.join(meta_dir, f"{safe_id}_latents.npz")

    if pat_latents:
        lat_tmp = os.path.join(meta_dir, f"{safe_id}_latents.tmp.npz")
        np.savez_compressed(
            lat_tmp,
            **{str(k): np.asarray(v, dtype=np.float32) for k, v in pat_latents.items()},
        )
        os.replace(lat_tmp, latents_path)
    elif os.path.isfile(latents_path):
        os.remove(latents_path)

    payload = {
        "recording_id": recording_id,
        "edf_path": os.path.abspath(edf_path),
        "weights_basename": weights_basename,
        "run_fingerprint": dict(run_fingerprint) if run_fingerprint else None,
        "rows": pat_rows,
    }
    json_tmp = f"{json_path}.tmp"
    with open(json_tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(json_tmp, json_path)


def _load_recording_checkpoint(
    meta_dir: str,
    recording_id: str,
    weights_basename: str,
    run_fingerprint: Mapping[str, Any] | None = None,
    waveform_store: WaveformStore | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]] | None:
    """Load per-recording checkpoint if present, matching fingerprint/weights, and shards verified."""
    safe_id = _sanitize_ckpt_id(recording_id)
    json_path = os.path.join(meta_dir, f"{safe_id}.json")
    latents_path = os.path.join(meta_dir, f"{safe_id}_latents.npz")
    if not os.path.isfile(json_path):
        return None

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("weights_basename") != weights_basename:
            return None
        saved_fp = payload.get("run_fingerprint")
        if run_fingerprint is not None and saved_fp is not None:
            for k, v in run_fingerprint.items():
                if saved_fp.get(k) != v:
                    return None
        rows = list(payload.get("rows") or [])
        latents: dict[str, np.ndarray] = {}
        if rows:
            if not os.path.isfile(latents_path):
                return None
            with np.load(latents_path, allow_pickle=False) as zf:
                for key in zf.files:
                    latents[str(key)] = np.asarray(zf[key], dtype=np.float32)
            for r in rows:
                if str(r["Burst_ID"]) not in latents:
                    return None
            if waveform_store is not None:
                pat_ids = {str(r["Patient_ID"]) for r in rows}
                for pid in pat_ids:
                    avail = set(waveform_store.list_burst_ids(pid))
                    need = [str(r["Burst_ID"]) for r in rows if str(r["Patient_ID"]) == pid]
                    if not all(b in avail for b in need):
                        return None
        return rows, latents
    except Exception as exc:
        logger.warning("Ignoring corrupt checkpoint for '%s' (%s).", recording_id, exc)
        return None


def _install_signal_handlers() -> None:
    """Install graceful Ctrl+C handler in the main thread."""
    if threading.current_thread() is not threading.main_thread():
        return

    def _signal_handler(sig: int, frame: Any) -> None:
        if not _STOP_EVENT.is_set():
            logger.warning("Graceful shutdown requested (Ctrl+C). Finishing current stage...")
            _STOP_EVENT.set()
        else:
            logger.error("Forced immediate shutdown requested.")
            sys.exit(1)

    signal.signal(signal.SIGINT, _signal_handler)


# ==============================================================================
# 1. Human-In-The-Loop Validation GUI
# ==============================================================================
class HumanInTheLoopValidator:
    """Interactive burst-by-burst clinical verification GUI."""

    def __init__(
        self,
        patient_name: str,
        channel_names: Sequence[str],
        candidates: list[dict[str, Any]],
        fs: int = 256,
        window_sec: float = 8.0,
    ) -> None:
        self.patient_name = patient_name
        self.channel_names = list(channel_names)
        self.candidates = candidates
        self.approved_candidates: list[dict[str, Any]] = []
        self.current_idx = 0
        self.fs = int(fs)
        self.window_sec = float(window_sec)

        self.fig, self.ax = plt.subplots(figsize=(14, 8))
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title(f"Clinical Validation: {patient_name}")
        plt.subplots_adjust(bottom=0.15, right=0.95, left=0.08)

        ax_accept_all = plt.axes([0.45, 0.04, 0.15, 0.06])
        ax_approve = plt.axes([0.65, 0.04, 0.12, 0.06])
        ax_reject = plt.axes([0.80, 0.04, 0.12, 0.06])

        self.btn_accept_all = Button(
            ax_accept_all, "Accept All Remaining", color="#c1d4f0", hovercolor="#8fb9df"
        )
        self.btn_accept_all.on_clicked(self.accept_all)
        self.btn_approve = Button(
            ax_approve, "Approve (Keep)", color="#c1f0c1", hovercolor="#8fdf8f"
        )
        self.btn_approve.on_clicked(self.approve)
        self.btn_reject = Button(
            ax_reject, "Reject (Trash)", color="#f0c1c1", hovercolor="#df8f8f"
        )
        self.btn_reject.on_clicked(self.reject)

        if self.candidates:
            self.draw()
        else:
            plt.close(self.fig)

    def draw(self) -> None:
        self.ax.clear()
        cand = self.candidates[self.current_idx]
        vis_window = np.clip(cand["raw_window"], -300.0, 300.0)
        start_t = float(cand["timestamp_start"])
        time_axis = np.linspace(start_t, start_t + self.window_sec, vis_window.shape[1])

        for i in range(vis_window.shape[0]):
            self.ax.plot(time_axis, vis_window[i] - i * SPACING_UV, color="#1f77b4", linewidth=0.8)

        self.ax.set_yticks([-i * SPACING_UV for i in range(vis_window.shape[0])])
        self.ax.set_yticklabels(self.channel_names)
        self.ax.set_ylim(-len(self.channel_names) * SPACING_UV, SPACING_UV)

        true_time = float(cand["true_burst_time"])
        self.ax.axvspan(
            true_time - 0.5, true_time + 2.5, color="red", alpha=0.2, label="AI Detected Region"
        )
        self.ax.legend(loc="upper right")

        paz_flag = " | PAZ WARNING" if cand.get("paz_warning") else ""
        self.ax.set_title(
            f"Patient: {self.patient_name} | Candidate {self.current_idx + 1}/{len(self.candidates)}\n"
            f"AI Confidence: {float(cand['conf']) * 100.0:.1f}%{paz_flag}",
            fontsize=14,
            fontweight="bold",
        )
        self.ax.set_xlabel("Absolute Time in Recording (Seconds)")
        self.fig.canvas.draw()

    def accept_all(self, event: Any) -> None:
        remaining = self.candidates[self.current_idx :]
        self.approved_candidates.extend(remaining)
        logger.info("Auto-accepted %d remaining bursts for %s.", len(remaining), self.patient_name)
        plt.close(self.fig)

    def approve(self, event: Any) -> None:
        self.approved_candidates.append(self.candidates[self.current_idx])
        self.next_burst()

    def reject(self, event: Any) -> None:
        self.next_burst()

    def next_burst(self) -> None:
        self.current_idx += 1
        if self.current_idx < len(self.candidates):
            self.draw()
        else:
            plt.close(self.fig)


# ==============================================================================
# 2. Manual Labelling GUI (Mode 2)
# ==============================================================================
class ManualLabellingGUI:
    """Interactive BIDS *_events.tsv annotation GUI using sspe_core preprocessing."""

    def __init__(
        self,
        edf_files: Sequence[str],
        out_dir: str,
        sig_cfg: SignalConfig | None = None,
        interpolate_bads: bool = True,
        montage: str = "average",
    ) -> None:
        self.edf_files = deduplicate_edf_paths(edf_files)
        self.out_dir = os.path.abspath(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        self.sig_cfg = sig_cfg or SignalConfig()
        self.interpolate_bads = bool(interpolate_bads)
        self.montage = str(montage)

        self.current_file_idx = 0
        self.raw_data: np.ndarray | None = None
        self.max_time = 0.0
        self.patient_name = ""
        self.time_offset = 0.0
        self.window_size = 10.0
        self.mark_start_time: float | None = None
        self.mark_end_time: float | None = None
        self.annotations: list[dict[str, Any]] = []

        self.fig, self.ax = plt.subplots(figsize=(15, 8))
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        plt.subplots_adjust(bottom=0.2, right=0.95, left=0.08, top=0.9)
        self.setup_buttons()
        self.load_current_file()

    def setup_buttons(self) -> None:
        self.ax_pan_l = plt.axes([0.02, 0.05, 0.05, 0.06])
        self.btn_pan_l = Button(self.ax_pan_l, "<< Pan L")
        self.btn_pan_l.on_clicked(self.pan_left)

        self.ax_pan_r = plt.axes([0.08, 0.05, 0.05, 0.06])
        self.btn_pan_r = Button(self.ax_pan_r, "Pan R >>")
        self.btn_pan_r.on_clicked(self.pan_right)

        self.ax_zoom_in = plt.axes([0.14, 0.05, 0.06, 0.06])
        self.btn_zoom_in = Button(self.ax_zoom_in, "+ Zoom In")
        self.btn_zoom_in.on_clicked(self.zoom_in)

        self.ax_zoom_out = plt.axes([0.21, 0.05, 0.06, 0.06])
        self.btn_zoom_out = Button(self.ax_zoom_out, "- Zoom Out")
        self.btn_zoom_out.on_clicked(self.zoom_out)

        self.ax_clear = plt.axes([0.28, 0.05, 0.06, 0.06])
        self.btn_clear = Button(self.ax_clear, "[X] Clear", color="#f4e5cd", hovercolor="#e5cbb3")
        self.btn_clear.on_clicked(self.clear_marks)

        self.ax_mark_sspe = plt.axes([0.35, 0.05, 0.11, 0.06])
        self.btn_mark_sspe = Button(
            self.ax_mark_sspe, "Mark SSPE", color="#c1f0c1", hovercolor="#8fdf8f"
        )
        self.btn_mark_sspe.on_clicked(self.mark_sspe)

        self.ax_mark_noise = plt.axes([0.47, 0.05, 0.11, 0.06])
        self.btn_mark_noise = Button(
            self.ax_mark_noise, "Mark Artifact", color="#e0e0e0", hovercolor="#c0c0c0"
        )
        self.btn_mark_noise.on_clicked(self.mark_noise)

        self.ax_mark_bg = plt.axes([0.59, 0.05, 0.13, 0.06])
        self.btn_mark_bg = Button(
            self.ax_mark_bg, "Mark Background", color="#d1c1f0", hovercolor="#bfaee0"
        )
        self.btn_mark_bg.on_clicked(self.mark_background)

        self.ax_undo = plt.axes([0.73, 0.05, 0.08, 0.06])
        self.btn_undo = Button(self.ax_undo, "Undo Last", color="#f0d0c1", hovercolor="#dfa08f")
        self.btn_undo.on_clicked(self.undo_last)

        self.ax_save = plt.axes([0.82, 0.05, 0.11, 0.06])
        self.btn_save = Button(self.ax_save, "Save & Next", color="#c1d4f0", hovercolor="#8fb9df")
        self.btn_save.on_clicked(self.save_and_next)

    def load_current_file(self) -> None:
        while self.current_file_idx < len(self.edf_files):
            filepath = self.edf_files[self.current_file_idx]
            self.patient_name = extract_patient_id(filepath)
            logger.info(
                "Loading file %d/%d for labelling: %s",
                self.current_file_idx + 1,
                len(self.edf_files),
                self.patient_name,
            )
            if self.fig.canvas.manager is not None:
                self.fig.canvas.manager.set_window_title(f"Labelling: {self.patient_name}")

            self.time_offset = 0.0
            self.mark_start_time = None
            self.mark_end_time = None
            self.annotations = []

            try:
                data_uv, meta = load_and_preprocess_edf(
                    filepath,
                    cfg=self.sig_cfg,
                    interpolate_bads=self.interpolate_bads,
                    montage=self.montage,
                )
                self.raw_data = data_uv
                self.max_time = float(meta["duration_sec"])
            except Exception as exc:
                logger.warning("Skipping '%s': failed to load/preprocess EDF (%s)", filepath, exc)
                self.raw_data = None
                self.current_file_idx += 1
                gc.collect()
                continue

            self.draw()
            return

        logger.info("All files labelled.")
        plt.close(self.fig)

    def draw(self) -> None:
        if self.raw_data is None:
            return
        self.ax.clear()

        fs = int(self.sig_cfg.fs)
        max_offset = max(0.0, self.max_time - self.window_size)
        self.time_offset = max(0.0, min(self.time_offset, max_offset))
        actual_end = min(self.time_offset + self.window_size, self.max_time)

        s = max(0, int(round(self.time_offset * fs)))
        e = min(self.raw_data.shape[1], int(round(actual_end * fs)))
        vis = np.clip(self.raw_data[:, s:e], -300.0, 300.0)

        if vis.shape[1] > 0:
            t_ax = np.linspace(self.time_offset, actual_end, vis.shape[1])
            for i in range(vis.shape[0]):
                self.ax.plot(t_ax, vis[i] - i * SPACING_UV, color="#1f77b4", linewidth=0.8)

        ch_names = list(self.sig_cfg.standard_10_20)
        self.ax.set_yticks([-i * SPACING_UV for i in range(len(ch_names))])
        self.ax.set_yticklabels(ch_names)
        self.ax.set_ylim(-len(ch_names) * SPACING_UV, SPACING_UV)
        self.ax.set_xlim(self.time_offset, max(actual_end, self.time_offset + 0.1))

        if self.mark_start_time is not None:
            self.ax.axvline(self.mark_start_time, color="green", linestyle="--", linewidth=2)
        if self.mark_end_time is not None:
            self.ax.axvline(self.mark_end_time, color="red", linestyle="--", linewidth=2)
        if self.mark_start_time is not None and self.mark_end_time is not None:
            t_min = min(self.mark_start_time, self.mark_end_time)
            t_max = max(self.mark_start_time, self.mark_end_time)
            self.ax.axvspan(t_min, t_max, color="yellow", alpha=0.3)

        for ann in self.annotations:
            ts = float(ann["onset"])
            td = float(ann["duration"])
            lab = str(ann["trial_type"])
            if ts <= actual_end and (ts + td) >= self.time_offset:
                col = "green" if lab == "SSPE" else ("purple" if lab == "BACKGROUND" else "gray")
                self.ax.axvspan(ts, ts + td, color=col, alpha=0.2)
                self.ax.axvline(ts, color=col, linewidth=2)
                self.ax.text(
                    ts + td / 2.0, SPACING_UV * 0.8, lab, color=col, fontweight="bold", ha="center"
                )

        if self.mark_start_time is None:
            instr = "Click on the graph to set START time"
        elif self.mark_end_time is None:
            instr = "Click again to set END time"
        else:
            instr = "Choose a Label to save this block"

        self.ax.set_title(
            f"Patient: {self.patient_name}  |  File {self.current_file_idx + 1}/{len(self.edf_files)}  |  {instr}",
            fontsize=14,
            fontweight="bold",
        )
        self.ax.set_xlabel("Absolute Time in Recording (Seconds)")
        self.fig.canvas.draw()

    def on_click(self, event: Any) -> None:
        if event.inaxes == self.ax and event.xdata is not None:
            x_val = float(np.clip(event.xdata, 0.0, self.max_time))
            if self.mark_start_time is None:
                self.mark_start_time = x_val
            elif self.mark_end_time is None:
                self.mark_end_time = x_val
            else:
                self.mark_start_time = x_val
                self.mark_end_time = None
            self.draw()

    def clear_marks(self, event: Any) -> None:
        self.mark_start_time = None
        self.mark_end_time = None
        self.draw()

    def pan_left(self, event: Any) -> None:
        self.time_offset -= self.window_size * 0.75
        self.draw()

    def pan_right(self, event: Any) -> None:
        self.time_offset += self.window_size * 0.75
        self.draw()

    def zoom_in(self, event: Any) -> None:
        if self.window_size > 4.0:
            self.window_size -= 4.0
            self.time_offset += 2.0
            self.draw()

    def zoom_out(self, event: Any) -> None:
        if self.window_size < 60.0:
            self.window_size += 4.0
            self.time_offset -= 2.0
            self.draw()

    def save_annotation(self, label: str) -> None:
        if self.mark_start_time is not None and self.mark_end_time is not None:
            t_min = min(self.mark_start_time, self.mark_end_time)
            t_max = max(self.mark_start_time, self.mark_end_time)
            if t_max - t_min > 0.1:
                self.annotations.append(
                    {
                        "onset": round(float(t_min), 6),
                        "duration": round(float(t_max - t_min), 6),
                        "trial_type": str(label),
                    }
                )
            self.clear_marks(None)

    def mark_sspe(self, event: Any) -> None:
        self.save_annotation("SSPE")

    def mark_noise(self, event: Any) -> None:
        self.save_annotation("ELECT. ARTIFACT")

    def mark_background(self, event: Any) -> None:
        self.save_annotation("BACKGROUND")

    def undo_last(self, event: Any) -> None:
        if self.annotations:
            self.annotations.pop()
            self.draw()

    def save_and_next(self, event: Any) -> None:
        if self.annotations:
            out_tsv = os.path.join(self.out_dir, f"{self.patient_name}_events.tsv")
            ann_df = pd.DataFrame(self.annotations, columns=["onset", "duration", "trial_type"])
            ann_df = ann_df.sort_values("onset").reset_index(drop=True)
            ann_df.to_csv(out_tsv, sep="\t", index=False)
            logger.info("Saved %d BIDS annotations to %s", len(ann_df), out_tsv)
        self.raw_data = None
        gc.collect()
        self.current_file_idx += 1
        self.load_current_file()


# ==============================================================================
# 3. Lazy Shard Lookup & Per-Patient Processing
# ==============================================================================
class _ShardWaveformLookup(Mapping[str, np.ndarray]):
    """Read-only Mapping backed by WaveformStore with single-patient LRU cache."""

    def __init__(self, store: WaveformStore, burst_to_patient: Mapping[str, str]) -> None:
        self._store = store
        self._burst_to_patient = dict(burst_to_patient)
        self._cached_patient: str | None = None
        self._cached_waves: dict[str, np.ndarray] = {}

    def __getitem__(self, burst_id: str) -> np.ndarray:
        pat = self._burst_to_patient.get(burst_id)
        if pat is None:
            raise KeyError(burst_id)
        if pat != self._cached_patient:
            self._cached_waves = self._store.get_patient_waveforms(pat)
            self._cached_patient = pat
        return self._cached_waves[burst_id]

    def __contains__(self, burst_id: object) -> bool:
        return isinstance(burst_id, str) and burst_id in self._burst_to_patient

    def __iter__(self) -> Iterator[str]:
        return iter(self._burst_to_patient)

    def __len__(self) -> int:
        return len(self._burst_to_patient)


def _resolve_device_settings(device_flag: str) -> tuple[bool, tuple[str, ...], str | None]:
    """Map CLI `--device` flag to (enable_openvino, device_order, pytorch_device)."""
    dev = device_flag.lower().strip()
    if dev == "auto":
        return True, ("GPU", "NPU", "CPU"), None
    if dev == "gpu":
        return True, ("GPU", "CPU"), None
    if dev == "npu":
        return True, ("NPU", "CPU"), "cpu"
    if dev == "cpu":
        return False, ("CPU",), "cpu"
    if dev == "cuda":
        if torch.cuda.is_available():
            return False, ("CPU",), "cuda"
        logger.warning("CUDA requested but not available; falling back to PyTorch CPU.")
        return False, ("CPU",), "cpu"
    raise ValueError(f"Unsupported --device '{device_flag}'.")


def process_patient(
    edf_path: str,
    engine: InferenceEngine,
    sig_cfg: SignalConfig,
    inf_cfg: InferenceConfig,
    threshold: float,
    auto_accept: bool = False,
    interpolate_bads: bool = True,
    montage: str = "average",
    waveform_store: WaveformStore | None = None,
    saved_patients: set[str] | None = None,
    collect_legacy_waveforms: dict[str, np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """
    Process a single EDF recording end-to-end inside a dedicated function scope so
    large signal/CWT/window buffers are released deterministically upon return.
    """
    recording_id = extract_patient_id(edf_path)
    logger.info("Scanning recording: %s", recording_id)

    try:
        data_uv, meta = load_and_preprocess_edf(
            edf_path,
            cfg=sig_cfg,
            interpolate_bads=interpolate_bads,
            montage=montage,
        )
    except Exception as exc:
        logger.warning("Skipping '%s': preprocessing failed (%s)", recording_id, exc)
        return [], {}

    visit_meta = extract_visit_metadata(edf_path)
    patient_id = str(meta.get("patient_id") or visit_meta["patient_id"])
    recording_id = str(meta.get("recording_id") or visit_meta["recording_id"])
    session_id = meta.get("session_id") if meta.get("session_id") is not None else visit_meta["session_id"]
    visit_date = meta.get("visit_date") if meta.get("visit_date") is not None else visit_meta["visit_date"]

    if data_uv.shape[1] < sig_cfg.window_samples:
        logger.warning(
            "Skipping '%s': recording shorter than one window (%d < %d samples).",
            recording_id,
            data_uv.shape[1],
            sig_cfg.window_samples,
        )
        return [], {}

    survivor_starts = fast_block_max_sieve(
        data_uv,
        window_samples=sig_cfg.window_samples,
        step_samples=sig_cfg.step_samples,
        broken_uv=sig_cfg.broken_channel_uv,
        flat_std_uv=sig_cfg.flat_channel_std_uv,
    )
    total_possible = max(
        0, (data_uv.shape[1] - sig_cfg.window_samples) // sig_cfg.step_samples + 1
    )
    logger.info(
        "  Sieve kept %d/%d candidate windows for %s.",
        len(survivor_starts),
        total_possible,
        recording_id,
    )
    if len(survivor_starts) == 0:
        logger.info("  [Differential] %s -> verdict=NORMAL_OR_NONSPECIFIC (0 sieve survivors).", recording_id)
        return [], {}

    cwt_summaries = precompute_recording_cwt_summaries(data_uv, cfg=sig_cfg)
    context_summaries = precompute_recording_context_features(
        data_uv,
        cfg=sig_cfg,
        emg_hf_rms_uv=meta.get("emg_hf_rms_uv"),
    )

    batch_size = int(inf_cfg.batch_size)
    chunks = [
        survivor_starts[k : k + batch_size]
        for k in range(0, len(survivor_starts), batch_size)
    ]

    max_workers = max(1, min(6, (os.cpu_count() or 4) // 2))
    max_in_flight = max_workers * 2
    inf_queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=8)
    error_event = threading.Event()
    producer_exc: list[BaseException] = []

    def _extract_chunk(chunk_starts: np.ndarray) -> dict[str, Any]:
        batch = extract_window_features_batch(
            data_uv,
            chunk_starts,
            cwt_summaries,
            cfg=sig_cfg,
            context_summaries=context_summaries,
        )
        batch["starts"] = chunk_starts
        return batch

    def _producer() -> None:
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                chunk_iter = iter(chunks)
                pending: set[concurrent.futures.Future[dict[str, Any]]] = set()

                for _ in range(max_in_flight):
                    if _STOP_EVENT.is_set() or error_event.is_set():
                        break
                    try:
                        pending.add(pool.submit(_extract_chunk, next(chunk_iter)))
                    except StopIteration:
                        break

                while pending and not _STOP_EVENT.is_set() and not error_event.is_set():
                    done, pending = concurrent.futures.wait(
                        pending,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done:
                        if _STOP_EVENT.is_set() or error_event.is_set():
                            break
                        batch_dict = fut.result()
                        if batch_dict["norm_wins"].shape[0] > 0:
                            while not _STOP_EVENT.is_set() and not error_event.is_set():
                                try:
                                    inf_queue.put(batch_dict, timeout=0.5)
                                    break
                                except queue.Full:
                                    continue
                        if not _STOP_EVENT.is_set() and not error_event.is_set():
                            try:
                                pending.add(pool.submit(_extract_chunk, next(chunk_iter)))
                            except StopIteration:
                                pass
        except BaseException as exc:
            producer_exc.append(exc)
            error_event.set()
        finally:
            while True:
                try:
                    inf_queue.put(None, timeout=0.5)
                    break
                except queue.Full:
                    if error_event.is_set() or _STOP_EVENT.is_set():
                        try:
                            inf_queue.get_nowait()
                        except queue.Empty:
                            pass

    candidates: list[dict[str, Any]] = []
    all_probs_pairs: list[tuple[int, np.ndarray]] = []
    producer_thread = threading.Thread(target=_producer, daemon=True)
    producer_thread.start()

    try:
        while True:
            try:
                batch = inf_queue.get(timeout=0.5)
            except queue.Empty:
                if error_event.is_set() or _STOP_EVENT.is_set():
                    break
                continue
            if batch is None:
                break
            if _STOP_EVENT.is_set() or error_event.is_set():
                continue

            preds = engine.predict_batch(
                batch["norm_wins"],
                batch["physics_14d"],
                tta=True,
            )
            probs_mat = np.asarray(preds["probs"], dtype=np.float32)
            if probs_mat.ndim == 2 and probs_mat.shape[0] > 0:
                all_probs_pairs.append((int(batch["starts"][0]), probs_mat))
            sspe_probs = preds["sspe_prob"]
            latents = preds["latent"]
            n_cls = probs_mat.shape[1] if probs_mat.ndim == 2 else 1

            keep_indices = np.where(sspe_probs >= threshold)[0]
            for idx in keep_indices:
                conf = float(sspe_probs[idx])
                p_sspe = float(probs_mat[idx, 0])
                p_art = float(probs_mat[idx, 1]) if n_cls >= 2 else 0.0
                p_bg = float(probs_mat[idx, 2]) if n_cls >= 3 else 0.0
                p_non_sspe = float(probs_mat[idx, 3]) if n_cls >= 4 else 0.0
                start_samp = int(batch["starts"][idx])
                t_start = float(start_samp) / float(sig_cfg.fs)
                candidates.append(
                    {
                        "start_sample": start_samp,
                        "timestamp_start": t_start,
                        "true_burst_time": float(batch["true_burst_time_sec"][idx]),
                        "conf": conf,
                        "p_sspe": p_sspe,
                        "p_artifact": p_art,
                        "p_background": p_bg,
                        "p_non_sspe": p_non_sspe,
                        "latent": np.asarray(latents[idx], dtype=np.float32).copy(),
                        "physics": np.asarray(batch["physics_14d"][idx], dtype=np.float32).copy(),
                        "p2p_uv": float(batch["burst_peak_to_peak_uv"][idx]),
                        "bsi": float(batch["bsi"][idx]),
                        "suppression": float(batch["suppression_ratio_sr"][idx]),
                        "bg_index": float(batch["background_index"][idx]),
                        "paz_warning": bool(inf_cfg.paz_low <= conf < inf_cfg.paz_high),
                    }
                )
    except BaseException:
        error_event.set()
        raise
    finally:
        producer_thread.join(timeout=15.0)

    if producer_exc:
        raise producer_exc[0]

    if _STOP_EVENT.is_set():
        logger.warning("Aborting '%s' due to shutdown signal.", recording_id)
        return [], {}

    all_window_probs: np.ndarray | None = None
    if all_probs_pairs:
        all_probs_pairs.sort(key=lambda item: item[0])
        all_window_probs = np.concatenate([p for _, p in all_probs_pairs], axis=0)

    cz_idx = sig_cfg.standard_10_20.index("Cz")
    deduped = deduplicate_and_compute_ibi(
        candidates,
        refractory_sec=inf_cfg.nms_refractory_sec,
        stitch_sec=3.0,
    )

    # Slice (19, window_samples) raw_window ONLY for post-NMS survivors (32x less pre-NMS RAM)
    win_len = int(sig_cfg.window_samples)
    total_samps = int(data_uv.shape[1])
    for cand in deduped:
        s0 = max(0, int(cand["start_sample"]))
        e0 = min(total_samps, s0 + win_len)
        w_buf = np.zeros((data_uv.shape[0], win_len), dtype=np.float32)
        if e0 > s0:
            w_buf[:, : e0 - s0] = data_uv[:, s0:e0]
        cand["raw_window"] = np.nan_to_num(w_buf, nan=0.0, posinf=0.0, neginf=0.0)

    if not deduped:
        diff_empty = verify_recording_sspe_differential(
            [],
            waveforms_by_id={},
            all_window_probs=all_window_probs,
            context_summaries=context_summaries,
            cz_idx=cz_idx,
        )
        logger.info(
            "  No bursts detected above threshold %.2f for %s | [Differential] verdict=%s | R=%.3f | mimic_score=%.3f",
            threshold,
            recording_id,
            diff_empty["verdict"],
            float(diff_empty["recording_stereotypy_r"]),
            float(diff_empty["mimic_score"]),
        )
        return [], {}

    # Run differential gate BEFORE launching interactive HITL GUI so obvious non-SSPE/artifact recordings skip manual clicking
    if not auto_accept:
        pre_waves = {f"{recording_id}_{float(c['true_burst_time']):.3f}": c["raw_window"] for c in deduped}
        pre_rows = [
            {
                "Burst_ID": f"{recording_id}_{float(c['true_burst_time']):.3f}",
                "Timestamp_s": float(c["true_burst_time"]),
                "P_SSPE": float(c["p_sspe"]),
                "P_Artifact": float(c["p_artifact"]),
                "P_NonSSPE_Neuro": float(c["p_non_sspe"]),
                "Macro_Periodicity_4_16s": float(c["physics"][12]),
                "Fast_Rhythmicity_05_35hz": float(c["physics"][13]),
            }
            for c in deduped
        ]
        pre_diff = verify_recording_sspe_differential(
            pre_rows,
            waveforms_by_id=pre_waves,
            all_window_probs=all_window_probs,
            context_summaries=context_summaries,
            cz_idx=cz_idx,
        )
        if str(pre_diff["verdict"]) in _NON_SSPE_VERDICTS:
            logger.info(
                "  [Differential Pre-Filter] Skipping HITL GUI for %s (verdict=%s, R=%.3f, mimic=%.3f).",
                recording_id,
                pre_diff["verdict"],
                float(pre_diff["recording_stereotypy_r"]),
                float(pre_diff["mimic_score"]),
            )
            return [], {}

    if auto_accept:
        approved_bursts = deduped
        paz_count = sum(1 for c in approved_bursts if c["paz_warning"])
        logger.info(
            "  [AUTO-ACCEPT] Kept %d bursts (%d PAZ warnings) for %s.",
            len(approved_bursts),
            paz_count,
            recording_id,
        )
    else:
        logger.info("  Launching HITL validation GUI for %d bursts...", len(deduped))
        validator = HumanInTheLoopValidator(
            recording_id,
            sig_cfg.standard_10_20,
            deduped,
            fs=sig_cfg.fs,
            window_sec=sig_cfg.window_sec,
        )
        plt.show(block=True)
        approved_raw = list(validator.approved_candidates)
        plt.close("all")
        del validator
        gc.collect()
        approved_bursts = deduplicate_and_compute_ibi(
            approved_raw,
            refractory_sec=inf_cfg.nms_refractory_sec,
            stitch_sec=3.0,
        )
        logger.info(
            "  HITL approved %d/%d bursts for %s.",
            len(approved_bursts),
            len(deduped),
            recording_id,
        )

    if not approved_bursts:
        return [], {}

    pat_waveforms: dict[str, np.ndarray] = {}
    latent_by_id: dict[str, np.ndarray] = {}
    patient_rows: list[dict[str, Any]] = []
    bad_ch_str = ",".join(meta.get("bad_channels", []))
    montage_used = str(meta.get("montage_mode", montage))
    eff_visit_date = visit_date or meta.get("recording_date")
    base_patient_id = str(meta.get("base_patient_id") or patient_id)
    age_years_val = meta.get("age_years")
    sex_val = str(meta.get("sex", "Unknown"))

    for cand in approved_bursts:
        true_time = float(cand["true_burst_time"])
        burst_id = f"{recording_id}_{true_time:.3f}"
        phys_arr = cand["physics"]
        raw_win = np.asarray(cand["raw_window"], dtype=np.float32)

        pat_waveforms[burst_id] = raw_win
        latent_by_id[burst_id] = np.asarray(cand["latent"], dtype=np.float32)

        patient_rows.append(
            {
                "Burst_ID": burst_id,
                "Patient_ID": patient_id,
                "Base_Patient_ID": base_patient_id,
                "Recording_ID": recording_id,
                "Session_ID": session_id,
                "Visit_Date": eff_visit_date,
                "Age_Years": float(age_years_val) if age_years_val is not None else np.nan,
                "Sex": sex_val,
                "Timestamp_s": true_time,
                "AI_Confidence": float(cand["p_sspe"]),
                "P_SSPE": float(cand["p_sspe"]),
                "P_Artifact": float(cand["p_artifact"]),
                "P_Background": float(cand["p_background"]),
                "P_NonSSPE_Neuro": float(cand["p_non_sspe"]),
                "PAZ_Warning": bool(cand["paz_warning"]),
                "Peak_to_Peak_uV": float(cand["p2p_uv"]),
                "Scaled_Absolute_V": float(phys_arr[0]),
                "Relative_Amplitude_SNR": float(phys_arr[1]),
                "Inter_Burst_Interval_s": cand["ibi"],
                "Relative_Delta_Ratio": float(phys_arr[2]),
                "Spectral_Entropy": float(phys_arr[3]),
                "Burst_Width_sec": float(phys_arr[4]),
                "Sharpness": float(phys_arr[5]),
                "Bilateral_Synchrony_BSI": float(cand["bsi"]),
                "Suppression_Ratio_SR": float(cand["suppression"]),
                "Background_Index": float(cand["bg_index"]),
                "CWT_Delta_PLV": float(phys_arr[6]),
                "CWT_Suppression_dB": float(phys_arr[7]),
                "Spatial_Generality": float(phys_arr[8]),
                "Electrode_Pop_Ratio": float(phys_arr[9]),
                "Frontal_EOG_Ratio": float(phys_arr[10]),
                "EMG_HF_Ratio": float(phys_arr[11]),
                "Macro_Periodicity_4_16s": float(phys_arr[12]),
                "Fast_Rhythmicity_05_35hz": float(phys_arr[13]),
                "Bad_Channels": bad_ch_str,
                "Montage_Mode": montage_used,
            }
        )

    diff_input_rows = [
        dict(r, fast_rhythmicity_05_35hz=r["Fast_Rhythmicity_05_35hz"])
        for r in patient_rows
    ]
    diff_res = verify_recording_sspe_differential(
        diff_input_rows,
        waveforms_by_id=pat_waveforms,
        all_window_probs=all_window_probs,
        context_summaries=context_summaries,
        cz_idx=cz_idx,
    )
    verdict = str(diff_res["verdict"])
    stereo_r = float(diff_res["recording_stereotypy_r"])
    keep_mask = np.asarray(diff_res["keep_burst_mask"], dtype=bool)
    n_kept = int(np.sum(keep_mask))
    logger.info(
        "  [Differential] %s -> verdict=%s | R=%.3f | sspe_score=%.3f | mimic_score=%.3f | kept=%d/%d",
        recording_id,
        verdict,
        stereo_r,
        float(diff_res["sspe_score"]),
        float(diff_res["mimic_score"]),
        n_kept,
        len(patient_rows),
    )

    if verdict in _NON_SSPE_VERDICTS or n_kept == 0:
        logger.info(
            "  [Differential Filter] Suppressing %d candidate burst(s) for %s (verdict=%s).",
            len(patient_rows),
            recording_id,
            verdict,
        )
        return [], {}

    kept_rows: list[dict[str, Any]] = []
    kept_waveforms: dict[str, np.ndarray] = {}
    kept_latents: dict[str, np.ndarray] = {}
    for row, keep in zip(patient_rows, keep_mask):
        if not keep:
            continue
        bid = row["Burst_ID"]
        row["Recording_Differential_Verdict"] = verdict
        row["Recording_Stereotypy_R"] = stereo_r
        kept_rows.append(row)
        kept_waveforms[bid] = pat_waveforms[bid]
        kept_latents[bid] = latent_by_id[bid]
        if collect_legacy_waveforms is not None:
            collect_legacy_waveforms[bid] = pat_waveforms[bid]

    if len(kept_rows) < len(patient_rows):
        prev_t: float | None = None
        for row in kept_rows:
            t_cur = float(row["Timestamp_s"])
            row["Inter_Burst_Interval_s"] = (t_cur - prev_t) if prev_t is not None else None
            prev_t = t_cur

    if waveform_store is not None and kept_waveforms:
        to_write = kept_waveforms
        if saved_patients is not None and patient_id in saved_patients:
            existing = waveform_store.get_patient_waveforms(patient_id)
            existing.update(kept_waveforms)
            to_write = existing
        waveform_store.save_patient_waveforms(patient_id, to_write)
        if saved_patients is not None:
            saved_patients.add(patient_id)

    return kept_rows, kept_latents


# ==============================================================================
# 4. Cohort Pipeline Orchestrator
# ==============================================================================
def analyze_cohort(
    edf_files: Sequence[str],
    weights_path: str | None = None,
    out_dir: str = ".",
    device: str = "auto",
    threshold: float | None = None,
    auto_accept: bool = False,
    interpolate_bads: bool = True,
    montage: str | None = None,
    legacy_npz: bool = False,
    resume: bool = False,
    max_files: int | None = None,
) -> pd.DataFrame | None:
    """Run AI inference, cross-patient invariants, GMM/HMM/PaCMAP staging, and persist artifacts."""
    _STOP_EVENT.clear()
    edf_list = deduplicate_edf_paths(edf_files)
    if not edf_list:
        logger.error("No EDF files found to process.")
        return None

    if max_files is not None:
        if int(max_files) <= 0:
            logger.error("--max-files must be >= 1; got %s.", max_files)
            return None
        if len(edf_list) > int(max_files):
            logger.info(
                "Limiting cohort scan to first %d/%d EDF file(s) (--max-files).",
                int(max_files),
                len(edf_list),
            )
            edf_list = edf_list[: int(max_files)]

    abs_out_dir = os.path.abspath(out_dir)
    os.makedirs(abs_out_dir, exist_ok=True)

    resolved_weights = _resolve_weights_path(weights_path)
    enable_ov, device_order, pt_device = _resolve_device_settings(device)

    logger.info("Loading checkpoint '%s'...", resolved_weights)
    model, ckpt_meta = load_checkpoint(resolved_weights, device="cpu", for_inference=True)
    sig_cfg = build_signal_config_from_meta(ckpt_meta, montage_override=montage)
    eff_montage = sig_cfg.montage_mode
    calib_meta = dict(ckpt_meta.get("calibration") or {})
    temperature = float(calib_meta.get("temperature", 1.0))
    class_bias = calib_meta.get("class_bias")
    eff_threshold = (
        float(threshold)
        if threshold is not None
        else float(calib_meta.get("optimal_threshold", InferenceConfig().threshold))
    )

    inf_cfg = InferenceConfig(threshold=eff_threshold, device_order=device_order)
    staging_cfg = StagingConfig()

    cache_dir = os.path.join(abs_out_dir, "npu_cache")
    engine = InferenceEngine(
        model=model,
        inference_cfg=inf_cfg,
        signal_cfg=sig_cfg,
        cache_dir=cache_dir,
        temperature=temperature,
        class_bias=class_bias,
        enable_openvino=enable_ov,
        pytorch_device=pt_device,
    )
    logger.info(
        "InferenceEngine initialized: backend=%s | schema=%s | classes=%d | cond_dim=%d | montage=%s | T=%.3f | threshold=%.2f",
        engine.backend_name,
        ckpt_meta.get("schema_version"),
        int(model.config.num_clinical_classes),
        int(model.config.cond_dim),
        eff_montage,
        temperature,
        eff_threshold,
    )

    waveforms_dir = os.path.join(abs_out_dir, "waveforms")
    patient_meta_dir = os.path.join(waveforms_dir, "_patient_meta")
    weights_basename = os.path.basename(resolved_weights)
    run_fingerprint = {
        "weights_sha256": _compute_file_sha256_short(resolved_weights) if os.path.isfile(resolved_weights) else weights_basename,
        "threshold": round(float(eff_threshold), 4),
        "montage_mode": str(eff_montage),
        "interpolate_bads": bool(interpolate_bads),
        "temperature": round(float(temperature), 4),
    }
    waveform_store = WaveformStore(waveforms_dir)
    saved_patients: set[str] = set()
    legacy_waveforms: dict[str, np.ndarray] | None = {} if legacy_npz else None

    extracted_rows: list[dict[str, Any]] = []
    latent_by_id: dict[str, np.ndarray] = {}
    burst_to_patient: dict[str, str] = {}

    try:
        for edf_path in edf_list:
            if _STOP_EVENT.is_set():
                logger.warning("Graceful shutdown triggered; stopping cohort scan.")
                break

            rec_id = extract_patient_id(edf_path)
            resumed = (
                _load_recording_checkpoint(
                    patient_meta_dir,
                    rec_id,
                    weights_basename,
                    run_fingerprint=run_fingerprint,
                    waveform_store=waveform_store,
                )
                if resume
                else None
            )
            if resumed is not None:
                pat_rows, pat_latents = resumed
                logger.info(
                    "  [RESUME] Loaded %d cached burst(s) for '%s'.",
                    len(pat_rows),
                    rec_id,
                )
                if pat_rows:
                    # Backfill de-identified EDF header demographics if absent from older checkpoints
                    if "Age_Years" not in pat_rows[0] or "Sex" not in pat_rows[0] or not pat_rows[0].get("Visit_Date"):
                        try:
                            import datetime as _dt
                            import mne as _mne

                            _raw_h = _mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
                            _md = _raw_h.info.get("meas_date")
                            _si = _raw_h.info.get("subject_info") or {}
                            _rdate = _md.strftime("%Y-%m-%d") if _md is not None else None
                            _sval = "M" if _si.get("sex") == 1 else ("F" if _si.get("sex") == 2 else "Unknown")
                            _aval = np.nan
                            _bd = _si.get("birthday")
                            if _md is not None and _bd is not None:
                                _bdate = _bd if isinstance(_bd, _dt.date) else _dt.date(*_bd[:3])
                                _ca = (_md.date() - _bdate).days / 365.25
                                if 0.5 <= _ca <= 85.0:
                                    _aval = round(float(_ca), 2)
                            for _r in pat_rows:
                                if not _r.get("Visit_Date") and _rdate:
                                    _r["Visit_Date"] = _rdate
                                _r.setdefault("Age_Years", _aval)
                                _r.setdefault("Sex", _sval)
                        except Exception:
                            pass
                    pat_ids_res = {str(r["Patient_ID"]) for r in pat_rows}
                    saved_patients.update(pat_ids_res)
                    if legacy_waveforms is not None:
                        for pid_res in pat_ids_res:
                            bids_res = [
                                r["Burst_ID"]
                                for r in pat_rows
                                if str(r["Patient_ID"]) == pid_res
                            ]
                            legacy_waveforms.update(
                                waveform_store.get_patient_waveforms(pid_res, burst_ids=bids_res)
                            )
            else:
                try:
                    pat_rows, pat_latents = process_patient(
                        edf_path=edf_path,
                        engine=engine,
                        sig_cfg=sig_cfg,
                        inf_cfg=inf_cfg,
                        threshold=eff_threshold,
                        auto_accept=auto_accept,
                        interpolate_bads=interpolate_bads,
                        montage=eff_montage,
                        waveform_store=waveform_store,
                        saved_patients=saved_patients,
                        collect_legacy_waveforms=legacy_waveforms,
                    )
                except Exception as exc:
                    logger.warning("Skipping recording '%s': %s", rec_id, exc)
                    continue
                if not _STOP_EVENT.is_set():
                    _save_recording_checkpoint(
                        patient_meta_dir,
                        rec_id,
                        edf_path,
                        weights_basename=weights_basename,
                        pat_rows=pat_rows,
                        pat_latents=pat_latents,
                        run_fingerprint=run_fingerprint,
                    )

            if pat_rows:
                extracted_rows.extend(pat_rows)
                latent_by_id.update(pat_latents)
                for r in pat_rows:
                    burst_to_patient[r["Burst_ID"]] = r["Patient_ID"]
            gc.collect()
    finally:
        waveform_store.close()

    if not extracted_rows:
        logger.warning("No approved bursts extracted across %d file(s).", len(edf_list))
        return None

    df = pd.DataFrame(extracted_rows)
    df = add_temporal_staging_metrics(df, cfg=staging_cfg)

    grammar_path = os.path.join(abs_out_dir, "universal_sspe_grammar.npz")
    with WaveformStore(waveforms_dir) as read_store:
        waveform_lookup = _ShardWaveformLookup(read_store, burst_to_patient)
        df = compute_cross_patient_features(
            df,
            waveform_lookup,
            fs=sig_cfg.fs,
            cfg=sig_cfg,
            grammar_out_path=grammar_path,
            export_grammar=True,
        )

    archetypes = df.attrs.get("delta_wpli_archetypes")
    if archetypes:
        logger.info("Delta wPLI archetypes: %s", ", ".join(archetypes))

    if len(df) >= 3:
        latent_matrix = np.stack([latent_by_id[bid] for bid in df["Burst_ID"]]).astype(np.float32)
        df, cohort_models = fit_cohort_clustering_and_hmm(
            df,
            latent_matrix,
            cfg=staging_cfg,
        )
        models_path = os.path.join(abs_out_dir, "cohort_models.joblib")
        save_cohort_models(cohort_models, path=models_path)
        logger.info("Saved fitted cohort models to '%s'.", models_path)
    else:
        logger.warning(
            "Only %d burst(s) extracted (<3); skipping GMM/HMM/PaCMAP fitting and applying Jabbour staging.",
            len(df),
        )
        df["Clinical_Jabbour_Stage"] = classify_jabbour_dataframe(df)

    csv_path = os.path.join(abs_out_dir, "sspe_cohort_analysis.csv")
    df.to_csv(csv_path, index=False)
    logger.info("Saved %d burst rows to '%s'.", len(df), csv_path)
    logger.info("Saved float32 waveform shards to '%s'.", waveforms_dir)

    if legacy_npz and legacy_waveforms:
        legacy_path = os.path.join(abs_out_dir, "burst_waveforms.npz")
        np.savez_compressed(legacy_path, **legacy_waveforms)
        logger.info("Saved legacy monolithic waveforms to '%s'.", legacy_path)

    return df


# ==============================================================================
# 5. CLI & Interactive Entry Point
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SSPE Computational Neurology Suite (Inference, HITL & Labelling)",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "label", "single"],
        default="auto",
        help="Execution mode: 'auto' (cohort), 'single' (first/target EDF), or 'label' (manual GUI).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory of EDF files (or path to a single EDF in --mode single). Defaults to data/test or data/train.",
    )
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS_PATH,
        help="Path to trained model weights (defaults to sspe_transformer_v3.pth with v2/v1 fallback).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for CSV, waveform shards, cohort_models.joblib, and grammar NPZ.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "gpu", "npu", "cpu", "cuda"],
        default="auto",
        help="Hardware acceleration target for InferenceEngine.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="SSPE burst detection probability threshold (defaults to checkpoint optimal_threshold or 0.40).",
    )
    parser.add_argument(
        "--auto-accept",
        action="store_true",
        help="Skip HITL validation GUI and automatically accept all detected bursts.",
    )
    parser.add_argument(
        "--interpolate-bads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable spherical-spline interpolation for <=4 bad channels.",
    )
    parser.add_argument(
        "--montage",
        choices=["original", "average", "laplacian"],
        default=None,
        help="Spatial EEG re-referencing montage (defaults to checkpoint preprocessing_config or 'average').",
    )
    parser.add_argument(
        "--legacy-npz",
        action="store_true",
        help="Additionally export legacy monolithic burst_waveforms.npz inside --out-dir.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted cohort run by reusing completed per-recording checkpoints in waveforms/_patient_meta/.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Process at most the first N EDF files.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging verbosity (DEBUG, INFO, WARNING, ERROR).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive terminal mode prompt.",
    )
    return parser


def _run_interactive_menu() -> None:
    print("\n" + "=" * 60)
    print(" SSPE COMPUTATIONAL NEUROLOGY SUITE")
    print("=" * 60)
    print("[1] Run Automated AI Pipeline (Clinical Extraction & Clustering)")
    print("[2] Run Continuous Manual Labelling GUI (Training Data Gen)")
    print("=" * 60)

    try:
        choice = input("\nSelect Mode (1 or 2): ").strip()
    except EOFError:
        choice = "1"

    if choice == "2":
        train_dir = os.path.abspath("data/train")
        if not os.path.exists(train_dir):
            logger.error("Training folder not found: %s", train_dir)
            sys.exit(1)
        all_edfs = deduplicate_edf_paths(train_dir)
        unlabeled = [
            f for f in all_edfs if not os.path.exists(f"{os.path.splitext(f)[0]}_events.tsv")
        ]
        if not unlabeled:
            logger.info("All %d files in %s are already labelled.", len(all_edfs), train_dir)
            return
        logger.info("Found %d unlabelled file(s). Launching Labelling GUI...", len(unlabeled))
        _gui = ManualLabellingGUI(unlabeled, out_dir=train_dir)
        plt.show(block=True)
        return

    test_dir = os.path.abspath("data/test")
    if not os.path.exists(test_dir):
        logger.error("Test folder not found: %s", test_dir)
        sys.exit(1)
    edf_files = deduplicate_edf_paths(test_dir)
    if not edf_files:
        logger.error("No EDF files found in %s", test_dir)
        sys.exit(1)
    try:
        auto_choice = input("\nEnable Auto-Accept Mode? (y/n): ").strip().lower()
    except EOFError:
        auto_choice = "n"

    analyze_cohort(
        edf_files=edf_files,
        weights_path=None,
        out_dir=".",
        device="auto",
        threshold=None,
        auto_accept=(auto_choice == "y"),
    )


def main(argv: Sequence[str] | None = None) -> None:
    _STOP_EVENT.clear()
    _install_signal_handlers()
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    configure_logging(level=args.log_level, name="compneuro")
    configure_logging(level=args.log_level, name="sspe_core")

    if (len(raw_argv) == 0 and argv is None) or args.interactive:
        _run_interactive_menu()
        return

    if args.mode == "label":
        data_dir = os.path.abspath(args.data_dir or "data/train")
        out_dir = os.path.abspath(args.out_dir or data_dir)
        if not os.path.exists(data_dir):
            logger.error("Data directory not found: %s", data_dir)
            sys.exit(1)
        all_edfs = [data_dir] if os.path.isfile(data_dir) else deduplicate_edf_paths(data_dir)
        unlabeled = [
            f
            for f in all_edfs
            if not os.path.exists(os.path.join(out_dir, f"{extract_patient_id(f)}_events.tsv"))
            and not os.path.exists(f"{os.path.splitext(f)[0]}_events.tsv")
        ]
        if not unlabeled:
            logger.info("All %d EDF file(s) already labelled.", len(all_edfs))
            return
        label_montage = args.montage or "average"
        sig_cfg = SignalConfig(montage_mode=label_montage)
        _gui = ManualLabellingGUI(
            unlabeled,
            out_dir=out_dir,
            sig_cfg=sig_cfg,
            interpolate_bads=args.interpolate_bads,
            montage=label_montage,
        )
        plt.show(block=True)
        return

    data_target = args.data_dir or "data/test"
    out_dir = args.out_dir or "."

    if not os.path.exists(data_target):
        logger.error("Input path not found: %s", data_target)
        sys.exit(1)

    if os.path.isfile(data_target):
        edf_files = [os.path.abspath(data_target)]
    else:
        edf_files = deduplicate_edf_paths(data_target)

    if not edf_files:
        logger.error("No EDF files found in '%s'.", data_target)
        sys.exit(1)

    if args.mode == "single" and len(edf_files) > 1:
        logger.info("--mode single selected; processing first EDF '%s'.", edf_files[0])
        edf_files = [edf_files[0]]

    analyze_cohort(
        edf_files=edf_files,
        weights_path=args.weights,
        out_dir=out_dir,
        device=args.device,
        threshold=args.threshold,
        auto_accept=args.auto_accept,
        interpolate_bads=args.interpolate_bads,
        montage=args.montage,
        legacy_npz=args.legacy_npz,
        resume=args.resume,
        max_files=args.max_files,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
