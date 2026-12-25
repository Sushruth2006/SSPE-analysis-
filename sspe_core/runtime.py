"""OpenVINO (GPU -> NPU -> CPU) + PyTorch inference runtime with hash-cached ONNX & TTA."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import warnings
from typing import Any, Sequence

import numpy as np
import torch

from sspe_core.config import InferenceConfig, SignalConfig
from sspe_core.model import FlattenedTransformer, RadermeckerTransformer


logger = logging.getLogger("sspe_core.runtime")


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable NumPy softmax with optional temperature scaling and non-finite guard."""
    temp = max(float(temperature), 1e-6)
    clean = np.nan_to_num(np.asarray(logits, dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
    scaled = clean / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    denom = np.maximum(np.sum(exp_vals, axis=-1, keepdims=True), 1e-12)
    return (exp_vals / denom).astype(np.float32)


def _compute_model_hash(
    model: RadermeckerTransformer,
    batch_size: int,
    num_channels: int,
    window_samples: int,
    cond_dim: int,
) -> str:
    hasher = hashlib.sha256()
    log1p_idx = tuple(getattr(model.film_gating, "log1p_indices", ()))
    header = (
        f"bs={batch_size}|c={num_channels}|t={window_samples}|"
        f"cond={cond_dim}|cls={model.config.num_clinical_classes}|"
        f"nhead={model.config.nhead}|norm={model.config.norm_mode}|log1p={log1p_idx}"
    ).encode("utf-8")
    hasher.update(header)
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith("patient_discriminator."):
            continue
        hasher.update(name.encode("utf-8"))
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()[:16]


class InferenceEngine:
    """
    Hardware-accelerated inference engine with ordered OpenVINO routing (`GPU -> NPU -> CPU`),
    hash-cached single-file ONNX export, `AsyncInferQueue`, temperature-scaled TTA averaging,
    and seamless PyTorch CPU/CUDA fallback.
    """

    def __init__(
        self,
        model: RadermeckerTransformer,
        inference_cfg: InferenceConfig | None = None,
        signal_cfg: SignalConfig | None = None,
        cache_dir: str = "./npu_cache",
        temperature: float = 1.0,
        class_bias: Sequence[float] | np.ndarray | None = None,
        enable_openvino: bool = True,
        pytorch_device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.inf_cfg = inference_cfg or InferenceConfig()
        self.sig_cfg = signal_cfg or SignalConfig()
        self.cache_dir = os.path.abspath(cache_dir)
        self.temperature = float(temperature)
        if class_bias is not None:
            bias_arr = np.asarray(class_bias, dtype=np.float32).ravel()
            n_cls = int(self.model.config.num_clinical_classes)
            if bias_arr.shape[0] != n_cls:
                raise ValueError(
                    f"class_bias length ({bias_arr.shape[0]}) must match num_clinical_classes ({n_cls})."
                )
            self.class_bias: np.ndarray | None = bias_arr
        else:
            self.class_bias = None

        if pytorch_device is not None:
            self.pt_device = torch.device(pytorch_device)
        else:
            self.pt_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.pt_device)

        self.backend_name: str = f"pytorch:{self.pt_device.type}"
        self.use_openvino: bool = False
        self.compiled_model: Any = None
        self.infer_queue: Any = None
        self.onnx_path: str | None = None
        self._ov_lock = threading.Lock()

        if enable_openvino:
            self._init_openvino()

    def _export_single_file_onnx(self, onnx_path: str) -> None:
        flat_model = FlattenedTransformer(self.model.to("cpu")).eval()
        bs = int(self.inf_cfg.batch_size)
        n_ch = int(self.model.config.num_channels)
        win_len = int(self.sig_cfg.window_samples)
        cond_dim = int(self.model.config.cond_dim)

        dummy_x = torch.zeros(bs, n_ch, win_len, dtype=torch.float32)
        dummy_phys = torch.zeros(bs, cond_dim, dtype=torch.float32)

        os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
        tmp_onnx = f"{onnx_path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    torch.onnx.export(
                        flat_model,
                        (dummy_x, dummy_phys),
                        tmp_onnx,
                        export_params=True,
                        opset_version=18,
                        do_constant_folding=True,
                        external_data=False,
                        input_names=["eeg_window", "physics_features"],
                        output_names=["clinical_out", "latent_out"],
                    )
                except Exception:
                    # Fallback to legacy TorchScript-based exporter if dynamo=True splits external data
                    torch.onnx.export(
                        flat_model,
                        (dummy_x, dummy_phys),
                        tmp_onnx,
                        export_params=True,
                        opset_version=17,
                        do_constant_folding=True,
                        dynamo=False,
                        input_names=["eeg_window", "physics_features"],
                        output_names=["clinical_out", "latent_out"],
                    )
            os.replace(tmp_onnx, onnx_path)
        finally:
            if os.path.exists(tmp_onnx):
                try:
                    os.remove(tmp_onnx)
                except OSError:
                    pass

    def _init_openvino(self) -> None:
        try:
            import openvino as ov
        except ImportError:
            logger.info("OpenVINO not installed; using PyTorch runtime.")
            return

        model_hash = _compute_model_hash(
            self.model,
            batch_size=self.inf_cfg.batch_size,
            num_channels=self.model.config.num_channels,
            window_samples=self.sig_cfg.window_samples,
            cond_dim=self.model.config.cond_dim,
        )
        hash_cache_dir = os.path.join(self.cache_dir, model_hash)
        os.makedirs(hash_cache_dir, exist_ok=True)
        onnx_path = os.path.join(hash_cache_dir, f"sspe_{model_hash}.onnx")

        if not os.path.exists(onnx_path):
            try:
                self._export_single_file_onnx(onnx_path)
            except Exception as exc:
                logger.warning("ONNX export failed (%s); falling back to PyTorch.", exc)
                self.model.to(self.pt_device)
                return

        self.model.to(self.pt_device)
        self.onnx_path = onnx_path

        core = ov.Core()
        core.set_property({"CACHE_DIR": hash_cache_dir})
        available = set(core.available_devices)
        try:
            ov_model = core.read_model(onnx_path)
        except Exception as exc:
            logger.warning("Cached ONNX read failed (%s); re-exporting once.", exc)
            try:
                self._export_single_file_onnx(onnx_path)
                self.model.to(self.pt_device)
                ov_model = core.read_model(onnx_path)
            except Exception as exc2:
                logger.warning("ONNX re-export failed (%s); falling back to PyTorch.", exc2)
                self.model.to(self.pt_device)
                return

        for dev in self.inf_cfg.device_order:
            if dev not in available:
                continue
            try:
                compile_cfg = {"PERFORMANCE_HINT": "THROUGHPUT", "CACHE_DIR": hash_cache_dir}
                try:
                    compiled = core.compile_model(ov_model, device_name=dev, config=compile_cfg)
                except Exception:
                    compiled = core.compile_model(
                        ov_model, device_name=dev, config={"CACHE_DIR": hash_cache_dir}
                    )

                self.compiled_model = compiled
                self.infer_queue = ov.AsyncInferQueue(compiled, jobs=2)
                self.use_openvino = True
                self.backend_name = f"openvino:{dev}"
                logger.info("OpenVINO acceleration enabled on %s (hash=%s).", dev, model_hash)
                return
            except Exception as exc:
                logger.warning("OpenVINO compile failed on %s (%s); trying next device.", dev, exc)

        logger.info("No OpenVINO device succeeded; using %s.", self.backend_name)

    def _infer_single_pass_ov(
        self,
        norm_windows: np.ndarray,
        phys_features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        total = norm_windows.shape[0]
        bs = int(self.inf_cfg.batch_size)
        logits_parts: list[np.ndarray] = []
        latent_parts: list[np.ndarray] = []

        out0 = self.compiled_model.output(0)
        out1 = self.compiled_model.output(1)

        n_chunks = (total + bs - 1) // bs
        results: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_chunks

        def _callback(request: Any, chunk_idx: int) -> None:
            logits = np.asarray(request.get_tensor(out0).data, dtype=np.float32).copy()
            latent = np.asarray(request.get_tensor(out1).data, dtype=np.float32).copy()
            results[chunk_idx] = (logits, latent)

        with self._ov_lock:
            self.infer_queue.set_callback(_callback)
            try:
                for chunk_idx in range(n_chunks):
                    s = chunk_idx * bs
                    e = min(s + bs, total)
                    chunk_x = norm_windows[s:e]
                    chunk_p = phys_features[s:e]
                    cur_len = e - s
                    if cur_len < bs:
                        pad = bs - cur_len
                        chunk_x = np.pad(chunk_x, ((0, pad), (0, 0), (0, 0)))
                        chunk_p = np.pad(chunk_p, ((0, pad), (0, 0)))
                    self.infer_queue.start_async(
                        {
                            0: np.ascontiguousarray(chunk_x, dtype=np.float32),
                            1: np.ascontiguousarray(chunk_p, dtype=np.float32),
                        },
                        userdata=chunk_idx,
                    )
            finally:
                self.infer_queue.wait_all()

        for chunk_idx in range(n_chunks):
            s = chunk_idx * bs
            e = min(s + bs, total)
            cur_len = e - s
            res = results[chunk_idx]
            assert res is not None
            logits_parts.append(res[0][:cur_len])
            latent_parts.append(res[1][:cur_len])

        return np.concatenate(logits_parts, axis=0), np.concatenate(latent_parts, axis=0)

    def _infer_single_pass_pt(
        self,
        norm_windows: np.ndarray,
        phys_features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        total = norm_windows.shape[0]
        bs = int(self.inf_cfg.batch_size)
        logits_parts: list[np.ndarray] = []
        latent_parts: list[np.ndarray] = []

        with torch.inference_mode():
            for s in range(0, total, bs):
                e = min(s + bs, total)
                x_t = torch.from_numpy(
                    np.ascontiguousarray(norm_windows[s:e], dtype=np.float32)
                ).to(self.pt_device)
                p_t = torch.from_numpy(
                    np.ascontiguousarray(phys_features[s:e], dtype=np.float32)
                ).to(self.pt_device)
                clin, _, lat, _ = self.model(x_t, p_t, alpha=0.0)
                logits_parts.append(clin.detach().cpu().numpy().astype(np.float32))
                latent_parts.append(lat.detach().cpu().numpy().astype(np.float32))

        return np.concatenate(logits_parts, axis=0), np.concatenate(latent_parts, axis=0)

    def predict_batch(
        self,
        norm_windows: np.ndarray,
        phys_features: np.ndarray,
        tta: bool = True,
    ) -> dict[str, np.ndarray]:
        """
        Run inference (with optional polarity-inverted TTA probability averaging) on a batch
        of `(N, C, T)` normalized windows and `(N, cond_dim)` physics vectors.
        """
        n_items = int(norm_windows.shape[0])
        if n_items == 0:
            n_cls = int(self.model.config.num_clinical_classes)
            d_mod = int(self.model.config.d_model)
            return {
                "probs": np.empty((0, n_cls), dtype=np.float32),
                "logits": np.empty((0, n_cls), dtype=np.float32),
                "latent": np.empty((0, d_mod), dtype=np.float32),
                "sspe_prob": np.empty(0, dtype=np.float32),
            }

        x_pos = np.ascontiguousarray(norm_windows, dtype=np.float32)
        p_arr = np.ascontiguousarray(phys_features, dtype=np.float32)
        if p_arr.ndim == 1:
            p_arr = p_arr[None, :]
        model_cond_dim = int(self.model.config.cond_dim)
        if p_arr.shape[1] > model_cond_dim:
            p_arr = np.ascontiguousarray(p_arr[:, :model_cond_dim], dtype=np.float32)
        elif p_arr.shape[1] < model_cond_dim:
            raise ValueError(
                f"Expected physics_features with at least {model_cond_dim} dims; got {p_arr.shape[1]}."
            )

        def _apply_calibration(logits_raw: np.ndarray) -> np.ndarray:
            if self.class_bias is not None:
                logits_adj = logits_raw + self.class_bias[None, :]
            else:
                logits_adj = logits_raw
            return softmax_np(logits_adj, temperature=self.temperature)

        def _run_one(arr_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if self.use_openvino and self.infer_queue is not None:
                try:
                    return self._infer_single_pass_ov(arr_x, p_arr)
                except Exception as exc:
                    logger.warning(
                        "OpenVINO runtime error on %s (%s); failing over to PyTorch.",
                        self.backend_name,
                        exc,
                    )
                    self.use_openvino = False
                    self.backend_name = f"pytorch:{self.pt_device.type}"
            return self._infer_single_pass_pt(arr_x, p_arr)

        logits_pos, latent_pos = _run_one(x_pos)
        probs_pos = _apply_calibration(logits_pos)

        if tta:
            logits_neg, latent_neg = _run_one(-x_pos)
            probs_neg = _apply_calibration(logits_neg)
            probs = (0.5 * (probs_pos + probs_neg)).astype(np.float32)
            logits = (0.5 * (logits_pos + logits_neg)).astype(np.float32)
            latent = (0.5 * (latent_pos + latent_neg)).astype(np.float32)
        else:
            probs = probs_pos
            logits = logits_pos
            latent = latent_pos

        return {
            "probs": probs,
            "logits": logits,
            "latent": latent,
            "sspe_prob": probs[:, 0].astype(np.float32, copy=False),
        }
