"""Self-describing checkpoint persistence with backward compatibility for legacy OrderedDict weights."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
import subprocess
from collections import OrderedDict
from typing import Any, Mapping

import numpy as np
import torch

from sspe_core.config import (
    CLASS_MAP,
    CLASS_NAMES_3,
    FEATURE_SCHEMA,
    FEATURE_SCHEMA_8D,
    ModelConfig,
    SignalConfig,
)
from sspe_core.model import RadermeckerTransformer


def _get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def infer_model_config_from_state_dict(state_dict: Mapping[str, torch.Tensor]) -> ModelConfig:
    """Infer architecture hyperparameters and FiLM normalization mode from a raw state_dict."""
    num_channels = int(state_dict["multiscale_cnn.branch1.weight"].shape[1])
    d_model = int(state_dict["multiscale_cnn.project.weight"].shape[0])
    cond_dim = int(state_dict["film_gating.gamma.weight"].shape[1])
    num_clinical_classes = int(state_dict["clinical_classifier.2.weight"].shape[0])

    if "patient_discriminator.2.weight" in state_dict:
        num_patients = int(state_dict["patient_discriminator.2.weight"].shape[0])
    else:
        num_patients = 1

    layer_indices = set()
    prefix = "transformer_encoder.layers."
    for key in state_dict.keys():
        if key.startswith(prefix):
            rest = key[len(prefix) :]
            idx_str = rest.split(".", 1)[0]
            if idx_str.isdigit():
                layer_indices.add(int(idx_str))
    num_layers = len(layer_indices) if layer_indices else 3

    norm_mode = "layernorm" if "film_gating.norm.weight" in state_dict else "zscore"
    nhead = 4 if d_model % 4 == 0 else 1

    return ModelConfig(
        num_channels=num_channels,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        num_clinical_classes=num_clinical_classes,
        num_patients=num_patients,
        cond_dim=cond_dim,
        dropout=0.2,
        norm_mode=norm_mode,
    )


def _to_weights_only_safe(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays, Paths, and nested structures into `weights_only=True`-safe primitives."""
    # Check NumPy scalar subclasses BEFORE Python builtins because np.float64 subclasses float!
    if obj is None:
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _to_weights_only_safe(obj.tolist())
    if isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_weights_only_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_weights_only_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _to_weights_only_safe(obj.item())
        except Exception:
            pass
    return str(obj)


def _sanitize_calibration(calibration: Mapping[str, Any] | None) -> dict[str, Any]:
    """Ensure calibration dict contains only weights_only-safe primitives."""
    if not calibration:
        return {"temperature": 1.0, "optimal_threshold": 0.40}
    out = _to_weights_only_safe(dict(calibration))
    if out.get("class_bias") is not None:
        out["class_bias"] = [float(x) for x in out["class_bias"]]
    if "temperature" not in out:
        out["temperature"] = 1.0
    if "optimal_threshold" not in out:
        out["optimal_threshold"] = 0.40
    return out


def build_signal_config_from_meta(
    meta: Mapping[str, Any] | None,
    montage_override: str | None = None,
) -> SignalConfig:
    """Construct a `SignalConfig` honoring checkpoint `preprocessing_config` with optional montage override."""
    pre = dict((meta or {}).get("preprocessing_config") or {})
    kwargs: dict[str, Any] = {}
    for field_name in (
        "fs",
        "l_freq_hz",
        "h_freq_hz",
        "notch_hz",
        "window_sec",
        "step_sec",
        "broken_channel_uv",
        "flat_channel_std_uv",
        "iqr_floor_uv",
        "montage_mode",
    ):
        if field_name in pre and pre[field_name] is not None:
            kwargs[field_name] = pre[field_name]
    if "lowcut_hz" in pre and "l_freq_hz" not in kwargs and pre["lowcut_hz"] is not None:
        kwargs["l_freq_hz"] = pre["lowcut_hz"]
    if "highcut_hz" in pre and "h_freq_hz" not in kwargs and pre["highcut_hz"] is not None:
        kwargs["h_freq_hz"] = pre["highcut_hz"]
    if montage_override is not None:
        kwargs["montage_mode"] = str(montage_override)
    return SignalConfig(**kwargs)


def _default_class_map_for_count(num_classes: int) -> dict[str, int]:
    if int(num_classes) == 3:
        return {name: idx for idx, name in enumerate(CLASS_NAMES_3)}
    return dict(CLASS_MAP)


def _default_feature_schema_for_dim(cond_dim: int) -> list[str]:
    if int(cond_dim) == 8:
        return list(FEATURE_SCHEMA_8D)
    if int(cond_dim) <= len(FEATURE_SCHEMA):
        return list(FEATURE_SCHEMA[: int(cond_dim)])
    return [f"feature_{i}" for i in range(int(cond_dim))]


def save_checkpoint(
    path: str,
    model: RadermeckerTransformer,
    model_config: ModelConfig | None = None,
    signal_config: SignalConfig | None = None,
    class_map: Mapping[str, int] | None = None,
    patient_map: Mapping[str, int] | None = None,
    calibration: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    epoch: int | None = None,
) -> str:
    """Save a v2.0/v3.0 self-describing `weights_only=True`-safe checkpoint dictionary."""
    m_cfg = model_config or getattr(model, "config", None) or infer_model_config_from_state_dict(
        model.state_dict()
    )
    s_cfg = signal_config or SignalConfig()

    schema_ver = "3.0" if (m_cfg.cond_dim >= 14 or m_cfg.num_clinical_classes >= 4) else "2.0"
    eff_class_map = (
        dict(class_map)
        if class_map is not None
        else _default_class_map_for_count(m_cfg.num_clinical_classes)
    )
    eff_feature_schema = _default_feature_schema_for_dim(m_cfg.cond_dim)

    payload: dict[str, Any] = {
        "schema_version": schema_ver,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "model_config": _to_weights_only_safe(m_cfg.to_dict()),
        "preprocessing_config": _to_weights_only_safe(s_cfg.to_dict()),
        "feature_schema": eff_feature_schema,
        "class_map": {str(k): int(v) for k, v in eff_class_map.items()},
        "patient_map": {str(k): int(v) for k, v in (patient_map or {}).items()},
        "calibration": _sanitize_calibration(calibration),
        "metrics": _to_weights_only_safe(dict(metrics or {})),
        "epoch": int(epoch) if epoch is not None else None,
        "state_dict": model.state_dict(),
    }

    abs_path = os.path.abspath(path)
    out_dir = os.path.dirname(abs_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, abs_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return abs_path


def load_checkpoint(
    path: str,
    device: str | torch.device = "cpu",
    for_inference: bool = True,
    strict: bool = True,
) -> tuple[RadermeckerTransformer, dict[str, Any]]:
    """
    Load either a v2.0/v3.0 wrapped checkpoint (`sspe_transformer_v2.pth`, `sspe_transformer_v3.pth`)
    or a legacy raw `OrderedDict` state_dict (`sspe_transformer_weights.pth`), inferring
    cond_dim (8 vs 14), num_clinical_classes (3 vs 4), and FiLM norm_mode.
    """
    torch_device = torch.device(device)
    raw_obj = torch.load(path, map_location=torch_device, weights_only=True)

    if isinstance(raw_obj, Mapping) and "state_dict" in raw_obj:
        schema_version = str(raw_obj.get("schema_version", "2.0"))
        state_dict = raw_obj["state_dict"]
        m_dict = dict(raw_obj.get("model_config") or {})
        inferred = infer_model_config_from_state_dict(state_dict)
        model_cfg = ModelConfig(
            num_channels=int(m_dict.get("num_channels", inferred.num_channels)),
            d_model=int(m_dict.get("d_model", inferred.d_model)),
            nhead=int(m_dict.get("nhead", inferred.nhead)),
            num_layers=int(m_dict.get("num_layers", inferred.num_layers)),
            num_clinical_classes=int(
                m_dict.get("num_clinical_classes", inferred.num_clinical_classes)
            ),
            num_patients=int(m_dict.get("num_patients", inferred.num_patients)),
            cond_dim=int(m_dict.get("cond_dim", inferred.cond_dim)),
            dropout=float(m_dict.get("dropout", inferred.dropout)),
            norm_mode=str(m_dict.get("norm_mode", inferred.norm_mode)),
        )
        meta: dict[str, Any] = {
            "schema_version": schema_version,
            "created_utc": raw_obj.get("created_utc"),
            "git_commit": raw_obj.get("git_commit"),
            "model_config": model_cfg.to_dict(),
            "preprocessing_config": dict(raw_obj.get("preprocessing_config") or SignalConfig().to_dict()),
            "feature_schema": list(
                raw_obj.get("feature_schema") or _default_feature_schema_for_dim(model_cfg.cond_dim)
            ),
            "class_map": dict(
                raw_obj.get("class_map") or _default_class_map_for_count(model_cfg.num_clinical_classes)
            ),
            "patient_map": dict(raw_obj.get("patient_map") or {}),
            "calibration": _sanitize_calibration(raw_obj.get("calibration")),
            "metrics": dict(raw_obj.get("metrics") or {}),
            "epoch": raw_obj.get("epoch"),
        }
    elif isinstance(raw_obj, (OrderedDict, Mapping)):
        state_dict = dict(raw_obj)
        model_cfg = infer_model_config_from_state_dict(state_dict)
        meta = {
            "schema_version": "legacy-raw-state-dict",
            "created_utc": None,
            "git_commit": None,
            "model_config": model_cfg.to_dict(),
            "preprocessing_config": SignalConfig().to_dict(),
            "feature_schema": _default_feature_schema_for_dim(model_cfg.cond_dim),
            "class_map": _default_class_map_for_count(model_cfg.num_clinical_classes),
            "patient_map": {},
            "calibration": {"temperature": 1.0, "optimal_threshold": 0.40},
            "metrics": {},
            "epoch": None,
        }
    else:
        raise TypeError(f"Unsupported checkpoint object type: {type(raw_obj)}")

    load_cfg = model_cfg
    sd_to_load = dict(state_dict)

    if for_inference:
        sd_to_load = {
            k: v for k, v in sd_to_load.items() if not k.startswith("patient_discriminator.")
        }
        load_cfg = ModelConfig(
            num_channels=model_cfg.num_channels,
            d_model=model_cfg.d_model,
            nhead=model_cfg.nhead,
            num_layers=model_cfg.num_layers,
            num_clinical_classes=model_cfg.num_clinical_classes,
            num_patients=1,
            cond_dim=model_cfg.cond_dim,
            dropout=model_cfg.dropout,
            norm_mode=model_cfg.norm_mode,
        )

    model = RadermeckerTransformer(
        num_channels=load_cfg.num_channels,
        d_model=load_cfg.d_model,
        nhead=load_cfg.nhead,
        num_layers=load_cfg.num_layers,
        num_clinical_classes=load_cfg.num_clinical_classes,
        num_patients=load_cfg.num_patients,
        cond_dim=load_cfg.cond_dim,
        dropout=load_cfg.dropout,
        norm_mode=load_cfg.norm_mode,
    ).to(torch_device)

    if for_inference:
        missing, unexpected = model.load_state_dict(sd_to_load, strict=False)
        bad_missing = [k for k in missing if not k.startswith("patient_discriminator.")]
        if strict and (bad_missing or unexpected):
            raise RuntimeError(
                f"Checkpoint weight mismatch: missing={bad_missing}, unexpected={unexpected}"
            )
        model.eval()
    else:
        model.load_state_dict(sd_to_load, strict=strict)

    return model, meta
