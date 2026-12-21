"""Single-source-of-truth configuration dataclasses and schemas for sspe_core."""

from __future__ import annotations

from dataclasses import dataclass, field


FEATURE_SCHEMA_8D: tuple[str, ...] = (
    "scaled_absolute_v",
    "relative_amplitude",
    "delta_ratio",
    "spec_entropy",
    "burst_width_sec",
    "sharpness",
    "cwt_delta_plv",
    "cwt_suppression_db",
)

FEATURE_SCHEMA_14D: tuple[str, ...] = FEATURE_SCHEMA_8D + (
    "spatial_generality",
    "electrode_pop_ratio",
    "frontal_eog_ratio",
    "emg_hf_ratio",
    "macro_periodicity_4_16s",
    "fast_rhythmicity_05_35hz",
)

FEATURE_SCHEMA: tuple[str, ...] = FEATURE_SCHEMA_14D

STANDARD_10_20: tuple[str, ...] = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "O2",
)

CLUSTER_ORDER: tuple[str, ...] = (
    "Cluster Stage 1 (Classic)",
    "Cluster Stage 2 (Transitional)",
    "Cluster Stage 3 (Burnout)",
)

CLUSTER_COLOR_MAP: dict[str, str] = {
    "Cluster Stage 1 (Classic)": "#4B9cd3",
    "Cluster Stage 2 (Transitional)": "#f2a900",
    "Cluster Stage 3 (Burnout)": "#d9534f",
}

JABBOUR_STAGES: tuple[str, ...] = (
    "Stage I (Early)",
    "Stage II (Classic)",
    "Stage III (Severe)",
    "Stage IV (Terminal)",
)

CLASS_NAMES_3: tuple[str, ...] = (
    "SSPE",
    "ARTIFACT",
    "BACKGROUND",
)

CLASS_NAMES_4: tuple[str, ...] = (
    "SSPE",
    "ARTIFACT",
    "BACKGROUND",
    "NON_SSPE_NEURO",
)

CLASS_MAP: dict[str, int] = {
    "SSPE": 0,
    "ARTIFACT": 1,
    "BACKGROUND": 2,
    "NON_SSPE_NEURO": 3,
}


@dataclass(frozen=True)
class SignalConfig:
    """EEG preprocessing, windowing, and Morlet CWT configuration."""

    fs: int = 256
    window_sec: float = 8.0
    window_samples: int = 2048
    step_sec: float = 0.25
    step_samples: int = 64
    notch_hz: float = 50.0
    l_freq_hz: float = 0.5
    h_freq_hz: float = 30.0
    iqr_floor_uv: float = 10.0
    broken_channel_uv: float = 2000.0
    flat_channel_std_uv: float = 1e-6
    standard_10_20: tuple[str, ...] = STANDARD_10_20
    left_idx: tuple[int, ...] = (0, 2, 3, 7, 8, 12, 13, 17)
    right_idx: tuple[int, ...] = (1, 6, 5, 11, 10, 16, 15, 18)
    cwt_freqs: tuple[float, ...] = tuple(float(f) for f in range(1, 31))
    montage_mode: str = "average"

    def to_dict(self) -> dict:
        """Return a JSON/torch-safe primitive dictionary representation."""
        return {
            "fs": int(self.fs),
            "window_sec": float(self.window_sec),
            "window_samples": int(self.window_samples),
            "step_sec": float(self.step_sec),
            "step_samples": int(self.step_samples),
            "notch_hz": float(self.notch_hz),
            "l_freq_hz": float(self.l_freq_hz),
            "h_freq_hz": float(self.h_freq_hz),
            "iqr_floor_uv": float(self.iqr_floor_uv),
            "broken_channel_uv": float(self.broken_channel_uv),
            "flat_channel_std_uv": float(self.flat_channel_std_uv),
            "channels": list(self.standard_10_20),
            "left_idx": list(self.left_idx),
            "right_idx": list(self.right_idx),
            "cwt_freqs": list(self.cwt_freqs),
            "montage_mode": str(self.montage_mode),
        }


@dataclass(frozen=True)
class ModelConfig:
    """RadermeckerTransformer architecture hyperparameters."""

    num_channels: int = 19
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 3
    num_clinical_classes: int = 4
    num_patients: int = 35
    cond_dim: int = 14
    dropout: float = 0.2
    norm_mode: str = "zscore"

    def to_dict(self) -> dict:
        """Return a JSON/torch-safe primitive dictionary representation."""
        return {
            "num_channels": int(self.num_channels),
            "d_model": int(self.d_model),
            "nhead": int(self.nhead),
            "num_layers": int(self.num_layers),
            "num_clinical_classes": int(self.num_clinical_classes),
            "num_patients": int(self.num_patients),
            "cond_dim": int(self.cond_dim),
            "dropout": float(self.dropout),
            "norm_mode": str(self.norm_mode),
        }


@dataclass(frozen=True)
class InferenceConfig:
    """Runtime inference, PAZ warning, and NMS configuration."""

    batch_size: int = 64
    threshold: float = 0.40
    paz_low: float = 0.40
    paz_high: float = 0.60
    nms_refractory_sec: float = 2.5
    device_order: tuple[str, ...] = ("GPU", "NPU", "CPU")


@dataclass(frozen=True)
class StagingConfig:
    """Cohort clustering, HMM smoothing, and Jabbour clinical staging configuration."""

    pi_cov_multiplier: float = 120.0
    CLUSTER_ORDER: tuple[str, ...] = CLUSTER_ORDER
    CLUSTER_COLOR_MAP: dict[str, str] = field(
        default_factory=lambda: dict(CLUSTER_COLOR_MAP)
    )
    JABBOUR_STAGES: tuple[str, ...] = JABBOUR_STAGES
