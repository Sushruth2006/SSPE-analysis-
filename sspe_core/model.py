"""Multimodal FiLM-Gated Conformer architecture, NPU-flattened wrapper, and FocalLoss."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from sspe_core.config import FEATURE_SCHEMA, ModelConfig


class GradientReversalLayer(Function):
    """Gradient Reversal Layer for patient-invariant adversarial domain adaptation."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output.neg() * ctx.alpha, None


class MultiscaleCNNBlock(nn.Module):
    """Multi-scale 1D CNN front-end extracting spike and slow-wave morphology tokens."""

    def __init__(self, in_channels: int, d_model: int) -> None:
        super().__init__()
        branch_dim = d_model // 4

        self.branch1 = nn.Conv1d(in_channels, branch_dim, kernel_size=15, padding=7)
        self.branch2 = nn.Conv1d(in_channels, branch_dim, kernel_size=31, padding=15)
        self.branch3 = nn.Conv1d(in_channels, branch_dim, kernel_size=63, padding=31)
        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_dim, kernel_size=1),
        )

        self.project = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.bn = nn.BatchNorm1d(d_model)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=8, stride=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        out = torch.cat([b1, b2, b3, b4], dim=1)
        out = self.project(out)
        out = self.bn(out)
        out = self.relu(out)
        return self.pool(out)


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) conditioning wave tokens with 8D or 14D biophysics.

    Supports both:
    - `norm_mode="zscore"`: `log1p` on heavy-tailed indices `(0, 1, 5)` + train-fit z-score buffers
      (preserves absolute voltage/SNR/sharpness magnitude across samples; indices `9` and `10`
      are already `log1p`-scaled at extraction time, and `8, 11, 12, 13` are bounded).
    - `norm_mode="layernorm"`: legacy `nn.LayerNorm(cond_dim)` for backward compatibility with
      legacy `sspe_transformer_weights.pth`.
    """

    _LOG1P_INDICES: tuple[int, ...] = (0, 1, 5)

    def __init__(
        self,
        cond_dim: int = 14,
        feature_dim: int = 64,
        norm_mode: str = "zscore",
        log1p_indices: Sequence[int] = (0, 1, 5),
    ) -> None:
        super().__init__()
        mode = norm_mode.lower().strip()
        if mode not in ("zscore", "layernorm"):
            raise ValueError(f"Unsupported FiLM norm_mode '{norm_mode}'. Use 'zscore' or 'layernorm'.")
        self.cond_dim = int(cond_dim)
        self.feature_dim = int(feature_dim)
        self.norm_mode = mode
        self.log1p_indices: tuple[int, ...] = tuple(
            sorted({int(i) for i in log1p_indices if 0 <= int(i) < self.cond_dim})
        )

        if self.norm_mode == "layernorm":
            self.norm: nn.Module | None = nn.LayerNorm(cond_dim)
        else:
            self.norm = None
            self.register_buffer("phys_mean", torch.zeros(cond_dim, dtype=torch.float32))
            self.register_buffer("phys_std", torch.ones(cond_dim, dtype=torch.float32))

        self.gamma = nn.Linear(cond_dim, feature_dim)
        self.beta = nn.Linear(cond_dim, feature_dim)

        nn.init.normal_(self.gamma.weight, std=0.01)
        nn.init.zeros_(self.gamma.bias)
        nn.init.normal_(self.beta.weight, std=0.01)
        nn.init.zeros_(self.beta.bias)

    @torch.no_grad()
    def set_physics_stats(self, phys_array: torch.Tensor | Any) -> None:
        """Fit `phys_mean` and `phys_std` buffers from training-set physics vectors (N, cond_dim)."""
        if self.norm_mode != "zscore":
            return
        tensor = torch.as_tensor(phys_array, dtype=torch.float32, device=self.phys_mean.device)
        transformed = self._transform_raw_condition(tensor)
        mean = transformed.mean(dim=0)
        std = transformed.std(dim=0, unbiased=False).clamp(min=1e-6)
        self.phys_mean.copy_(mean)
        self.phys_std.copy_(std)

    def _transform_raw_condition(self, condition: torch.Tensor) -> torch.Tensor:
        if self.norm_mode != "zscore":
            return condition
        # Build log1p mask without in-place slice scatter for clean ONNX tracing
        cols = []
        log_set = set(self.log1p_indices)
        for j in range(self.cond_dim):
            col = condition[:, j : j + 1]
            if j in log_set:
                col = torch.log1p(torch.clamp(col, min=0.0))
            cols.append(col)
        return torch.cat(cols, dim=1)

    def normalize_condition(self, condition: torch.Tensor) -> torch.Tensor:
        """Normalize physics condition vector according to `norm_mode`."""
        if self.norm_mode == "layernorm":
            assert self.norm is not None
            return self.norm(condition)
        transformed = self._transform_raw_condition(condition)
        return (transformed - self.phys_mean) / self.phys_std.clamp(min=1e-6)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        cond_normalized = self.normalize_condition(condition)
        g = self.gamma(cond_normalized).unsqueeze(1)
        b = self.beta(cond_normalized).unsqueeze(1)
        return (1.0 + g) * x + b

    @torch.no_grad()
    def compute_attribution(self, condition: torch.Tensor) -> dict[str, Any]:
        """Compute per-feature FiLM gating activations and attribution importance scores."""
        cond_norm = self.normalize_condition(condition)
        g = self.gamma(cond_norm)
        b = self.beta(cond_norm)
        w_mag = self.gamma.weight.abs().mean(dim=0) + self.beta.weight.abs().mean(dim=0)
        importance = cond_norm.abs() * w_mag.unsqueeze(0)
        feature_names = (
            FEATURE_SCHEMA[: self.cond_dim]
            if self.cond_dim <= len(FEATURE_SCHEMA)
            else tuple(f"feature_{i}" for i in range(self.cond_dim))
        )
        return {
            "cond_normalized": cond_norm,
            "gamma": g,
            "beta": b,
            "feature_importance": importance,
            "feature_names": feature_names,
        }


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding over temporal CNN tokens."""

    def __init__(self, d_model: int, max_len: int = 2000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class RadermeckerTransformer(nn.Module):
    """Multimodal FiLM-Gated Conformer with adversarial patient discriminator."""

    def __init__(
        self,
        num_channels: int = 19,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        num_clinical_classes: int = 4,
        num_patients: int = 35,
        cond_dim: int = 14,
        dropout: float = 0.2,
        norm_mode: str = "zscore",
        log1p_indices: Sequence[int] = (0, 1, 5),
    ) -> None:
        super().__init__()
        self.config = ModelConfig(
            num_channels=num_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            num_clinical_classes=num_clinical_classes,
            num_patients=num_patients,
            cond_dim=cond_dim,
            dropout=dropout,
            norm_mode=norm_mode,
        )

        self.multiscale_cnn = MultiscaleCNNBlock(num_channels, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.film_gating = FiLMLayer(
            cond_dim=cond_dim,
            feature_dim=d_model,
            norm_mode=norm_mode,
            log1p_indices=log1p_indices,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.clinical_classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, num_clinical_classes),
        )
        self.patient_discriminator = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, num_patients),
        )

    def _encode_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_layers: list[torch.Tensor] = []
        for layer in self.transformer_encoder.layers:
            attn_out, attn_w = layer.self_attn(
                x, x, x, need_weights=True, average_attn_weights=False
            )
            x = layer.norm1(x + layer.dropout1(attn_out))
            x = layer.norm2(x + layer._ff_block(x))
            attn_layers.append(attn_w)  # (B, nhead, T, T)

        if self.transformer_encoder.norm is not None:
            x = self.transformer_encoder.norm(x)

        attn_stack = torch.stack(attn_layers, dim=1)  # (B, num_layers, nhead, T, T)
        return x, attn_stack

    def forward(
        self,
        x: torch.Tensor,
        physics_features: torch.Tensor,
        alpha: float = 1.0,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        wave_tokens = self.multiscale_cnn(x)
        wave_tokens = wave_tokens.permute(0, 2, 1)
        wave_tokens = self.pos_encoder(wave_tokens)

        gated_sequence = self.film_gating(wave_tokens, physics_features)

        if return_attention:
            encoded_sequence, attn_weights = self._encode_with_attention(gated_sequence)
        else:
            encoded_sequence = self.transformer_encoder(gated_sequence)
            attn_weights = None

        latent_features = torch.mean(encoded_sequence, dim=1)
        clinical_preds = self.clinical_classifier(latent_features)

        if not self.training and alpha == 0.0:
            patient_preds = None
        else:
            reversed_features = GradientReversalLayer.apply(latent_features, alpha)
            patient_preds = self.patient_discriminator(reversed_features)

        return clinical_preds, patient_preds, latent_features, attn_weights


class FlattenedTransformer(nn.Module):
    """ONNX / OpenVINO static-MHA wrapper around a trained RadermeckerTransformer."""

    def __init__(self, original_model: RadermeckerTransformer) -> None:
        super().__init__()
        self.multiscale_cnn = original_model.multiscale_cnn
        self.pos_encoder = original_model.pos_encoder
        self.film_gating = original_model.film_gating
        self.layers = original_model.transformer_encoder.layers
        self.norm = original_model.transformer_encoder.norm
        self.clinical_classifier = original_model.clinical_classifier

    @staticmethod
    def _static_mha(x: torch.Tensor, layer: nn.TransformerEncoderLayer) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape
        num_heads = layer.self_attn.num_heads
        head_dim = embed_dim // num_heads

        in_w = layer.self_attn.in_proj_weight
        in_b = layer.self_attn.in_proj_bias
        out_w = layer.self_attn.out_proj.weight
        out_b = layer.self_attn.out_proj.bias

        qkv = torch.matmul(x, in_w.t()) + in_b
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

        scale = float(head_dim) ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, v).transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        return torch.matmul(context, out_w.t()) + out_b

    def forward(self, x: torch.Tensor, physics_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wave_tokens = self.multiscale_cnn(x).permute(0, 2, 1)
        wave_tokens = wave_tokens + self.pos_encoder.pe[:, : wave_tokens.shape[1], :].to(
            wave_tokens.device
        )
        x_seq = self.film_gating(wave_tokens, physics_features)

        for layer in self.layers:
            attn_out = self._static_mha(x_seq, layer)
            x_seq = layer.norm1(x_seq + layer.dropout1(attn_out))
            x_seq = layer.norm2(x_seq + layer._ff_block(x_seq))

        if self.norm is not None:
            x_seq = self.norm(x_seq)

        latent_out = x_seq.mean(dim=1)
        clinical_out = self.clinical_classifier(latent_out)
        return clinical_out, latent_out


class FocalLoss(nn.Module):
    """
    Canonical Lin et al. (2017) Focal Loss:
    computes unweighted `ce_raw` first so `pt = exp(-ce_raw)` is exact,
    then multiplies by normalized class weights `alpha`.
    """

    def __init__(
        self,
        alpha: torch.Tensor | Sequence[float] | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
        normalize_alpha: bool = True,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction

        if alpha is not None:
            alpha_t = torch.as_tensor(alpha, dtype=torch.float32)
            if normalize_alpha and alpha_t.numel() > 0:
                mean_val = float(alpha_t.mean().item())
                if mean_val > 0.0:
                    alpha_t = alpha_t / mean_val
            self.register_buffer("alpha", alpha_t)
        else:
            self.alpha: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_raw = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_raw)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_raw

        if self.alpha is not None:
            alpha_vec = self.alpha.to(device=inputs.device, dtype=inputs.dtype)
            focal_loss = alpha_vec[targets] * focal_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss
