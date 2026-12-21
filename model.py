"""Backward-compatible root re-export shim for sspe_core.model."""

from sspe_core.model import (
    FiLMLayer,
    FlattenedTransformer,
    FocalLoss,
    GradientReversalLayer,
    MultiscaleCNNBlock,
    PositionalEncoding,
    RadermeckerTransformer,
)

__all__ = [
    "GradientReversalLayer",
    "MultiscaleCNNBlock",
    "FiLMLayer",
    "PositionalEncoding",
    "RadermeckerTransformer",
    "FlattenedTransformer",
    "FocalLoss",
]


if __name__ == "__main__":
    import torch

    simulated_eeg = torch.randn(4, 19, 2048)
    simulated_physics = torch.randn(4, 14)
    model = RadermeckerTransformer(
        num_channels=19,
        d_model=64,
        nhead=4,
        num_layers=3,
        num_clinical_classes=4,
        num_patients=2,
        cond_dim=14,
    )
    c_preds, p_preds, features, attn = model(
        simulated_eeg, simulated_physics, alpha=0.5, return_attention=True
    )
    print(f"Clinical: {c_preds.shape}, Patient: {p_preds.shape}, Latent: {features.shape}, Attn: {attn.shape}")
