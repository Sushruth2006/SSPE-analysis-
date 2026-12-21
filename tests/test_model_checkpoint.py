"""Tests for sspe_core.model, sspe_core.checkpoint, and sspe_core.runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sspe_core.checkpoint import load_checkpoint, save_checkpoint
from sspe_core.config import FEATURE_SCHEMA, ModelConfig, SignalConfig
from sspe_core.model import FiLMLayer, FlattenedTransformer, FocalLoss, RadermeckerTransformer
from sspe_core.runtime import InferenceEngine


@pytest.mark.parametrize("norm_mode", ["zscore", "layernorm"])
@pytest.mark.parametrize("num_classes,cond_dim", [(4, 14), (3, 8)])
def test_radermecker_vs_flattened_numerical_equivalence(
    norm_mode: str,
    num_classes: int,
    cond_dim: int,
) -> None:
    torch.manual_seed(42)
    model = RadermeckerTransformer(
        num_channels=19,
        d_model=64,
        nhead=4,
        num_layers=3,
        num_clinical_classes=num_classes,
        num_patients=10,
        cond_dim=cond_dim,
        dropout=0.2,
        norm_mode=norm_mode,
    )
    if norm_mode == "zscore":
        stats_src = torch.rand(32, cond_dim) * 10.0 + 0.1
        model.film_gating.set_physics_stats(stats_src)

    model.eval()
    flat = FlattenedTransformer(model).eval()

    x = torch.randn(4, 19, 2048)
    phys = torch.rand(4, cond_dim) * 5.0 + 0.05

    with torch.no_grad():
        clin_orig, pat_orig, lat_orig, attn_none = model(x, phys, alpha=0.0, return_attention=False)
        clin_flat, lat_flat = flat(x, phys)

    assert pat_orig is None
    assert attn_none is None
    assert clin_orig.shape == (4, num_classes)
    assert torch.allclose(clin_orig, clin_flat, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lat_orig, lat_flat, atol=1e-5, rtol=1e-5)


def test_attention_return_shape_and_film_attribution() -> None:
    torch.manual_seed(7)
    model = RadermeckerTransformer(num_channels=19, d_model=64, nhead=4, num_layers=3, norm_mode="zscore")
    model.film_gating.set_physics_stats(torch.rand(16, 14) * 4.0)
    model.eval()

    x = torch.randn(2, 19, 2048)
    phys = torch.rand(2, 14) * 4.0

    with torch.no_grad():
        clin, pat, lat, attn = model(x, phys, alpha=0.0, return_attention=True)

    assert clin.shape == (2, 4)
    assert pat is None
    assert lat.shape == (2, 64)
    assert attn is not None
    assert attn.shape == (2, 3, 4, 256, 256)
    assert torch.all(torch.isfinite(attn))
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 3, 4, 256), atol=1e-5)

    attr = model.film_gating.compute_attribution(phys)
    assert tuple(attr["feature_names"]) == FEATURE_SCHEMA
    assert attr["cond_normalized"].shape == (2, 14)
    assert attr["gamma"].shape == (2, 64)
    assert attr["beta"].shape == (2, 64)
    assert attr["feature_importance"].shape == (2, 14)
    assert torch.all(attr["feature_importance"] >= 0.0)


def test_film_layer_zscore_vs_layernorm() -> None:
    film_z = FiLMLayer(cond_dim=8, feature_dim=64, norm_mode="zscore")
    train_phys = torch.tensor([[1.0, 2.0, 0.5, 0.6, 0.4, 3.0, 0.7, -2.0]] * 8)
    train_phys[0, 0] = 5.0
    film_z.set_physics_stats(train_phys)
    assert torch.all(film_z.phys_std >= 1e-6)

    # Constant feature vector should not collapse in zscore mode (unlike LayerNorm across dims)
    out = film_z.normalize_condition(torch.zeros(2, 8))
    assert out.shape == (2, 8)
    assert torch.all(torch.isfinite(out))

    film_ln = FiLMLayer(cond_dim=8, feature_dim=64, norm_mode="layernorm")
    out_ln = film_ln.normalize_condition(torch.randn(2, 8))
    assert out_ln.shape == (2, 8)


def test_focal_loss_unweighted_ce_raw_first() -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0], [-0.5, 1.5, 0.2], [0.1, -0.3, 1.8]], dtype=torch.float32)
    targets = torch.tensor([0, 1, 2], dtype=torch.long)
    alpha = [1.0, 2.0, 3.0]  # mean = 2.0 -> normalized = [0.5, 1.0, 1.5]
    gamma = 2.0

    criterion = FocalLoss(alpha=alpha, gamma=gamma, reduction="mean", normalize_alpha=True)
    loss = criterion(logits, targets)

    ce_raw = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce_raw)
    alpha_norm = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float32)
    expected = (alpha_norm[targets] * ((1.0 - pt) ** gamma) * ce_raw).mean()

    assert torch.isclose(loss, expected, atol=1e-6)

    # With gamma=0 and alpha=[1,1,1], FocalLoss reduces to standard cross-entropy
    ce_equiv = FocalLoss(alpha=[1.0, 1.0, 1.0], gamma=0.0, reduction="mean")(logits, targets)
    assert torch.isclose(ce_equiv, ce_raw.mean(), atol=1e-6)


def test_checkpoint_v2_roundtrip_weights_only(tmp_path: Path) -> None:
    torch.manual_seed(11)
    m_cfg = ModelConfig(num_patients=7, norm_mode="zscore")
    s_cfg = SignalConfig(montage_mode="average")
    model = RadermeckerTransformer(**m_cfg.to_dict())
    model.film_gating.set_physics_stats(torch.rand(20, 14) * 3.0 + 0.1)
    model.eval()

    ckpt_path = tmp_path / "model_v2.pth"
    saved = save_checkpoint(
        path=str(ckpt_path),
        model=model,
        model_config=m_cfg,
        signal_config=s_cfg,
        patient_map={"SUB_1": 0, "SUB_2": 1},
        calibration={"temperature": 1.25, "optimal_threshold": 0.45},
        metrics={"val_f1": 0.91},
        epoch=12,
    )
    assert Path(saved).is_file()

    # Must load safely with weights_only=True
    raw_loaded = torch.load(saved, map_location="cpu", weights_only=True)
    assert raw_loaded["schema_version"] == "3.0"

    loaded_model, meta = load_checkpoint(saved, device="cpu", for_inference=True, strict=True)
    assert meta["schema_version"] == "3.0"
    assert meta["calibration"]["temperature"] == 1.25
    assert meta["preprocessing_config"]["montage_mode"] == "average"
    assert meta["patient_map"] == {"SUB_1": 0, "SUB_2": 1}
    assert meta["epoch"] == 12
    assert torch.allclose(loaded_model.film_gating.phys_mean, model.film_gating.phys_mean)
    assert torch.allclose(loaded_model.film_gating.phys_std, model.film_gating.phys_std)

    x = torch.randn(2, 19, 2048)
    phys = torch.rand(2, 14)
    with torch.no_grad():
        c1, _, l1, _ = model(x, phys, alpha=0.0)
        c2, _, l2, _ = loaded_model(x, phys, alpha=0.0)
    assert torch.allclose(c1, c2, atol=1e-6)
    assert torch.allclose(l1, l2, atol=1e-6)

    # Also verify v2.0 schema_version for 8D/3-class ModelConfig
    m_cfg_v2 = ModelConfig(num_clinical_classes=3, cond_dim=8, num_patients=4, norm_mode="zscore")
    model_v2 = RadermeckerTransformer(**m_cfg_v2.to_dict()).eval()
    ckpt_v2_only = tmp_path / "model_v2_8d.pth"
    save_checkpoint(path=str(ckpt_v2_only), model=model_v2, model_config=m_cfg_v2, signal_config=s_cfg)
    _, meta_v2 = load_checkpoint(str(ckpt_v2_only), device="cpu", for_inference=True, strict=True)
    assert meta_v2["schema_version"] == "2.0"


def test_workspace_legacy_weights_readonly_load_and_forward() -> None:
    weights_path = Path("sspe_transformer_weights.pth")
    if not weights_path.is_file():
        pytest.skip("sspe_transformer_weights.pth not present in workspace")

    model, meta = load_checkpoint(str(weights_path), device="cpu", for_inference=True, strict=True)
    assert meta["schema_version"] == "legacy-raw-state-dict"
    assert model.config.norm_mode == "layernorm"
    assert model.config.num_channels == 19
    assert model.config.cond_dim == 8
    assert model.config.num_clinical_classes == 3

    x = torch.randn(2, 19, 2048)
    phys = torch.rand(2, 8)
    with torch.no_grad():
        clin, pat, lat, attn = model(x, phys, alpha=0.0, return_attention=True)

    assert clin.shape == (2, 3)
    assert pat is None
    assert lat.shape == (2, model.config.d_model)
    assert attn is not None
    assert attn.shape == (2, model.config.num_layers, model.config.nhead, 256, 256)
    assert torch.all(torch.isfinite(clin))

    # Also verify InferenceEngine TTA on PyTorch backend without writing to workspace cache
    engine = InferenceEngine(model, enable_openvino=False, pytorch_device="cpu")
    preds = engine.predict_batch(x.numpy(), phys.numpy(), tta=True)
    assert preds["probs"].shape == (2, 3)
    assert np.allclose(preds["probs"].sum(axis=1), 1.0, atol=1e-5)
    assert preds["sspe_prob"].shape == (2,)
