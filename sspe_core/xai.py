"""Explainable AI (Attention Rollout + FiLM attribution) and FitzHugh-Nagumo neural-mass fitting."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from sspe_core.config import FEATURE_SCHEMA
from sspe_core.model import RadermeckerTransformer


# Exact resting equilibrium of V - V^3/3 - (V + 0.7)/0.8 = 0
_FHN_V_REST: float = -1.1994080352432
_FHN_W_REST: float = -0.6242600440540
_FHN_BASE_RATE: float = 15.0
_FHN_RECOVERY_COEFF: float = 0.12


def compute_attention_rollout_and_film(
    model: RadermeckerTransformer,
    x_norm: np.ndarray | torch.Tensor,
    phys_vec: np.ndarray | torch.Tensor,
    fs: int = 256,
    temperature: float = 1.0,
    class_bias: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute 3-layer Transformer Attention Rollout saliency (upsampled to raw EEG length and
    normalized to [0, 1]) alongside FiLM biophysical gating attributions.

    Parameters
    ----------
    model:
        Trained `RadermeckerTransformer` instance.
    x_norm:
        Normalized EEG window of shape `(C, T)` or `(1, C, T)`.
    phys_vec:
        8D physics feature vector of shape `(cond_dim,)` or `(1, cond_dim)`.
    fs:
        Sampling rate in Hz (default 256).

    Returns
    -------
    dict with keys:
        - `saliency_1d`: `(T,)` float32 array in `[0, 1]` for overlay on 19-ch EEG.
        - `token_rollout`: `(T_tok,)` float32 array in `[0, 1]`.
        - `time_sec`: `(T,)` float64 time axis in seconds.
        - `film_importance`: `dict[str, float]` mapping `FEATURE_SCHEMA` names to normalized
          attribution importance summing to `1.0`.
        - `film_standardized`: `dict[str, float]` mapping `FEATURE_SCHEMA` names to raw
          standardized FiLM gating values (`cond_normalized`).
        - `film_gamma`: `(d_model,)` float32 FiLM multiplicative modulation vector.
        - `film_beta`: `(d_model,)` float32 FiLM additive modulation vector.
        - `clinical_probs`: `(num_classes,)` float32 softmax probabilities.
        - `sspe_prob`: float probability of class 0 (`SSPE`).
        - `predicted_class`: int argmax class index.
    """
    if fs <= 0:
        raise ValueError(f"Sampling rate `fs` must be positive; got {fs}.")

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    x_t = torch.as_tensor(x_norm, dtype=torch.float32, device=device)
    if x_t.ndim == 2:
        x_t = x_t.unsqueeze(0)
    elif x_t.ndim != 3:
        raise ValueError(f"Expected `x_norm` with 2 or 3 dims (C, T) or (1, C, T); got shape {tuple(x_t.shape)}.")

    phys_t = torch.as_tensor(phys_vec, dtype=torch.float32, device=device)
    if phys_t.ndim == 1:
        phys_t = phys_t.unsqueeze(0)
    elif phys_t.ndim != 2:
        raise ValueError(f"Expected `phys_vec` with 1 or 2 dims; got shape {tuple(phys_t.shape)}.")

    model_cond_dim = int(getattr(getattr(model, "config", None), "cond_dim", phys_t.shape[-1]))
    if phys_t.shape[-1] > model_cond_dim:
        phys_t = phys_t[:, :model_cond_dim]
    elif phys_t.shape[-1] < model_cond_dim:
        raise ValueError(
            f"Expected `phys_vec` with at least {model_cond_dim} dims; got {phys_t.shape[-1]}."
        )

    n_samples = int(x_t.shape[-1])
    was_training = bool(model.training)
    model.eval()
    try:
        with torch.no_grad():
            clinical_logits, _, _, attn_weights = model(
                x_t, phys_t, alpha=0.0, return_attention=True
            )
            film_attr = model.film_gating.compute_attribution(phys_t)
    finally:
        if was_training:
            model.train()

    if attn_weights is None or attn_weights.ndim != 5:
        raise RuntimeError("Model did not return 5D attention weights `(B, L, H, T, T)`.")

    # Attention Rollout across layers: (B=0, L, H, T_tok, T_tok)
    attn_layers = attn_weights[0].detach().float().cpu()
    num_layers, _, n_tokens, _ = attn_layers.shape
    eye = torch.eye(n_tokens, dtype=torch.float32)

    rollout = eye.clone()
    for layer_idx in range(num_layers):
        a_mean_heads = attn_layers[layer_idx].mean(dim=0)
        a_aug = 0.5 * eye + 0.5 * a_mean_heads
        a_aug = a_aug / a_aug.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        rollout = torch.matmul(a_aug, rollout)

    # Mean attention received by each temporal token across all query tokens
    token_scores = rollout.mean(dim=0).numpy().astype(np.float64)
    tok_min = float(np.min(token_scores))
    tok_max = float(np.max(token_scores))
    if tok_max - tok_min > 1e-12:
        token_norm = (token_scores - tok_min) / (tok_max - tok_min)
    else:
        token_norm = np.zeros_like(token_scores, dtype=np.float64)

    # Upsample x8 (or dynamically from n_tokens -> n_samples) via smooth linear interpolation
    token_centers = (np.arange(n_tokens, dtype=np.float64) + 0.5) * (float(n_samples) / float(n_tokens))
    sample_grid = np.arange(n_samples, dtype=np.float64) + 0.5
    saliency = np.interp(sample_grid, token_centers, token_norm)
    sal_min = float(np.min(saliency))
    sal_max = float(np.max(saliency))
    if sal_max - sal_min > 1e-12:
        saliency = (saliency - sal_min) / (sal_max - sal_min)
    else:
        saliency = np.zeros(n_samples, dtype=np.float64)

    # FiLM Attribution mapped to FEATURE_SCHEMA
    feature_names = tuple(film_attr.get("feature_names", FEATURE_SCHEMA[: phys_t.shape[-1]]))
    raw_imp = film_attr["feature_importance"][0].detach().cpu().numpy().astype(np.float64)
    raw_imp = np.maximum(raw_imp, 0.0)
    imp_sum = float(np.sum(raw_imp))
    if imp_sum > 1e-12:
        norm_imp = raw_imp / imp_sum
    else:
        norm_imp = np.full(len(raw_imp), 1.0 / max(len(raw_imp), 1), dtype=np.float64)

    cond_std = film_attr["cond_normalized"][0].detach().cpu().numpy().astype(np.float64)
    gamma_vec = film_attr["gamma"][0].detach().cpu().numpy().astype(np.float32)
    beta_vec = film_attr["beta"][0].detach().cpu().numpy().astype(np.float32)

    logits_1d = clinical_logits[0].detach().float().cpu()
    if class_bias is not None:
        bias_t = torch.as_tensor(class_bias, dtype=torch.float32).ravel()
        if bias_t.numel() == logits_1d.numel():
            logits_1d = logits_1d + bias_t
    temp = max(float(temperature), 1e-6)
    probs_t = torch.softmax(logits_1d / temp, dim=-1)
    probs_np = probs_t.numpy().astype(np.float32)

    return {
        "saliency_1d": saliency.astype(np.float32),
        "token_rollout": token_norm.astype(np.float32),
        "time_sec": (np.arange(n_samples, dtype=np.float64) / float(fs)),
        "film_importance": {name: float(val) for name, val in zip(feature_names, norm_imp)},
        "film_standardized": {name: float(val) for name, val in zip(feature_names, cond_std)},
        "film_gamma": gamma_vec,
        "film_beta": beta_vec,
        "clinical_probs": probs_np,
        "sspe_prob": float(probs_np[0]),
        "predicted_class": int(np.argmax(probs_np)),
    }


def _integrate_fhn(
    t_eval: np.ndarray,
    t_drive: float,
    w_ei: float,
    time_scale: float,
    baseline_samples: int,
) -> np.ndarray:
    """Integrate the FitzHugh-Nagumo ODE with smooth Gaussian cortical drive via RK45."""
    rate = _FHN_BASE_RATE * float(time_scale)
    k_w = _FHN_RECOVERY_COEFF * float(w_ei) * rate
    inv_two_sigma2 = -0.5 / (0.03 * 0.03)
    exp = math.exp

    def rhs(t: float, y: list[float]) -> tuple[float, float]:
        v_mem, w_rec = y
        dt_val = t - t_drive
        i_ext = 1.5 * exp(inv_two_sigma2 * dt_val * dt_val)
        dv = (v_mem - (v_mem * v_mem * v_mem) / 3.0 - w_rec + i_ext) * rate
        dw = k_w * (v_mem + 0.7 - 0.8 * w_rec)
        return (dv, dw)

    t0 = float(t_eval[0])
    t1 = float(t_eval[-1])
    sol = solve_ivp(
        rhs,
        (t0, t1),
        [_FHN_V_REST, _FHN_W_REST],
        t_eval=t_eval,
        method="RK45",
        max_step=0.01,
    )
    if not sol.success or sol.y.shape[1] != len(t_eval):
        raise RuntimeError(f"FHN ODE integration failed: {sol.message}")

    v_trace = sol.y[0].astype(np.float64, copy=False)
    del baseline_samples
    # Subtract exact analytical resting equilibrium so active-window fitting never leaks action potential into baseline
    return v_trace - _FHN_V_REST


def fit_fitzhugh_nagumo(
    erp_cz: np.ndarray,
    fs: int = 256,
    w_ei: float = 1.2,
    time_scale: float = 1.0,
    time_shift: float = 0.0,
    auto_fit: bool = False,
) -> dict[str, Any]:
    """
    Fit or simulate a FitzHugh-Nagumo neural-mass model against a Cz ERP waveform of
    arbitrary length using smooth Gaussian cortical drive and `solve_ivp(..., max_step=0.01)`.

    Parameters
    ----------
    erp_cz:
        1D Cz ERP waveform in microvolts (any positive length >= 4).
    fs:
        Sampling rate in Hz (default 256).
    w_ei:
        Inhibitory recovery coupling strength (default 1.2).
    time_scale:
        Dimensionless temporal compression factor (default 1.0).
    time_shift:
        Optional shift in seconds applied to the cortical stimulus peak time.
    auto_fit:
        If True, optimize `(w_ei, time_scale, amp_scale, offset)` via bounded
        `scipy.optimize.least_squares`.

    Returns
    -------
    dict with keys: `t_sec`, `sim_uv`, `w_ei`, `time_scale`, `amp_scale`, `offset`,
    `r2`, `rmse`, `polarity`, `t_peak`.
    """
    if fs <= 0:
        raise ValueError(f"Sampling rate `fs` must be positive; got {fs}.")

    erp = np.asarray(erp_cz, dtype=np.float64).ravel()
    n_samples = int(erp.shape[0])
    if n_samples < 4:
        raise ValueError(f"Need at least 4 samples in `erp_cz`; got {n_samples}.")

    erp = np.nan_to_num(erp, nan=0.0, posinf=0.0, neginf=0.0)
    t_sec = np.arange(n_samples, dtype=np.float64) / float(fs)
    baseline_samples = max(1, min(n_samples // 8, int(fs)))
    baseline_real = float(np.median(erp[:baseline_samples]))
    erp_centered = erp - baseline_real

    peak_idx = int(np.argmax(np.abs(erp_centered)))
    max_abs_real = float(np.abs(erp_centered[peak_idx]))
    polarity = 1 if erp_centered[peak_idx] >= 0.0 else -1
    t_peak = float(t_sec[peak_idx])
    duration_sec = float(t_sec[-1])
    # Slightly precede peak so depolarizing rise aligns with the ERP peak
    t_drive = float(np.clip(t_peak - 0.025 + float(time_shift), 0.0, duration_sec))

    if max_abs_real < 1e-9:
        sim_uv = np.full(n_samples, baseline_real, dtype=np.float64)
        return {
            "t_sec": t_sec,
            "sim_uv": sim_uv,
            "w_ei": float(w_ei),
            "time_scale": float(time_scale),
            "amp_scale": 0.0,
            "offset": baseline_real,
            "r2": 0.0,
            "rmse": 0.0,
            "polarity": polarity,
            "t_peak": t_peak,
        }

    w_ei_init = float(np.clip(w_ei, 0.1, 5.0))
    ts_init = float(np.clip(time_scale, 0.2, 6.0))

    v_init = _integrate_fhn(t_sec, t_drive, w_ei_init, ts_init, baseline_samples)
    v_init_max = max(float(np.max(np.abs(v_init))), 1e-6)
    amp_init = float(np.clip(max_abs_real / v_init_max, 1.0, 2000.0))
    offset_init = baseline_real

    if auto_fit:
        # Cache ODE solution by (w_ei, time_scale) so finite-diff Jacobian columns for
        # (amp_scale, offset) reuse the already-integrated trace without extra ODE solves.
        ode_cache: dict[tuple[float, float], np.ndarray] = {}
        active_start = max(0.0, t_drive - 0.20)
        active_end = min(duration_sec, t_drive + 2.50)
        active_mask = (t_sec >= active_start) & (t_sec <= active_end)
        if int(np.sum(active_mask)) < 8:
            active_mask = np.ones(n_samples, dtype=bool)
        t_active = t_sec[active_mask]
        active_base_n = max(1, min(len(t_active) // 8, int(fs)))

        def _get_cached_trace(w_val: float, ts_val: float) -> np.ndarray:
            key = (round(float(w_val), 9), round(float(ts_val), 9))
            cached = ode_cache.get(key)
            if cached is not None:
                return cached
            v_act = _integrate_fhn(t_active, t_drive, w_val, ts_val, active_base_n)
            v_full = np.zeros(n_samples, dtype=np.float64)
            v_full[active_mask] = v_act
            ode_cache[key] = v_full
            return v_full

        def residuals(params: np.ndarray) -> np.ndarray:
            w_val, ts_val, amp_val, off_val = params
            v_trace = _get_cached_trace(float(w_val), float(ts_val))
            sim = float(polarity) * float(amp_val) * v_trace + float(off_val)
            return sim - erp

        off_pad = max(100.0, abs(baseline_real) + max_abs_real)
        lower = np.array([0.1, 0.2, 1.0, -off_pad], dtype=np.float64)
        upper = np.array([5.0, 6.0, 2000.0, off_pad], dtype=np.float64)
        x0 = np.clip(
            np.array([w_ei_init, ts_init, amp_init, offset_init], dtype=np.float64),
            lower + 1e-6,
            upper - 1e-6,
        )

        opt = least_squares(
            residuals,
            x0=x0,
            bounds=(lower, upper),
            ftol=1e-3,
            xtol=1e-3,
            diff_step=1e-2,
            max_nfev=35,
        )
        w_fit, ts_fit, amp_fit, off_fit = (float(v) for v in opt.x)
        v_final = _integrate_fhn(t_sec, t_drive, w_fit, ts_fit, baseline_samples)
    else:
        w_fit = w_ei_init
        ts_fit = ts_init
        amp_fit = max_abs_real / v_init_max
        off_fit = offset_init
        v_final = v_init

    sim_uv = float(polarity) * amp_fit * v_final + off_fit
    err = sim_uv - erp
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_tot = float(np.sum((erp - np.mean(erp)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 1e-12 else 0.0

    return {
        "t_sec": t_sec,
        "sim_uv": sim_uv,
        "w_ei": w_fit,
        "time_scale": ts_fit,
        "amp_scale": amp_fit,
        "offset": off_fit,
        "r2": r2,
        "rmse": rmse,
        "polarity": polarity,
        "t_peak": t_peak,
    }
