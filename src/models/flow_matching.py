"""
flow_matching.py
================

Conditional flow matching (rectified-flow / linear-path CFM) sibling of the
EDM diffusion member, for Part B deliverable (ii).

Design contract (see FLOW_MATCHING_DESIGN.md): everything except the sampler
is identical to the diffusion member. The SAME DiffusionUNet backbone is
reused unchanged as the velocity network v_theta(x_t, t, cond, ctx, ctx_mask);
the model's sinusoidal time embedding consumes t in [0, 1] directly (the
network trains from scratch, so there is no embedding-range mismatch with
EDM's c_noise). Same conditioning, same station tokens, same masked-residual
supervision.

Formulation (linear path, velocity target):

    x0 ~ N(0, I),  x1 = training target (masked residual, normalized)
    t  ~ U(0, 1)
    x_t = (1 - t) x0 + t x1
    v_target = x1 - x0
    loss = || v_theta(x_t, t, cond, ctx, mask) - v_target ||^2  over masked cells

Sampling: deterministic ODE from t=0 (x = x0 ~ N(0, I)) to t=1 with Euler or
Heun steps; `flow_sample_batched` mirrors predict_diffusion_loo.py's
heun_sample_batched exactly (same chunking, same positional model call, same
return shape) so the predict script can swap samplers with one flag.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["FMConfig", "fm_loss_masked_residual", "flow_sample_batched"]


@dataclass
class FMConfig:
    """Flow-matching schedule/sampler constants (the EDMConfig sibling)."""
    n_ode_steps: int = 8          # network evaluations for Euler; Heun uses ~2x
    solver: str = "euler"         # "euler" | "heun"
    sigma_min: float = 0.0        # optional OT-CFM path jitter; 0 = pure linear


# --------------------------------------------------------------------- #
#  Training loss (mirror of edm_loss_masked_residual in the trainer)
# --------------------------------------------------------------------- #
def fm_loss_masked_residual(model, residual, cond, ctx, ctx_mask, fm_cfg,
                            tmask=None):
    """Masked-residual conditional flow-matching loss.

    residual : (B,1,H,W) target field = truth - IDW (normalized), nonzero only
               at held-out cells (elsewhere 0 and ignored via tmask).
    tmask    : (B,1,H,W) 1.0 at held-out station cells, or None for a dense
               loss (the 'idw' target mode, kept for parity with the trainer).

    The model predicts a DENSE velocity field but the loss is averaged only
    over masked cells, exactly as the EDM masked-residual objective: the
    unsupervised pixels do not pull the objective, and the target is the
    correction IDW lacks rather than a channel the model can copy.
    """
    B = residual.shape[0]
    x1 = residual
    x0 = torch.randn_like(x1)
    t = torch.rand(B, device=x1.device)
    t_ = t.view(B, 1, 1, 1)

    x_t = (1.0 - t_) * x0 + t_ * x1
    if fm_cfg.sigma_min > 0:
        x_t = x_t + fm_cfg.sigma_min * torch.randn_like(x_t)
    v_target = x1 - x0

    pred = model(x_t, t, cond, ctx, ctx_mask)
    sq = (pred - v_target) ** 2
    if tmask is None:
        return sq.mean()
    denom = tmask.sum().clamp(min=1.0)
    return (sq * tmask).sum() / denom


# --------------------------------------------------------------------- #
#  Batched ODE sampler (mirror of heun_sample_batched)
# --------------------------------------------------------------------- #
@torch.no_grad()
def flow_sample_batched(model, fm_cfg, device, cond_b, ctx_b, mask_b, dtype,
                        chunk=24):
    """Batched flow-matching ODE sampler. cond_b (M,Ccond,H,W), ctx_b (M,N,D),
    mask_b (M,N) where M = n_stations * n_ensemble folded into one axis.
    Returns (M,out,H,W), the same contract as heun_sample_batched.

    Integrates dx/dt = v_theta(x, t, cond, ctx, mask) from t=0 (x ~ N(0, I))
    to t=1 on a uniform grid of fm_cfg.n_ode_steps steps. Euler uses exactly
    n_ode_steps network evaluations; Heun uses 2*n_ode_steps - 1 (the final
    step's correction still needs the endpoint velocity, unlike EDM Heun which
    skips the sigma=0 correction).

    CHUNK SIZING: identical constraint to the EDM path; the cross-attention
    q@k^T cost is a property of the shared backbone, not the sampler, so the
    same chunk=24 default holds (~13 GiB peak on a 48 GB card).
    """
    out_ch = getattr(model.cfg, "out_channels", 1)
    H, W = cond_b.shape[-2], cond_b.shape[-1]
    n = fm_cfg.n_ode_steps
    dt = 1.0 / n

    def _velocity(x, t_vec, cond, ctx, ctx_mask):
        with torch.autocast(device_type="cuda", dtype=dtype):
            v = model(x, t_vec, cond, ctx, ctx_mask)
        return v.to(x.dtype)

    outs = []
    M = cond_b.shape[0]
    for s in range(0, M, chunk):
        cond = cond_b[s:s + chunk]
        ctx = ctx_b[s:s + chunk]
        msk = mask_b[s:s + chunk] if mask_b is not None else None
        b = cond.shape[0]
        x = torch.randn((b, out_ch, H, W), device=device, dtype=torch.float32)
        for i in range(n):
            t_cur = torch.full((b,), i * dt, device=device, dtype=torch.float32)
            v_cur = _velocity(x, t_cur, cond, ctx, msk)
            if fm_cfg.solver == "heun":
                x_pred = x + dt * v_cur
                t_nxt = torch.full((b,), (i + 1) * dt, device=device,
                                   dtype=torch.float32)
                v_nxt = _velocity(x_pred, t_nxt, cond, ctx, msk)
                x = x + dt * 0.5 * (v_cur + v_nxt)
            else:
                x = x + dt * v_cur
        outs.append(x.float())
    return torch.cat(outs, dim=0)
