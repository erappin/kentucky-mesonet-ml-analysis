"""
Conditional Score-based Diffusion for Imputation (CSDI) — adapted for
multivariate meteorological time series.

Reference
---------
Tashiro, Y., Song, J., Song, Y., & Ermon, S. (2021).
"CSDI: Conditional Score-based Diffusion Models for Probabilistic Time
Series Imputation". *NeurIPS 2021*.

What this module does differently from the paper
-------------------------------------------------
1. **EDM parameterization** instead of DDPM. We reuse the σ schedule and
   pre-conditioning from Karras et al. (2022), matching the choices used
   by the *spatial* diffusion model in ``src/models/diffusion.py``. This
   keeps the codebase coherent and lets us re-use sampler utilities.
2. **Three-way conditioning**: observations at unmasked positions, the
   co-located covariate stack (HRRR/GOES/etc.) at the station location,
   and a learned embedding of the *neighbour-station* observation pattern.
3. **Cross-station attention** that operates over the K nearest valid
   neighbours. This lets the imputer borrow strength from spatially
   correlated stations during long outages.
4. **Mask-aware synthetic training** — the loss is computed only on
   positions that the synthetic mask hides, so the network is forced to
   learn imputation rather than reconstruction.

Tensor conventions
------------------
* ``x``        — observations,                 shape ``(B, V, T)``
* ``cond_mask`` — 1 where observed,             shape ``(B, V, T)``
* ``targ_mask`` — 1 where to predict (gap),     shape ``(B, V, T)``
* ``side``    — per-timestep covariates,       shape ``(B, C, T)``
* ``neigh``   — per-timestep neighbour values, shape ``(B, V, T, K)``
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  EDM σ schedule (mirrors src/models/diffusion.py)                           #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CSDIConfig:
    n_vars: int = 9
    seq_len: int = 288                # 24 h of 5-min steps; we tile longer gaps
    n_neighbors: int = 8
    n_side: int = 16                  # covariate channels
    d_model: int = 128
    n_layers: int = 6
    n_heads: int = 8
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    sigma_data: float = 0.5
    rho: float = 7.0
    p_mean: float = -1.2              # log-σ training distribution mean
    p_std: float = 1.2


def edm_sigmas(cfg: CSDIConfig, n_steps: int, device: torch.device) -> torch.Tensor:
    """Descending Karras σ schedule."""
    i = torch.arange(n_steps, device=device, dtype=torch.float64)
    inv_rho = 1.0 / cfg.rho
    sigmas = (
        cfg.sigma_max ** inv_rho
        + i / (n_steps - 1) * (cfg.sigma_min ** inv_rho - cfg.sigma_max ** inv_rho)
    ) ** cfg.rho
    return torch.cat([sigmas, sigmas.new_zeros(1)]).float()


def edm_preconditioning(sigma: torch.Tensor, sigma_data: float):
    """Return ``(c_skip, c_out, c_in, c_noise)`` per the EDM paper."""
    c_skip = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
    c_out = sigma * sigma_data / (sigma ** 2 + sigma_data ** 2).sqrt()
    c_in = 1.0 / (sigma ** 2 + sigma_data ** 2).sqrt()
    c_noise = 0.25 * sigma.log()
    return c_skip, c_out, c_in, c_noise


# --------------------------------------------------------------------------- #
#  Sinusoidal embeddings for σ and for position                               #
# --------------------------------------------------------------------------- #
def sinusoidal_embed(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard transformer positional / time embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=x.device, dtype=torch.float32)
        / half
    )
    args = x[..., None].float() * freqs
    return torch.cat([args.sin(), args.cos()], dim=-1)


# --------------------------------------------------------------------------- #
#  CSDI transformer block                                                     #
# --------------------------------------------------------------------------- #
class CSDIBlock(nn.Module):
    """Two-axis transformer block: attention over time, then over variables.

    Both halves are pre-norm with residual connections and a GELU MLP.
    The cross-attention to neighbour stations and covariates happens *once*
    at the start of the block as additive context.
    """

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.attn_time = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.attn_var = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.attn_neigh = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Linear(ff_mult * d_model, d_model),
        )

    def forward(
        self,
        h: torch.Tensor,             # (B, V, T, D)
        neigh_ctx: torch.Tensor,     # (B, V*T, K, D)
    ) -> torch.Tensor:
        B, V, T, D = h.shape

        # 1) Neighbour cross-attention (per token).
        q = h.reshape(B * V * T, 1, D)
        kv = neigh_ctx.reshape(B * V * T, -1, D)
        nh, _ = self.attn_neigh(self.ln1(q), kv, kv, need_weights=False)
        h = h + nh.reshape(B, V, T, D)

        # 2) Time-axis self-attention.
        q = self.ln2(h).reshape(B * V, T, D)
        ta, _ = self.attn_time(q, q, q, need_weights=False)
        h = h + ta.reshape(B, V, T, D)

        # 3) Variable-axis self-attention.
        q = self.ln3(h).permute(0, 2, 1, 3).reshape(B * T, V, D)
        va, _ = self.attn_var(q, q, q, need_weights=False)
        h = h + va.reshape(B, T, V, D).permute(0, 2, 1, 3)

        # 4) MLP.
        h = h + self.mlp(h)
        return h


# --------------------------------------------------------------------------- #
#  Full network                                                               #
# --------------------------------------------------------------------------- #
class CSDINet(nn.Module):
    def __init__(self, cfg: CSDIConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        # Input projection: concatenate noisy value + observed mask + observed value.
        self.input_proj = nn.Linear(3, D)
        self.side_proj = nn.Linear(cfg.n_side, D)
        self.neigh_proj = nn.Linear(2, D)              # value, mask
        self.sigma_mlp = nn.Sequential(
            nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D)
        )
        self.var_embed = nn.Embedding(cfg.n_vars, D)
        self.blocks = nn.ModuleList([CSDIBlock(D, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 1)
        )

    def forward(
        self,
        x_t: torch.Tensor,                 # (B, V, T) noisy input
        x_obs: torch.Tensor,               # (B, V, T) observed values (0 where masked)
        cond_mask: torch.Tensor,           # (B, V, T) 1 where conditioning available
        side: torch.Tensor,                # (B, C, T)
        neigh_vals: torch.Tensor,          # (B, V, T, K)
        neigh_mask: torch.Tensor,          # (B, V, T, K)
        sigma: torch.Tensor,               # (B,) noise level
    ) -> torch.Tensor:
        cfg = self.cfg
        B, V, T = x_t.shape

        # Token features: (noisy, observed, cond_mask).
        feats = torch.stack(
            [x_t, x_obs * cond_mask, cond_mask], dim=-1
        )                                  # (B, V, T, 3)
        h = self.input_proj(feats)         # (B, V, T, D)

        # Add side-information (broadcast over V).
        side_emb = self.side_proj(side.transpose(1, 2))         # (B, T, D)
        h = h + side_emb[:, None, :, :]

        # Variable embeddings.
        v_idx = torch.arange(V, device=x_t.device)
        h = h + self.var_embed(v_idx)[None, :, None, :]

        # σ embedding broadcast to every token.
        s_emb = self.sigma_mlp(sinusoidal_embed(sigma.log(), cfg.d_model))   # (B, D)
        h = h + s_emb[:, None, None, :]

        # Neighbour context tokens.
        nf = torch.stack([neigh_vals * neigh_mask, neigh_mask], dim=-1)      # (B, V, T, K, 2)
        neigh_ctx = self.neigh_proj(nf)                                       # (B, V, T, K, D)
        neigh_ctx = neigh_ctx.reshape(B, V * T, neigh_vals.shape[-1], cfg.d_model)

        for blk in self.blocks:
            h = blk(h, neigh_ctx)

        return self.out_proj(h).squeeze(-1)            # (B, V, T)


# --------------------------------------------------------------------------- #
#  EDM loss                                                                   #
# --------------------------------------------------------------------------- #
def csdi_edm_loss(
    net: CSDINet,
    x: torch.Tensor,
    obs_mask: torch.Tensor,        # 1 where the value is a *real* observation
    target_mask: torch.Tensor,     # 1 where the synthetic mask hides the value
    side: torch.Tensor,
    neigh_vals: torch.Tensor,
    neigh_mask: torch.Tensor,
    cfg: CSDIConfig,
) -> torch.Tensor:
    """Compute the EDM training loss, evaluated only on hidden positions."""
    B = x.shape[0]
    device = x.device

    log_sigma = cfg.p_mean + cfg.p_std * torch.randn(B, device=device)
    sigma = log_sigma.exp().clamp(cfg.sigma_min, cfg.sigma_max)
    sigma_b = sigma.view(B, 1, 1)

    noise = torch.randn_like(x)
    cond_mask = obs_mask * (1.0 - target_mask)         # observed AND not the hidden bit
    x_t = x + sigma_b * noise
    x_obs = x * cond_mask

    c_skip, c_out, c_in, _ = edm_preconditioning(sigma_b, cfg.sigma_data)
    f = net(c_in * x_t, x_obs, cond_mask, side, neigh_vals, neigh_mask, sigma)
    denoised = c_skip * x_t + c_out * f

    weight = (sigma_b ** 2 + cfg.sigma_data ** 2) / (sigma_b * cfg.sigma_data) ** 2
    sq_err = (denoised - x) ** 2

    # Only loss on hidden positions; mean over those positions per batch.
    mask = target_mask
    loss = (weight * sq_err * mask).sum() / mask.sum().clamp(min=1.0)
    return loss


# --------------------------------------------------------------------------- #
#  Heun sampler                                                               #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def csdi_sample(
    net: CSDINet,
    x_obs: torch.Tensor,
    cond_mask: torch.Tensor,
    target_mask: torch.Tensor,
    side: torch.Tensor,
    neigh_vals: torch.Tensor,
    neigh_mask: torch.Tensor,
    cfg: CSDIConfig,
    n_steps: int = 40,
) -> torch.Tensor:
    """Heun's 2nd-order sampler. Returns a single draw from the posterior."""
    device = x_obs.device
    sigmas = edm_sigmas(cfg, n_steps, device)
    x = torch.randn_like(x_obs) * sigmas[0]

    for i in range(n_steps):
        s_cur = sigmas[i].expand(x.shape[0])
        s_next = sigmas[i + 1]

        # Hard-condition: replace observed positions with their true (noised) value.
        x = torch.where(cond_mask > 0.5, x_obs + sigmas[i] * torch.randn_like(x_obs), x)

        c_skip, c_out, c_in, _ = edm_preconditioning(sigmas[i], cfg.sigma_data)
        f = net(c_in * x, x_obs, cond_mask, side, neigh_vals, neigh_mask, s_cur)
        denoised = c_skip * x + c_out * f
        d = (x - denoised) / sigmas[i].clamp(min=1e-8)

        # Euler step.
        x_next = x + (s_next - sigmas[i]) * d

        # Heun correction (skipped on the final step).
        if s_next > 0:
            c_skip2, c_out2, c_in2, _ = edm_preconditioning(s_next, cfg.sigma_data)
            f2 = net(c_in2 * x_next, x_obs, cond_mask, side, neigh_vals, neigh_mask,
                     s_next.expand(x.shape[0]))
            denoised2 = c_skip2 * x_next + c_out2 * f2
            d2 = (x_next - denoised2) / s_next.clamp(min=1e-8)
            x = x + 0.5 * (s_next - sigmas[i]) * (d + d2)
        else:
            x = x_next

    # Final hard-substitute of observed values.
    x = torch.where(cond_mask > 0.5, x_obs, x)
    return x


@torch.no_grad()
def csdi_sample_ensemble(
    net: CSDINet,
    x_obs: torch.Tensor,
    cond_mask: torch.Tensor,
    target_mask: torch.Tensor,
    side: torch.Tensor,
    neigh_vals: torch.Tensor,
    neigh_mask: torch.Tensor,
    cfg: CSDIConfig,
    n_samples: int = 32,
    n_steps: int = 40,
) -> torch.Tensor:
    """Stack of ``n_samples`` independent draws. Returns ``(K, B, V, T)``."""
    draws = []
    for _ in range(n_samples):
        draws.append(
            csdi_sample(net, x_obs, cond_mask, target_mask, side,
                        neigh_vals, neigh_mask, cfg, n_steps=n_steps)
        )
    return torch.stack(draws, dim=0)


# --------------------------------------------------------------------------- #
#  Realistic synthetic-mask generator (used during training)                  #
# --------------------------------------------------------------------------- #
def synthetic_mask(
    obs_mask: torch.Tensor,
    rng: np.random.Generator,
    block_len_dist: np.ndarray,         # empirical gap-length histogram
    p_var_dropout: float = 0.05,
    p_block: float = 0.5,
    p_random: float = 0.3,
) -> torch.Tensor:
    """Produce a synthetic mask of values to *hide* during training.

    Combines three regimes:

    * **Random** (Type A): independently drop ``p_random`` of valid samples.
    * **Block** (Type B/C): with prob ``p_block`` drop a contiguous run
      whose length is sampled from ``block_len_dist``.
    * **Variable-wise** (Type D): with prob ``p_var_dropout`` drop one
      whole variable channel across the sample.

    Only positions where the original observation is valid can be hidden,
    so we never invent supervision.
    """
    B, V, T = obs_mask.shape
    mask = torch.zeros_like(obs_mask)

    for b in range(B):
        if rng.random() < p_block:
            v = rng.integers(0, V)
            length = int(rng.choice(block_len_dist))
            start = int(rng.integers(0, max(1, T - length)))
            mask[b, v, start : start + length] = 1.0
        if rng.random() < p_random:
            rand = torch.rand(V, T, device=obs_mask.device) < p_random
            mask[b] = torch.maximum(mask[b], rand.float())
        if rng.random() < p_var_dropout:
            v = rng.integers(0, V)
            mask[b, v, :] = 1.0

    # Can only hide what was originally observed.
    return mask * obs_mask
