"""
diffusion.py
============

Score-based conditional diffusion model for spatial interpolation,
using the EDM (Karras et al. 2022) parameterization.

This module supports two runtimes:

* PyTorch on MPS (default, easier to debug),
* MLX on Metal (faster for the inner sampling loop on M-series; see
  the ``runtime`` flag in config.yaml).

The backbone shares the cross-attention conditioning idea with
``attention_unet`` but uses a smaller U-Net because the diffusion
target is a single-channel residual that turns out to be much easier
to learn than a full field. The covariate stack and station tokens
enter the noise predictor through the same cross-attention pattern.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# EDM noise schedule
# ---------------------------------------------------------------------

@dataclass
class EDMConfig:
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    sigma_data: float = 0.5
    rho: float = 7.0
    n_sampling_steps: int = 32


def edm_preconditioning(sigma: torch.Tensor, sigma_data: float):
    """Return c_skip, c_out, c_in, c_noise for the EDM parameterization."""
    c_skip = sigma_data**2 / (sigma**2 + sigma_data**2)
    c_out  = sigma * sigma_data / torch.sqrt(sigma**2 + sigma_data**2)
    c_in   = 1.0 / torch.sqrt(sigma**2 + sigma_data**2)
    c_noise = 0.25 * torch.log(sigma)
    return c_skip, c_out, c_in, c_noise


def edm_sigmas(cfg: EDMConfig, device) -> torch.Tensor:
    """Build the descending sigma schedule used at sampling time."""
    i = torch.arange(cfg.n_sampling_steps, device=device, dtype=torch.float32)
    t = (
        cfg.sigma_max ** (1.0 / cfg.rho)
        + i / (cfg.n_sampling_steps - 1)
        * (cfg.sigma_min ** (1.0 / cfg.rho) - cfg.sigma_max ** (1.0 / cfg.rho))
    ) ** cfg.rho
    return torch.cat([t, t.new_zeros(1)])


# ---------------------------------------------------------------------
# Backbone (PyTorch / MPS path)
# ---------------------------------------------------------------------

class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / half
        )
        a = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class _Down(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.t_proj = nn.Linear(t_dim, c_out)
        self.b1 = nn.Sequential(
            nn.GroupNorm(min(32, c_in), c_in),
            nn.SiLU(),
            nn.Conv2d(c_in, c_out, 3, padding=1),
        )
        self.b2 = nn.Sequential(
            nn.GroupNorm(min(32, c_out), c_out),
            nn.SiLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
        )
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, t_emb):
        h = self.b1(x) + self.t_proj(t_emb)[:, :, None, None]
        h = self.b2(h)
        return h + self.skip(x)


class _Up(_Down):
    pass


class _CrossAttn(nn.Module):
    def __init__(self, c, ctx_dim, n_heads=8):
        super().__init__()
        self.n_heads = n_heads
        self.scale = (c // n_heads) ** -0.5
        self.q = nn.Linear(c, c)
        self.k = nn.Linear(ctx_dim, c)
        self.v = nn.Linear(ctx_dim, c)
        self.out = nn.Linear(c, c)
        self.norm = nn.LayerNorm(c)

    def forward(self, x, ctx, ctx_mask):
        B, C, H, W = x.shape
        h = x.flatten(2).transpose(1, 2)
        hn = self.norm(h)
        q = self.q(hn).view(B, H * W, self.n_heads, C // self.n_heads).transpose(1, 2)
        k = self.k(ctx).view(B, ctx.size(1), self.n_heads, C // self.n_heads).transpose(1, 2)
        v = self.v(ctx).view(B, ctx.size(1), self.n_heads, C // self.n_heads).transpose(1, 2)
        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = attn.masked_fill(~ctx_mask[:, None, None, :], -1e4)
        attn = attn.softmax(dim=-1)
        o = (attn @ v).transpose(1, 2).reshape(B, H * W, C)
        return (self.out(o) + h).transpose(1, 2).view(B, C, H, W)


@dataclass
class DiffusionUNetConfig:
    in_channels: int
    cond_channels: int                       # covariate stack
    base_channels: int = 48
    depth: int = 4
    ctx_dim: int = 128
    n_attn_heads: int = 8
    t_dim: int = 128


class DiffusionUNet(nn.Module):
    """Noise predictor F_theta(x_sigma, sigma, cond, station_tokens)."""

    def __init__(self, cfg: DiffusionUNetConfig):
        super().__init__()
        self.cfg = cfg
        # Time embed
        self.t_embed = nn.Sequential(
            SinusoidalEmbedding(cfg.t_dim),
            nn.Linear(cfg.t_dim, cfg.t_dim * 4),
            nn.SiLU(),
            nn.Linear(cfg.t_dim * 4, cfg.t_dim * 4),
        )
        t_emb_dim = cfg.t_dim * 4

        # Input: x_sigma (in_channels) concatenated with covariates
        self.in_proj = nn.Conv2d(cfg.in_channels + cfg.cond_channels,
                                 cfg.base_channels, 3, padding=1)

        # Encoder
        chs = [cfg.base_channels * (2 ** s) for s in range(cfg.depth)]
        self.downs = nn.ModuleList()
        self.down_attns = nn.ModuleList()
        c_prev = cfg.base_channels
        for c in chs:
            self.downs.append(_Down(c_prev, c, t_emb_dim))
            self.down_attns.append(_CrossAttn(c, cfg.ctx_dim, cfg.n_attn_heads))
            c_prev = c

        # Bottleneck
        self.mid1 = _Down(c_prev, c_prev, t_emb_dim)
        self.mid_attn = _CrossAttn(c_prev, cfg.ctx_dim, cfg.n_attn_heads)
        self.mid2 = _Down(c_prev, c_prev, t_emb_dim)

        # Decoder
        self.ups = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        for c in reversed(chs):
            self.ups.append(_Up(c_prev + c, c, t_emb_dim))
            self.up_attns.append(_CrossAttn(c, cfg.ctx_dim, cfg.n_attn_heads))
            c_prev = c

        self.out = nn.Sequential(
            nn.GroupNorm(min(32, c_prev), c_prev),
            nn.SiLU(),
            nn.Conv2d(c_prev, cfg.in_channels, 3, padding=1),
        )

    def forward(self, x, sigma, cond, ctx, ctx_mask):
        t_emb = self.t_embed(sigma)
        h = self.in_proj(torch.cat([x, cond], dim=1))
        skips = []
        for d, a in zip(self.downs, self.down_attns):
            h = d(h, t_emb)
            h = a(h, ctx, ctx_mask)
            skips.append(h)
            h = F.avg_pool2d(h, 2)
        h = self.mid1(h, t_emb)
        h = self.mid_attn(h, ctx, ctx_mask)
        h = self.mid2(h, t_emb)
        for u, a, skip in zip(self.ups, self.up_attns, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
            h = u(torch.cat([h, skip], dim=1), t_emb)
            h = a(h, ctx, ctx_mask)
        return self.out(h)


# ---------------------------------------------------------------------
# Training and sampling helpers
# ---------------------------------------------------------------------

def edm_loss(
    model: DiffusionUNet,
    x0: torch.Tensor,          # target field, normalized
    cond: torch.Tensor,
    ctx: torch.Tensor,
    ctx_mask: torch.Tensor,
    cfg: EDMConfig,
) -> torch.Tensor:
    """EDM denoising loss with the standard log-normal sigma schedule."""
    B = x0.shape[0]
    log_sigma = torch.randn(B, device=x0.device) * 1.2 - 1.2
    sigma = log_sigma.exp().clamp(cfg.sigma_min, cfg.sigma_max)
    sig = sigma.view(B, 1, 1, 1)

    noise = torch.randn_like(x0) * sig
    x_noisy = x0 + noise
    c_skip, c_out, c_in, c_noise = edm_preconditioning(sig, cfg.sigma_data)

    pred = model(c_in * x_noisy, c_noise.flatten(), cond, ctx, ctx_mask)
    denoised = c_skip * x_noisy + c_out * pred

    w = (sig**2 + cfg.sigma_data**2) / (sig * cfg.sigma_data) ** 2
    loss = (w * (denoised - x0) ** 2).mean()
    return loss


@torch.no_grad()
def sample(
    model: DiffusionUNet,
    cond: torch.Tensor,
    ctx: torch.Tensor,
    ctx_mask: torch.Tensor,
    cfg: EDMConfig,
    shape: tuple[int, int, int, int],
    sampler: str = "heun",
) -> torch.Tensor:
    """Generate one sample from the conditional diffusion model.

    Heun's second-order sampler is the EDM default; it gives noticeably
    smoother fields than Euler at the same number of steps.
    """
    device = next(model.parameters()).device
    sigmas = edm_sigmas(cfg, device)
    x = torch.randn(*shape, device=device) * sigmas[0]

    for i in range(cfg.n_sampling_steps):
        s_cur = sigmas[i]
        s_nxt = sigmas[i + 1]
        sig = s_cur.expand(shape[0]).view(-1, 1, 1, 1)
        c_skip, c_out, c_in, c_noise = edm_preconditioning(sig, cfg.sigma_data)
        pred = model(c_in * x, c_noise.flatten(), cond, ctx, ctx_mask)
        denoised = c_skip * x + c_out * pred
        d_cur = (x - denoised) / s_cur
        x_next = x + (s_nxt - s_cur) * d_cur

        if sampler == "heun" and s_nxt > 0:
            sig_n = s_nxt.expand(shape[0]).view(-1, 1, 1, 1)
            c_skip_n, c_out_n, c_in_n, c_noise_n = edm_preconditioning(sig_n, cfg.sigma_data)
            pred_n = model(c_in_n * x_next, c_noise_n.flatten(), cond, ctx, ctx_mask)
            denoised_n = c_skip_n * x_next + c_out_n * pred_n
            d_next = (x_next - denoised_n) / s_nxt
            x = x + (s_nxt - s_cur) * 0.5 * (d_cur + d_next)
        else:
            x = x_next
    return x


@torch.no_grad()
def sample_ensemble(
    model: DiffusionUNet,
    cond: torch.Tensor,
    ctx: torch.Tensor,
    ctx_mask: torch.Tensor,
    cfg: EDMConfig,
    n_samples: int,
    out_channels: int,
) -> torch.Tensor:
    """Stack ``n_samples`` independent samples along a new leading dim."""
    B, _, H, W = cond.shape
    samples = []
    for _ in range(n_samples):
        s = sample(model, cond, ctx, ctx_mask, cfg,
                   shape=(B, out_channels, H, W))
        samples.append(s)
    return torch.stack(samples, dim=0)        # (S, B, C, H, W)
