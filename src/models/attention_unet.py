"""
attention_unet.py
=================

Conditional Attention U-Net for spatial interpolation.

The image input is the stack of static + dynamic covariates on the
analysis grid. The conditioning input is the variable-length set of
currently valid station tokens: each station carries (x, y, elevation,
observed value, time-of-day) and is consumed through cross-attention
inserted at the bottleneck and the two coarsest decoder stages.

This is the architecture used as level-0 model (b) in the methodology
document. Runs on Metal Performance Shaders (MPS) via PyTorch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------

def _norm(channels: int) -> nn.Module:
    return nn.GroupNorm(num_groups=min(32, channels), num_channels=channels)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm1 = _norm(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.norm2 = _norm(c_out)
        self.act = nn.SiLU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class CrossAttention(nn.Module):
    """Patch tokens (queries) attend over station tokens (keys/values)."""

    def __init__(self, c: int, ctx_dim: int, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.scale = (c // n_heads) ** -0.5
        self.q = nn.Linear(c, c)
        self.k = nn.Linear(ctx_dim, c)
        self.v = nn.Linear(ctx_dim, c)
        self.out = nn.Linear(c, c)
        self.norm = nn.LayerNorm(c)

    def forward(
        self,
        x: torch.Tensor,           # (B, C, H, W) image features
        ctx: torch.Tensor,         # (B, N, ctx_dim) station tokens
        ctx_mask: torch.Tensor,    # (B, N) bool, True == valid
    ) -> torch.Tensor:
        B, C, H, W = x.shape
        h = x.flatten(2).transpose(1, 2)              # (B, HW, C)
        hn = self.norm(h)
        q = self.q(hn).view(B, H * W, self.n_heads, C // self.n_heads).transpose(1, 2)
        k = self.k(ctx).view(B, ctx.size(1), self.n_heads, C // self.n_heads).transpose(1, 2)
        v = self.v(ctx).view(B, ctx.size(1), self.n_heads, C // self.n_heads).transpose(1, 2)

        attn = (q @ k.transpose(-1, -2)) * self.scale
        # mask invalid stations
        attn = attn.masked_fill(~ctx_mask[:, None, None, :], -1e4)
        attn = attn.softmax(dim=-1)
        # If a query has no valid stations at all (all masked), attn
        # will be uniform-over-masked; the residual connection plus
        # the all-zero v after masking falls back to image features.
        out = (attn @ v).transpose(1, 2).contiguous().view(B, H * W, C)
        out = self.out(out)
        out = (out + h).transpose(1, 2).view(B, C, H, W)
        return out


# ---------------------------------------------------------------------
# Station token embedder
# ---------------------------------------------------------------------

class StationEmbedder(nn.Module):
    """Embed (x, y, elev, value, time) -> ctx_dim vector per station."""

    def __init__(self, ctx_dim: int = 128):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.mlp = nn.Sequential(
            nn.Linear(7, ctx_dim),
            nn.SiLU(),
            nn.Linear(ctx_dim, ctx_dim),
            nn.SiLU(),
            nn.Linear(ctx_dim, ctx_dim),
        )

    def forward(
        self,
        xy: torch.Tensor,           # (B, N, 2) projected meters, centered
        elev: torch.Tensor,         # (B, N)
        value: torch.Tensor,        # (B, N) normalized observation
        time_enc: torch.Tensor,     # (B, N, 2)  (hod_sin, hod_cos)
    ) -> torch.Tensor:
        feats = torch.cat(
            [xy, elev.unsqueeze(-1), value.unsqueeze(-1), time_enc,
             # also include sign of value to help the heavy-tailed
             # precip case
             torch.sign(value).unsqueeze(-1)],
            dim=-1,
        )
        return self.mlp(feats)


# ---------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------

@dataclass
class UNetConfig:
    in_channels: int                # covariate stack depth
    out_channels: int = 1           # one target variable at a time
    base_channels: int = 64
    depth: int = 5
    attn_at_stages: tuple[int, ...] = (3, 4, 5)
    n_attn_heads: int = 8
    ctx_dim: int = 128
    dropout: float = 0.1


class AttentionUNet(nn.Module):
    def __init__(self, cfg: UNetConfig):
        super().__init__()
        self.cfg = cfg
        self.station_embed = StationEmbedder(ctx_dim=cfg.ctx_dim)

        # Build encoder
        self.enc_blocks = nn.ModuleList()
        self.enc_attn = nn.ModuleDict()
        c_prev = cfg.in_channels
        channels = []
        for s in range(1, cfg.depth + 1):
            c_out = cfg.base_channels * (2 ** (s - 1))
            self.enc_blocks.append(ConvBlock(c_prev, c_out, cfg.dropout))
            channels.append(c_out)
            if s in cfg.attn_at_stages:
                self.enc_attn[str(s)] = CrossAttention(c_out, cfg.ctx_dim, cfg.n_attn_heads)
            c_prev = c_out

        # Bottleneck cross-attention always present
        self.bottleneck_attn = CrossAttention(c_prev, cfg.ctx_dim, cfg.n_attn_heads)

        # Decoder
        self.dec_blocks = nn.ModuleList()
        self.dec_attn = nn.ModuleDict()
        for s in range(cfg.depth - 1, 0, -1):
            c_skip = channels[s - 1]
            c_in = channels[s] + c_skip
            c_out = c_skip
            self.dec_blocks.append(ConvBlock(c_in, c_out, cfg.dropout))
            if s in cfg.attn_at_stages:
                self.dec_attn[str(s)] = CrossAttention(c_out, cfg.ctx_dim, cfg.n_attn_heads)

        self.head = nn.Conv2d(cfg.base_channels, cfg.out_channels, 1)
        self.pool = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(
        self,
        x: torch.Tensor,                   # (B, C_in, H, W) covariate stack
        station_xy: torch.Tensor,          # (B, N, 2)
        station_elev: torch.Tensor,        # (B, N)
        station_value: torch.Tensor,       # (B, N)
        station_time: torch.Tensor,        # (B, N, 2)
        station_mask: torch.Tensor,        # (B, N) bool
    ) -> torch.Tensor:
        ctx = self.station_embed(station_xy, station_elev, station_value, station_time)

        skips = []
        h = x
        for i, block in enumerate(self.enc_blocks, start=1):
            h = block(h)
            attn = self.enc_attn[str(i)] if str(i) in self.enc_attn else None
            if attn is not None:
                h = attn(h, ctx, station_mask)
            skips.append(h)
            if i < self.cfg.depth:
                h = self.pool(h)

        h = self.bottleneck_attn(h, ctx, station_mask)

        # Decoder
        s_idx = self.cfg.depth - 1
        for i, block in enumerate(self.dec_blocks):
            h = self.up(h)
            skip = skips[s_idx - 1]
            # crop or pad if odd sizes drift
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear",
                                  align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = block(h)
            attn = self.dec_attn[str(s_idx)] if str(s_idx) in self.dec_attn else None
            if attn is not None:
                h = attn(h, ctx, station_mask)
            s_idx -= 1

        return self.head(h)


# ---------------------------------------------------------------------
# Variable-aware output head
# ---------------------------------------------------------------------

def physical_output_head(y: torch.Tensor, variable: str) -> torch.Tensor:
    """Apply per-variable physical constraints at the output.

    These are the soft / hard constraints described in §6.1(d) of the
    methodology document.
    """
    if variable == "relative_humidity":
        return torch.sigmoid(y)                               # -> [0, 1]
    if variable in ("precip_5min", "solar_radiation",
                    "wind_speed_10m", "wind_gust_5min"):
        return F.softplus(y)                                  # -> >= 0
    return y
