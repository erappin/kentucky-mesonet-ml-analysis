"""
diffusion_cuda.py
=================

Replacement for the MLX-runtime path in ``src/models/diffusion.py``.

On the M4 the diffusion model had two runtimes:
  * PyTorch + MPS  (default; easier to debug)
  * MLX + Metal    (faster Heun sampler on Apple Silicon)

On the Linux server there is no MLX. Instead we use:
  * PyTorch + CUDA, single-GPU (for small inference jobs)
  * PyTorch + CUDA + DDP, both A6000s (for training and large
    ensemble sampling)

The network architecture (DiffusionUNet) is unchanged from the M4
version — only the runtime layer is different. This file imports the
existing `DiffusionUNet` class from `diffusion.py` so the weights are
interchangeable (i.e., a checkpoint trained on the Mac in PyTorch+MPS
loads on the server in PyTorch+CUDA without conversion).

API parity with the MLX sampler:

    sampler = HeunSamplerCUDA(model, edm_cfg, device)
    samples = sampler.sample(
        condition,        # (B, C, H, W) on `device`
        n_samples,        # ensemble size
        station_tokens,   # cross-attention context
        ...
    )

Multi-GPU strategy
------------------
The diffusion ensemble is naturally embarrassingly parallel: each of the
`n_ensemble` members runs the same denoising loop with a different
initial noise seed. We shard the ensemble axis across DDP ranks rather
than the batch axis, which means:

  * Each GPU runs an independent Heun integration on `n_ensemble // 2`
    members.
  * No cross-GPU communication is needed during sampling itself.
  * Results are gathered to rank 0 at the end via `dist.all_gather`.

For training, we use standard DDP on the noise-prediction step: each
GPU sees a different mini-batch of (condition, noisy_target, sigma)
triples and gradients are averaged via NCCL all-reduce.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

# Reuse the network and EDM helpers from the original module — we are
# only swapping the runtime, not the architecture.
from .diffusion import (
    EDMConfig,
    DiffusionUNet,
    edm_preconditioning,
    edm_sigmas,
)
from ..utils.cuda_utils import is_main_process, log_memory

log = logging.getLogger(__name__)


# =====================================================================
#  Heun's 2nd-order sampler (CUDA, with optional DDP shard)
# =====================================================================

class HeunSamplerCUDA:
    """EDM Heun sampler that runs on CUDA with full ensemble parallelism.

    Functionally identical to the MLX sampler on the Mac. The only
    difference is the runtime — the EDM math is exactly the same, so
    samples are statistically equivalent to within fp32 round-off
    (and bf16 round-off if `precision='bf16'`).

    Parameters
    ----------
    model : DiffusionUNet
        The trained EDM-preconditioned U-Net.
    edm_cfg : EDMConfig
        Schedule and preconditioning constants.
    device : torch.device
        Where the model and samples live. Should be ``cuda:LOCAL_RANK``
        in a DDP context, or ``cuda:0`` otherwise.
    precision : {"fp32", "bf16", "fp16"}
        Forward precision. BF16 is the default on Ampere — same dynamic
        range as fp32, half the memory, ~2x throughput on A6000.
    use_compile : bool
        If True and PyTorch >= 2.4, wrap the forward in ``torch.compile``.
        On the A6000 this is a ~25% speedup for the U-Net. Disabled by
        default during development because compile errors are slow to
        debug; enable in production.
    """

    def __init__(
        self,
        model: DiffusionUNet,
        edm_cfg: EDMConfig,
        device: torch.device,
        precision: str = "bf16",
        use_compile: bool = False,
    ):
        self.model    = model.to(device).eval()
        self.edm_cfg  = edm_cfg
        self.device   = device
        self.dtype    = {"fp32": torch.float32,
                         "bf16": torch.bfloat16,
                         "fp16": torch.float16}[precision]
        if use_compile and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode="reduce-overhead")
        self._sigmas = edm_sigmas(edm_cfg, device)   # (n_steps+1,)

    # -----------------------------------------------------------------
    @torch.no_grad()
    def _denoise(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        condition: torch.Tensor,
        station_tokens: torch.Tensor,
        station_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single EDM-preconditioned model evaluation.

        `D_theta(x; sigma) = c_skip * x + c_out * F_theta(c_in * x; c_noise)`
        """
        c_skip, c_out, c_in, c_noise = edm_preconditioning(
            sigma, self.edm_cfg.sigma_data
        )
        # Broadcast preconditioning to (B,1,1,1)
        c_skip = c_skip.view(-1, 1, 1, 1).to(x.dtype)
        c_out  = c_out .view(-1, 1, 1, 1).to(x.dtype)
        c_in   = c_in  .view(-1, 1, 1, 1).to(x.dtype)
        # Network forward
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            f = self.model(
                (c_in * x),
                t=c_noise,
                condition=condition,
                station_tokens=station_tokens,
                station_mask=station_mask,
            )
        return c_skip * x + c_out * f.to(x.dtype)

    # -----------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        n_ensemble: int,
        station_tokens: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        shard_across_ddp: bool = True,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Generate `n_ensemble` samples conditioned on `condition`.

        Parameters
        ----------
        condition : (1, C_cond, H, W) tensor on self.device
            Spatial covariate stack for a single analysis hour/tile.
        n_ensemble : int
            Total ensemble size requested by the caller.
        station_tokens : (1, N, D_ctx) tensor
            Cross-attention context built by feature_engineering.
        station_mask : (1, N) bool
            True for valid stations, False for masked.
        shard_across_ddp : bool
            If True and DDP is initialized, each rank samples
            `ceil(n_ensemble / world_size)` members independently, and
            the result is gathered to rank 0 at the end.
        seed : int or None
            If provided, used as a per-rank-offset seed for the initial
            noise so the ensemble is reproducible.

        Returns
        -------
        samples : (n_ensemble, out_channels, H, W) tensor on rank-0,
                  empty tensor on other ranks.
        """
        if shard_across_ddp and dist.is_initialized():
            rank, world = dist.get_rank(), dist.get_world_size()
        else:
            rank, world = 0, 1

        # Per-rank ensemble slice
        per_rank = math.ceil(n_ensemble / world)
        start = rank * per_rank
        end   = min(start + per_rank, n_ensemble)
        local_n = max(0, end - start)

        if local_n == 0:
            # This rank has nothing to do this call, but we still need
            # to participate in the all_gather below.
            local_samples = torch.zeros(
                (0, self.model.cfg.out_channels,
                 condition.shape[-2], condition.shape[-1]),
                device=self.device, dtype=torch.float32,
            )
        else:
            # ----- Build the per-rank batch -----
            cond_b = condition.expand(local_n, -1, -1, -1).contiguous()
            tok_b  = station_tokens.expand(local_n, -1, -1).contiguous()
            mask_b = (station_mask.expand(local_n, -1).contiguous()
                      if station_mask is not None else None)

            # ----- Initialize from x_T ~ N(0, sigma_max^2) -----
            if seed is not None:
                g = torch.Generator(device=self.device).manual_seed(seed + rank)
            else:
                g = None
            x = (torch.randn(
                (local_n, self.model.cfg.out_channels,
                 condition.shape[-2], condition.shape[-1]),
                generator=g, device=self.device, dtype=torch.float32,
            ) * self._sigmas[0])

            # ----- Heun 2nd order integration -----
            sigmas = self._sigmas
            for i in range(len(sigmas) - 1):
                sigma_cur  = sigmas[i].expand(local_n)
                sigma_next = sigmas[i + 1].expand(local_n)

                # Euler step
                D_cur = self._denoise(x, sigma_cur, cond_b, tok_b, mask_b)
                d_cur = (x - D_cur) / sigma_cur.view(-1, 1, 1, 1)
                x_next = x + (sigma_next - sigma_cur).view(-1, 1, 1, 1) * d_cur

                # Heun correction (skipped at final step, sigma_next == 0)
                if sigmas[i + 1] > 0:
                    D_next = self._denoise(x_next, sigma_next, cond_b, tok_b, mask_b)
                    d_next = (x_next - D_next) / sigma_next.view(-1, 1, 1, 1)
                    x = x + (sigma_next - sigma_cur).view(-1, 1, 1, 1) * \
                        0.5 * (d_cur + d_next)
                else:
                    x = x_next

            local_samples = x.float()
            log_memory("diffusion_sample")

        # ----- Gather across DDP ranks back to rank 0 -----
        if shard_across_ddp and dist.is_initialized() and world > 1:
            # Pad to per_rank so all_gather sees same shape per rank
            pad = per_rank - local_samples.shape[0]
            if pad > 0:
                pad_t = torch.zeros(
                    (pad, *local_samples.shape[1:]),
                    device=self.device, dtype=local_samples.dtype,
                )
                local_samples = torch.cat([local_samples, pad_t], dim=0)

            gathered = [torch.zeros_like(local_samples) for _ in range(world)]
            dist.all_gather(gathered, local_samples)

            if rank == 0:
                full = torch.cat(gathered, dim=0)[:n_ensemble]
                return full
            else:
                return torch.empty(0, device=self.device)

        return local_samples


# =====================================================================
#  DDP training step (replaces MLX optim.step)
# =====================================================================

def edm_loss(
    model: DiffusionUNet,
    clean: torch.Tensor,
    condition: torch.Tensor,
    station_tokens: torch.Tensor,
    station_mask: torch.Tensor | None,
    edm_cfg: EDMConfig,
    p_mean: float = -1.2,
    p_std: float  =  1.2,
) -> torch.Tensor:
    """The standard EDM training objective.

    Identical to the M4 version; included here for clarity and to avoid
    a circular import with `diffusion.py` (which used to define an
    MLX-specific version).
    """
    B = clean.shape[0]
    # Log-normal sigma sample (Karras et al. 2022 § 5)
    log_sigma = torch.randn(B, device=clean.device) * p_std + p_mean
    sigma = log_sigma.exp()
    noise = torch.randn_like(clean) * sigma.view(-1, 1, 1, 1)

    c_skip, c_out, c_in, c_noise = edm_preconditioning(sigma, edm_cfg.sigma_data)
    c_skip = c_skip.view(-1, 1, 1, 1); c_out = c_out.view(-1, 1, 1, 1)
    c_in   = c_in  .view(-1, 1, 1, 1)
    weight = (sigma**2 + edm_cfg.sigma_data**2) / \
             ((sigma * edm_cfg.sigma_data) ** 2)
    weight = weight.view(-1, 1, 1, 1)

    x_noisy = clean + noise
    pred = model(c_in * x_noisy, t=c_noise,
                 condition=condition,
                 station_tokens=station_tokens,
                 station_mask=station_mask)
    target = (clean - c_skip * x_noisy) / c_out
    return (weight * (pred - target) ** 2).mean()


__all__ = ["HeunSamplerCUDA", "edm_loss"]
