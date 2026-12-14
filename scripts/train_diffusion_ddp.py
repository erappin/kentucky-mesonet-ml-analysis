#!/usr/bin/env python
"""
train_diffusion_ddp.py
======================

Multi-GPU training driver for the score-based spatial DIFFUSION level-0 member
on the Kentucky Mesonet tile dataset. This is the diffusion sibling of
train_unet_ddp.py: it reuses the SAME proven harness (DDP setup, TileDataset
data path with the blosc-thread worker_init, DistributedSampler, bf16 autocast,
warmup->cosine LR, grad accumulation, rank-0 checkpointing) and swaps only:

    * model : src.models.diffusion.DiffusionUNet      (not AttentionUNet)
    * loss  : src.models.diffusion_cuda.edm_loss       (not masked_mse)
    * ckpt  : checkpoints/diffusion_{variable}_{tag}.pt

The diffusion model has never been trained (no checkpoint existed); this script
is what produces the first one. All compute is on the dual-A6000 Linux server;
device is forced to cuda:{local_rank} exactly as the U-Net driver does, so the
device="mps" dataclass default (Mac lineage) is never used.

Launch (both GPUs):
    torchrun --standalone --nproc_per_node=2 scripts/train_diffusion_ddp.py \
        --variable air_temperature --use-hrrr --epochs 60 --per-gpu-batch 4

Smoke (a few hundred steps, one GPU, confirms loss decreases + memory fits):
    python scripts/train_diffusion_ddp.py --variable air_temperature --use-hrrr \
        --epochs 1 --samples-per-epoch 256 --smoke

DIFFUSION TARGET (Option A): the model denoises the DENSE IDW analysis field
(covariate channel 0, already computed by _build_x in normalized space),
conditioned on the full 23-channel covariate stack plus the held-in station
tokens. The dataset's `target` is SPARSE (held-out station cells only, for the
U-Net's masked loss) and is NOT usable by the dense edm_loss; see
batch_to_diffusion_inputs(). Station tokens are stacked from xy/elev/val/time
into (B, N, 6), so ctx_dim = 6.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader


def _worker_init(worker_id):
    """Pin numeric/IO thread pools to 1 inside each DataLoader worker (identical
    to train_unet_ddp.py — without this, zarr/blosc spins a ThreadPoolExecutor
    inside a forked worker and deadlocks against the mp queue feeder)."""
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["BLOSC_NTHREADS"] = "1"
    try:
        import numcodecs.blosc as _blosc
        _blosc.set_nthreads(1)
    except Exception:
        pass
    try:
        import blosc as _b
        _b.set_nthreads(1)
    except Exception:
        pass


from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig
from src.models.diffusion import DiffusionUNet, DiffusionUNetConfig, EDMConfig
# Use the DATA-SPACE edm_loss from diffusion.py, NOT the network-space one in
# diffusion_cuda.py. They are the same EDM objective algebraically, but the
# diffusion_cuda version computes target=(clean - c_skip*x_noisy)/c_out and at
# small sigma c_out->0, so target explodes and (weight up to 1e8)*target^2
# overflows bf16 -> NaN (confirmed by diagnostic). The diffusion.py form computes
# denoised = c_skip*x_noisy + c_out*pred with NO division, stable at all sigma.
from src.models.diffusion import edm_loss
from src.models.diffusion import edm_preconditioning


def edm_loss_masked_residual(model, residual, cond, ctx, ctx_mask, cfg, tmask):
    """Masked-residual EDM denoising loss (data-space, stable like diffusion.py's
    edm_loss) supervised ONLY at held-out station cells.

    residual : (B,1,H,W) the target field = truth - IDW (normalized), nonzero
               only at held-out cells (elsewhere it is 0 and ignored via tmask).
    tmask    : (B,1,H,W) 1.0 at held-out station cells, 0 elsewhere.

    The model denoises the FULL residual field, but the loss is averaged ONLY over
    masked cells, so the unsupervised pixels do not pull the objective. This breaks
    the IDW echo: the target is the correction IDW lacks, not a channel the model
    can copy from the conditioner."""
    B = residual.shape[0]
    log_sigma = torch.randn(B, device=residual.device) * 1.2 - 1.2
    sigma = log_sigma.exp().clamp(cfg.sigma_min, cfg.sigma_max)
    sig = sigma.view(B, 1, 1, 1)

    noise = torch.randn_like(residual) * sig
    x_noisy = residual + noise
    c_skip, c_out, c_in, c_noise = edm_preconditioning(sig, cfg.sigma_data)

    pred = model(c_in * x_noisy, c_noise.flatten(), cond, ctx, ctx_mask)
    denoised = c_skip * x_noisy + c_out * pred

    w = (sig**2 + cfg.sigma_data**2) / (sig * cfg.sigma_data) ** 2
    sq = w * (denoised - residual) ** 2          # (B,1,H,W)
    # average over masked cells only
    denom = tmask.sum().clamp(min=1.0)
    return (sq * tmask).sum() / denom

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
CKPT_DIR = ROOT / "checkpoints"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"


# --------------------------------------------------------------------- #
#  DDP setup  (identical to train_unet_ddp.py)
# --------------------------------------------------------------------- #
def ddp_setup() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        dist.init_process_group("nccl", rank=rank, world_size=world)
        torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def is_main(rank: int) -> bool:
    return rank == 0


def log_setup(rank: int):
    logging.basicConfig(level=logging.INFO if is_main(rank) else logging.WARNING,
                        format=f"%(asctime)s [rank{rank}] %(levelname)s: %(message)s")
    return logging.getLogger("train_diffusion_ddp")


def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


# --------------------------------------------------------------------- #
#  Batch -> diffusion inputs  (Option A: denoise the dense IDW analysis field)
# --------------------------------------------------------------------- #
# The diffusion model denoises a DENSE field. The dataset's `target` is SPARSE
# (values only at held-out station cells, for the U-Net's masked loss), so it
# CANNOT be the diffusion target. Option A uses the IDW analysis field, which the
# dataset already computes as channel 0 of the covariate stack `x` (confirmed
# from _build_x: chans[0] = rs(idw), in normalized obs space — the correct target
# space, since the model trains/samples normalized and denorms only at predict).
#
# Conditioning:
#   condition      = covariate stack x  (B, 23, H, W)   -- includes IDW at ch0
#   clean (target) = x[:, 0:1]          (B, 1,  H, W)   -- the dense IDW field
#   station_tokens = stack(xy, elev, val, time) -> (B, N, 6); ctx_dim = 6
#   station_mask   = s_mask             (B, N) bool
#
# NOTE: the target (IDW ch0) is ALSO present in the conditioner. That is fine and
# standard for conditional diffusion (the model sees the prior it refines); the
# value the diffusion member adds over plain IDW is the learned, spatially
# coherent, multi-covariate-conditioned correction and the sample spread.
IDW_CHANNEL = 0  # _build_x channel order: [0] idw, ... (confirmed from source)


def _build_station_tokens(batch, device):
    """Stack the 5 per-station arrays into (B, N, 6) tokens + (B, N) mask.
    Feature order: x, y, elev, val, time_sin, time_cos  -> ctx_dim = 6."""
    xy = batch["station_xy"].to(device)          # (B, N, 2)
    elev = batch["station_elev"].to(device)      # (B, N)
    val = batch["station_value"].to(device)      # (B, N)
    tim = batch["station_time"].to(device)       # (B, N, 2)
    mask = batch["station_mask"].to(device)      # (B, N) bool
    tokens = torch.cat([xy, elev.unsqueeze(-1), val.unsqueeze(-1), tim], dim=-1)  # (B,N,6)
    return tokens.float(), mask.bool()


def batch_to_diffusion_inputs(batch, device, log, target_mode="idw", _checked={}):
    """Map a TileDataset batch to diffusion inputs.

    target_mode='idw'  (Option A): clean = IDW field (x ch0); dense loss; the
        model echoes IDW because the target is a visible conditioner channel.
    target_mode='masked_residual': clean = truth - IDW at held-out cells
        (residual, normalized), supervised ONLY where target_mask==1 (held-out
        stations). Breaks the echo: the target is the correction IDW lacks.

    Returns (clean, condition, station_tokens, station_mask, tmask) where tmask is
    None for 'idw' (dense loss) and the (B,1,H,W) held-out mask for residual."""
    need = ["x", "station_xy", "station_elev", "station_value", "station_time", "station_mask"]
    if target_mode == "masked_residual":
        need += ["target", "target_mask"]
    if not _checked:
        missing = [k for k in need if k not in batch]
        if missing:
            log.error("diffusion mapping (%s) needs keys %s; missing %s. Batch keys: %s",
                      target_mode, need, missing, list(batch.keys()))
            raise KeyError(f"diffusion batch missing {missing}")
        _checked["ok"] = True
        if target_mode == "masked_residual":
            log.info("Diffusion (masked-residual) inputs: condition=x(%s), "
                     "clean=target-x[:,0:1] at held-out cells, supervised by target_mask",
                     tuple(batch["x"].shape))
        else:
            log.info("Diffusion (Option A) inputs: condition=x(%s), clean=x[:,0:1] (dense IDW), "
                     "tokens=stack(xy,elev,val,time)->(B,N,6)", tuple(batch["x"].shape))
    cond = batch["x"].to(device, non_blocking=True)             # (B, 23, H, W)
    tokens, mask = _build_station_tokens(batch, device)
    if target_mode == "masked_residual":
        truth = batch["target"].to(device, non_blocking=True)         # (B,1,H,W) sparse truth
        tmask = batch["target_mask"].to(device, non_blocking=True)    # (B,1,H,W)
        idw = cond[:, IDW_CHANNEL:IDW_CHANNEL + 1]
        residual = (truth - idw) * tmask    # zero outside held-out cells; nonzero = truth-IDW
        return residual.contiguous(), cond, tokens, mask, tmask
    clean = cond[:, IDW_CHANNEL:IDW_CHANNEL + 1].contiguous()   # (B, 1, H, W) dense IDW
    return clean, cond, tokens, mask, None


# --------------------------------------------------------------------- #
#  Train
# --------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", default="air_temperature")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--per-gpu-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--samples-per-epoch", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--base-channels", type=int, default=64,
                    help="must keep every stage (base*2^s) divisible by 32 for the model's "
                         "GroupNorm; 64 -> 64/128/256/512 all OK (48 fails: 48 %% 32 != 0)")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--ctx-dim", type=int, default=128)
    ap.add_argument("--use-hrrr", action="store_true",
                    help="add HRRR covariate channels (cond_channels 13->23)")
    ap.add_argument("--tag", default="final3yr",
                    help="checkpoint suffix: diffusion_{variable}_{tag}.pt")
    ap.add_argument("--train-start", default="2021-01-01T00")
    ap.add_argument("--train-end",   default="2024-01-01T00")
    ap.add_argument("--val-start",   default="2024-01-01T00")
    ap.add_argument("--val-end",     default="2025-01-01T00")
    ap.add_argument("--ema-decay", type=float, default=0.999,
                    help="EMA of weights for sampling stability (diffusion standard)")
    ap.add_argument("--target", default="masked_residual",
                    choices=["idw", "masked_residual"],
                    help="diffusion target. 'idw' = Option A (denoise IDW field, echoes IDW); "
                         "'masked_residual' = denoise truth-IDW supervised at held-out cells "
                         "(breaks the echo). Default masked_residual.")
    ap.add_argument("--smoke", action="store_true",
                    help="cap to a few hundred steps, assert loss finite + decreasing, exit")
    args = ap.parse_args()

    rank, world, local = ddp_setup()
    log = log_setup(rank)
    device = torch.device(f"cuda:{local}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if is_main(rank):
        log.info("World=%d GPU(s). variable=%s epochs=%d per-gpu-batch=%d grad-accum=%d "
                 "-> eff batch=%d | use_hrrr=%s smoke=%s",
                 world, args.variable, args.epochs, args.per_gpu_batch, args.grad_accum,
                 args.per_gpu_batch * world * args.grad_accum, args.use_hrrr, args.smoke)

    # ---- datasets (train 2021-2023, val 2024) -- identical construction to U-Net ----
    grid = GridSpec()
    spe = 256 if args.smoke else args.samples_per_epoch
    train_times = np.arange(args.train_start, args.train_end,
                            np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
    val_times = np.arange(args.val_start, args.val_end,
                          np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
    HRRR = HRRR_ZARR if args.use_hrrr else None
    train_cfg = TileDatasetConfig(variable=args.variable, use_hrrr=args.use_hrrr,
                                  tile=args.tile, samples_per_epoch=spe)
    train_ds = TileDataset(train_cfg, grid, CACHE, STATIC, times=train_times,
                           split="train", hrrr_zarr=HRRR)
    val_cfg = TileDatasetConfig(variable=args.variable, use_hrrr=args.use_hrrr, tile=args.tile,
                                samples_per_epoch=max(128, spe // 8))
    val_ds = TileDataset(val_cfg, grid, CACHE, STATIC, times=val_times,
                         norm_stats=train_ds.norm, split="val", hrrr_zarr=HRRR)

    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                       shuffle=True) if world > 1 else None
    train_loader = DataLoader(train_ds, batch_size=args.per_gpu_batch, sampler=train_sampler,
                              shuffle=(train_sampler is None), num_workers=args.workers,
                              worker_init_fn=_worker_init, pin_memory=True,
                              persistent_workers=(args.workers > 0),
                              prefetch_factor=4 if args.workers > 0 else None)

    # ---- model: infer channel counts from one batch, build DiffusionUNet ----
    probe = next(iter(train_loader))
    clean0, cond0, tok0, mask0, tmask0 = batch_to_diffusion_inputs(
        probe, device, log, target_mode=args.target)
    out_ch = clean0.shape[1]
    cond_ch = cond0.shape[1]
    ctx_dim = tok0.shape[-1]
    if is_main(rank):
        log.info("target=%s | Inferred channels: out=%d cond=%d ctx_dim=%d (clean %s, cond %s, tokens %s)",
                 args.target, out_ch, cond_ch, ctx_dim,
                 tuple(clean0.shape), tuple(cond0.shape), tuple(tok0.shape))

    dcfg = DiffusionUNetConfig(in_channels=out_ch, cond_channels=cond_ch,
                               base_channels=args.base_channels, depth=args.depth,
                               ctx_dim=ctx_dim)
    # The model's _Down/_Up blocks use GroupNorm(min(32, C), C); every stage width
    # base*2^s must be divisible by 32 (or be < 32). Fail fast with a clear message.
    bad = [args.base_channels * (2 ** s) for s in range(args.depth)
           if (args.base_channels * (2 ** s)) >= 32 and (args.base_channels * (2 ** s)) % 32 != 0]
    if bad:
        log.error("base-channels=%d depth=%d gives stage widths %s; %s not divisible by 32 "
                  "(GroupNorm requirement). Use a 32-friendly width, e.g. --base-channels 64.",
                  args.base_channels, args.depth,
                  [args.base_channels * (2 ** s) for s in range(args.depth)], bad)
        sys.exit(2)
    model = DiffusionUNet(dcfg).to(device)
    # the sampler reads model.cfg.out_channels; ensure it exists for the predict stage
    if not hasattr(model.cfg, "out_channels"):
        setattr(model.cfg, "out_channels", out_ch)
    edm_cfg = EDMConfig()

    if world > 1:
        model = DDP(model, device_ids=[local], output_device=local,
                    find_unused_parameters=False)
    raw_model = model.module if hasattr(model, "module") else model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.95))
    ema = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}

    total_steps = args.epochs * max(1, len(train_loader)) // args.grad_accum
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"diffusion_{args.variable}_{args.tag}.pt"

    step = 0
    first_loss = None
    last_loss = None
    loss_hist = []  # per-optimizer-step loss, for a noise-robust smoke verdict
    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        running, n_acc = 0.0, 0
        for it, batch in enumerate(train_loader):
            clean, cond, tok, mask, tmask = batch_to_diffusion_inputs(
                batch, device, log, target_mode=args.target)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if args.target == "masked_residual":
                    loss = edm_loss_masked_residual(raw_model, clean, cond, tok, mask, edm_cfg, tmask)
                else:
                    loss = edm_loss(raw_model, clean, cond, tok, mask, edm_cfg)
            (loss / args.grad_accum).backward()
            running += loss.item(); n_acc += 1

            if (it + 1) % args.grad_accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, total_steps, args.lr, args.warmup)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step(); opt.zero_grad(set_to_none=True)
                # EMA update
                with torch.no_grad():
                    for k, v in raw_model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(args.ema_decay).add_(v, alpha=1 - args.ema_decay)
                        else:
                            ema[k].copy_(v)
                step += 1
                avg_so_far = running / max(1, n_acc)
                # Track first/last loss on EVERY optimizer step so the smoke
                # metric is valid even for very short runs. The smoke epoch may
                # do far fewer than 20 optimizer steps (e.g. 256 samples / batch 4
                # / grad-accum 8 = 8 steps), so gating the capture on step % 20
                # would leave first/last unset -> a FALSE NaN in the smoke report.
                if first_loss is None:
                    first_loss = avg_so_far
                last_loss = avg_so_far
                loss_hist.append(avg_so_far)
                if is_main(rank) and (step % 20 == 0 or args.smoke):
                    log.info("epoch %d step %d lr %.2e loss %.4f",
                             epoch, step, opt.param_groups[0]["lr"], avg_so_far)
                    running, n_acc = 0.0, 0
                if args.smoke and step >= 200:
                    break
        if args.smoke and step >= 200:
            break

    # ---- checkpoint (rank 0): save EMA weights + norm + config (sampler needs norm) ----
    if is_main(rank):
        torch.save({"model": raw_model.state_dict(), "ema": ema,
                    "norm": train_ds.norm, "dcfg": vars(dcfg), "edm": vars(edm_cfg),
                    "variable": args.variable, "use_hrrr": args.use_hrrr,
                    "target": args.target, "out_channels": out_ch}, ckpt_path)
        log.info("saved checkpoint -> %s", ckpt_path)
        if args.smoke:
            finite = (len(loss_hist) > 0 and all(np.isfinite(l) for l in loss_hist))
            n = len(loss_hist)
            # Trend over the whole short run, robust to step-to-step noise:
            # compare the mean of the first third to the last third.
            if finite and n >= 3:
                k = max(1, n // 3)
                trend_down = (np.mean(loss_hist[-k:]) <= np.mean(loss_hist[:k]))
            else:
                trend_down = finite  # too few steps to judge trend; finiteness is the gate
            log.info("SMOKE: steps=%d first=%.4f last=%.4f min=%.4f max=%.4f finite=%s trend_down=%s",
                     n, first_loss if first_loss is not None else float('nan'),
                     last_loss if last_loss is not None else float('nan'),
                     min(loss_hist) if loss_hist else float('nan'),
                     max(loss_hist) if loss_hist else float('nan'), finite, trend_down)
            log.info("SMOKE %s", "PASS" if (finite and trend_down) else
                     "CHECK (loss non-finite or not trending down — inspect before full run)")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
