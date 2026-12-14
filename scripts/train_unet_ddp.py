#!/usr/bin/env python
"""
train_unet_ddp.py
=================

Multi-GPU training driver for the Attention U-Net on the Kentucky Mesonet
tile dataset. Wraps the project's REAL UNetTrainer logic across both
A6000s using DistributedDataParallel + a DistributedSampler over
TileDataset (METHODOLOGY.md §8.1).

This does NOT reimplement the training loop — it reuses:
    * src.models.attention_unet.AttentionUNet / UNetConfig / physical_output_head
    * src.training.trainer.masked_mse              (the exact loss)
    * src.data.tile_dataset.TileDataset            (the §8.1 data path)
and adds only the three things needed for two GPUs:
    1. DDP wrap of the model (NCCL),
    2. DistributedSampler so each rank sees a disjoint shard,
    3. rank-0-only logging and checkpointing.

Launch (both GPUs):
    torchrun --standalone --nproc_per_node=2 scripts/train_unet_ddp.py \
        --variable air_temperature --epochs 1 --per-gpu-batch 4

Single GPU (debug):
    python scripts/train_unet_ddp.py --variable air_temperature --epochs 1

The optimizer/schedule/early-stop semantics mirror TrainerConfig §8.2:
AdamW lr=3e-4 wd=1e-2, linear warmup then cosine, bf16 autocast,
gradient accumulation, grad clip 1.0.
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
    """Pin numeric/IO thread pools to 1 inside each DataLoader worker.

    Each forked worker reads one HRRR tile at a time, so it needs no internal
    thread pool. Worse, zarr/blosc spinning up a ThreadPoolExecutor inside a
    forked worker deadlocks against the multiprocessing queue feeder (workers
    produce samples but block forever trying to send them back). Capping
    threads to 1 removes the pool and the deadlock.
    """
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
from src.models.attention_unet import AttentionUNet, UNetConfig, physical_output_head
from src.training.trainer import masked_mse
from src.training.quantile import (
    is_quantile_variable, DEFAULT_QUANTILES, z_floor_for,
    build_monotone_quantiles, quantile_pinball_loss,
)

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
CKPT_DIR = ROOT / "checkpoints"


# --------------------------------------------------------------------- #
#  DDP setup
# --------------------------------------------------------------------- #
def ddp_setup() -> tuple[int, int, int]:
    """Return (rank, world_size, local_rank). Works with or without torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        dist.init_process_group("nccl", rank=rank, world_size=world)
        torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0  # single-process fallback


def is_main(rank: int) -> bool:
    return rank == 0


def log_setup(rank: int):
    logging.basicConfig(
        level=logging.INFO if is_main(rank) else logging.WARNING,
        format=f"%(asctime)s [rank{rank}] %(levelname)s: %(message)s",
    )
    return logging.getLogger("train_unet_ddp")


# --------------------------------------------------------------------- #
#  LR schedule (§8.2): linear warmup -> cosine to lr/10
# --------------------------------------------------------------------- #
def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


# --------------------------------------------------------------------- #
#  Train
# --------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", default="air_temperature")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--per-gpu-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--samples-per-epoch", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--base-channels", type=int, default=64)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--use-hrrr", action="store_true",
                    help="add HRRR covariate channels (in_channels 13->23)")
    ap.add_argument("--tag", default="",
                    help="suffix for checkpoint name: unet_{variable}_{tag}.pt (protects other runs)")
    ap.add_argument("--train-start", default="2021-01-01T00")
    ap.add_argument("--train-end",   default="2024-01-01T00")
    ap.add_argument("--val-start",   default="2024-01-01T00")
    ap.add_argument("--val-end",     default="2025-01-01T00")
    ap.add_argument("--use-goes", action="store_true",
                    help="append GOES channels (swdn_proxy, log-COD, validity) "
                         "from covariate_goes.zarr (Part B 5d)")
    ap.add_argument("--mask-goes", action="store_true",
                    help="zero the GOES channels (A/B baseline arm; keeps the "
                         "26-channel architecture identical across arms)")
    ap.add_argument("--quantiles", default="",
                    help="comma-separated quantile levels for the CRPS-quantile "
                         "path (precip/gust). Empty => module default "
                         "(0.05,0.25,0.5,0.75,0.95). Ignored for MSE variables.")
    args = ap.parse_args()

    rank, world, local = ddp_setup()
    log = log_setup(rank)
    device = torch.device(f"cuda:{local}")

    if is_main(rank):
        log.info("World size: %d GPU(s). Variable=%s epochs=%d per-gpu-batch=%d "
                 "grad-accum=%d -> effective batch=%d",
                 world, args.variable, args.epochs, args.per_gpu_batch,
                 args.grad_accum, args.per_gpu_batch * world * args.grad_accum)

    # ---- datasets (train 2021-2023, val 2024) ----
    grid = GridSpec()
    train_times = np.arange(args.train_start, args.train_end,
                            np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
    val_times = np.arange(args.val_start, args.val_end,
                          np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")

    common = dict(tile=args.tile, samples_per_epoch=args.samples_per_epoch)
    train_cfg = TileDatasetConfig(variable=args.variable, use_hrrr=args.use_hrrr,
                                  use_goes=args.use_goes, mask_goes=args.mask_goes,
                                  **common)
    HRRR = (ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr") if args.use_hrrr else None
    GOES = (ROOT / "data" / "cache" / "covariate_goes.zarr") if args.use_goes else None
    train_ds = TileDataset(train_cfg, grid, CACHE, STATIC, times=train_times,
                           split="train", hrrr_zarr=HRRR, goes_zarr=GOES)
    # share the train normalization with val (no leakage: stats are train-only)
    val_cfg = TileDatasetConfig(variable=args.variable, tile=args.tile, use_hrrr=args.use_hrrr,
                                use_goes=args.use_goes, mask_goes=args.mask_goes,
                                samples_per_epoch=max(500, args.samples_per_epoch // 8))
    val_ds = TileDataset(val_cfg, grid, CACHE, STATIC, times=val_times,
                         norm_stats=train_ds.norm, split="val", hrrr_zarr=HRRR,
                         goes_zarr=GOES)

    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                       shuffle=True) if world > 1 else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank,
                                     shuffle=False) if world > 1 else None

    # Use the default fork start method. (We briefly used spawn while a dask
    # thread pool was breaking fork; that pool is gone now that HRRR reads use
    # low-level zarr, and spawn actively congests the worker queue with the
    # 6 MB image tensors. Fork shares memory copy-on-write and is clean.)
    mp_ctx = None

    train_loader = DataLoader(
        train_ds, batch_size=args.per_gpu_batch, sampler=train_sampler,
        shuffle=(train_sampler is None), num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
        drop_last=True,
        worker_init_fn=_worker_init if args.workers else None,
        multiprocessing_context=mp_ctx,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.per_gpu_batch, sampler=val_sampler,
        shuffle=False, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
        worker_init_fn=_worker_init if args.workers else None,
        multiprocessing_context=mp_ctx,
    )

    # ---- model ----
    C_in = train_ds[0]["x"].shape[0]
    # CRPS-quantile path for precip/gust: K output channels (one per quantile),
    # a softplus-floored monotone head, and the pinball loss. MSE path otherwise.
    use_quantiles = is_quantile_variable(args.variable)
    if use_quantiles:
        taus = (tuple(float(x) for x in args.quantiles.split(","))
                if args.quantiles else DEFAULT_QUANTILES)
        K_out = len(taus)
        z_floor = z_floor_for(train_ds.norm)
        taus_t = torch.tensor(taus, device=device)
        if is_main(rank):
            log.info("CRPS-quantile path: variable=%s K=%d taus=%s z_floor=%.4f",
                     args.variable, K_out, taus, z_floor)
    else:
        taus = None; K_out = 1; z_floor = None; taus_t = None
    model = AttentionUNet(UNetConfig(
        in_channels=C_in, out_channels=K_out,
        base_channels=args.base_channels, depth=args.depth,
        attn_at_stages=(3, 4, 5),
    )).to(device)
    # Channels-last memory format: params, activations, and conv grads all
    # agree, so DDP's reduction buckets adopt the same layout (silences the
    # "grad strides do not match bucket view" warning) and Ampere conv
    # kernels run a few percent faster at bf16. The image input `x` is also
    # converted to channels-last per step (see training/eval loops below).
    model = model.to(memory_format=torch.channels_last)
    if world > 1:
        model = DDP(model, device_ids=[local], output_device=local,
                    find_unused_parameters=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.95))

    total_steps = args.epochs * (len(train_loader) // args.grad_accum)
    step = 0
    best_val = float("inf")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / (f"unet_{args.variable}_{args.tag}.pt" if args.tag
                            else f"unet_{args.variable}.pt")

    for epoch in range(args.epochs):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        opt.zero_grad(set_to_none=True)
        running, n_seen = 0.0, 0

        for it, batch in enumerate(train_loader):
            lr = lr_at(step, total_steps, args.lr, args.warmup)
            for g in opt.param_groups:
                g["lr"] = lr

            bt = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            bt["x"] = bt["x"].contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = model(bt["x"], bt["station_xy"], bt["station_elev"],
                             bt["station_value"], bt["station_time"], bt["station_mask"])
                if use_quantiles:
                    q = build_monotone_quantiles(pred, z_floor)
                    loss = quantile_pinball_loss(q, bt["target"], bt["target_mask"], taus_t)
                else:
                    pred = physical_output_head(pred, args.variable)
                    loss = masked_mse(pred, bt["target"], bt["target_mask"])

            (loss / args.grad_accum).backward()
            if (it + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1

            running += loss.item() * bt["x"].size(0)
            n_seen += bt["x"].size(0)
            if is_main(rank) and it % 50 == 0:
                log.info("ep=%d it=%d/%d lr=%.2e loss=%.4f",
                         epoch, it, len(train_loader), lr, loss.item())

        # ---- validation (all-reduced across ranks) ----
        val = evaluate(model, val_loader, device, args.variable,
                       quant=((z_floor, taus_t) if use_quantiles else None))
        if world > 1:
            t = torch.tensor([val], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.AVG)
            val = float(t.item())

        if is_main(rank):
            log.info("ep=%d  train=%.4f  val=%.4f  (best=%.4f)",
                     epoch, running / max(1, n_seen), val, best_val)
            if val < best_val:
                best_val = val
                sd = (model.module if world > 1 else model).state_dict()
                ckpt = {"model": sd, "norm": train_ds.norm,
                        # covariate input scaling as trained (src/data/input_scaling.py)
                        "goes_norm": getattr(train_ds, "_goes_norm", None),
                        "hrrr_norm": getattr(train_ds, "_hrrr_norm", None),
                        "variable": args.variable, "in_channels": C_in,
                        "out_channels": K_out, "config": vars(args)}
                if use_quantiles:
                    # everything the evaluator needs to reconstruct the head
                    ckpt["quantiles"] = list(taus)
                    ckpt["z_floor"] = float(z_floor)
                    ckpt["loss"] = "crps_quantile"
                torch.save(ckpt, ckpt_path)
                log.info("saved %s (val=%.4f)", ckpt_path, val)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if is_main(rank):
        log.info("DONE. Best val=%.4f  checkpoint=%s", best_val, ckpt_path)


@torch.no_grad()
def evaluate(model, loader, device, variable,
             quant=None) -> float:
    """Validation loss. For MSE variables: masked MSE. For quantile variables:
    masked pinball (CRPS-quantile). `quant`, when given, is (z_floor, taus_t)."""
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        bt = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        bt["x"] = bt["x"].contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(bt["x"], bt["station_xy"], bt["station_elev"],
                         bt["station_value"], bt["station_time"], bt["station_mask"])
            if quant is not None:
                z_floor, taus_t = quant
                q = build_monotone_quantiles(pred, z_floor)
                loss = quantile_pinball_loss(q.float(), bt["target"], bt["target_mask"], taus_t)
            else:
                pred = physical_output_head(pred, variable)
                loss = masked_mse(pred.float(), bt["target"], bt["target_mask"])
        tot += loss.item() * bt["x"].size(0)
        n += bt["x"].size(0)
    model.train()
    return tot / max(1, n)


if __name__ == "__main__":
    main()
