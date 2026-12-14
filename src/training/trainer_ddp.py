"""
trainer_ddp.py
==============

Distributed training wrapper around the M4 single-device trainer at
``src/training/trainer.py``. Adds:

  * NCCL process-group setup via torchrun environment variables.
  * Per-GPU device pinning + NUMA-aware CPU affinity.
  * `DistributedDataParallel` model wrapping with bf16 mixed precision.
  * `DistributedSampler` on the training/validation DataLoaders.
  * Gradient clipping and accumulation that play nicely with DDP.
  * Rank-0-only checkpointing, logging, and Optuna trial reporting.

Invoked via:

    torchrun --standalone --nproc_per_node=2 \\
        -m src.training.trainer_ddp \\
        model=unet  data=stations_filled  epochs=80

The original ``trainer.py`` is imported and called for the inner loop
on rank 0 if launched without torchrun (i.e., single-process); when
launched under torchrun we use the DDP path below.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..utils.cuda_utils import (
    setup_ddp,
    cleanup_ddp,
    ddp_barrier,
    is_main_process,
    log_memory,
    configure_device_environment,
)

log = logging.getLogger(__name__)


# =====================================================================
#  CPU affinity (NUMA-aware)
# =====================================================================

def _pin_to_numa_node(local_rank: int, gpus_per_node: int = 2) -> None:
    """Pin this process to the CPU socket that is local to its GPU.

    The Eland Pro has two AMD EPYC 9754 sockets (one NUMA node each).
    Each A6000 hangs off one socket via PCIe; cross-socket PCIe traffic
    is measurably slower. We pin DDP worker N to NUMA node N so the
    DataLoader and DDP send/recv buffers live in fast local memory.

    Falls back silently if `psutil` or `os.sched_setaffinity` is not
    available (e.g. inside a container with restricted permissions).
    """
    try:
        import psutil
    except ImportError:
        return
    if not hasattr(os, "sched_setaffinity"):
        return
    try:
        n_cpu = os.cpu_count() or 1
        per_node = n_cpu // gpus_per_node
        first = local_rank * per_node
        last  = first + per_node - 1
        cpu_set = set(range(first, last + 1))
        os.sched_setaffinity(0, cpu_set)
        log.info("rank %d pinned to CPUs %d-%d (NUMA node %d)",
                 local_rank, first, last, local_rank)
    except Exception as e:
        log.warning("Could not pin CPU affinity: %s", e)


# =====================================================================
#  Reproducibility
# =====================================================================

def _seed_rank(seed_base: int, rank: int) -> None:
    """Each rank gets a different but reproducible seed."""
    import random, numpy as np
    s = seed_base + rank
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# =====================================================================
#  Loader factory
# =====================================================================

def make_ddp_loader(
    dataset,
    batch_size: int,
    rank: int,
    world_size: int,
    num_workers: int = 8,
    shuffle: bool = True,
    drop_last: bool = True,
    prefetch_factor: int = 4,
) -> DataLoader:
    """Build a DataLoader with a DistributedSampler.

    The sampler guarantees each rank sees a disjoint shard of the
    dataset every epoch. Worker count is per-rank, not total — so
    `num_workers=8` on a 2-GPU run means 16 DataLoader workers in total.
    """
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank,
        shuffle=shuffle, drop_last=drop_last,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=drop_last,
    )
    return loader


# =====================================================================
#  Generic DDP training loop
# =====================================================================

def train_ddp(
    cfg: Any,
    model: nn.Module,
    train_ds,
    val_ds,
    loss_fn,
    *,
    optimizer_factory,
    scheduler_factory=None,
    metric_fn=None,
    save_dir: str | Path = "checkpoints",
    tag: str = "unet",
) -> dict:
    """Train `model` with DDP across all visible GPUs.

    The function is deliberately generic — the U-Net trainer, the
    diffusion trainer, and the CSDI gap-filler trainer all call it with
    different `loss_fn` and `model` arguments.

    Parameters
    ----------
    cfg
        Hydra/OmegaConf config. Reads the following from ``training:``
        and ``hardware:`` blocks:

            hardware.precision        = "bf16" | "fp16" | "fp32"
            hardware.grad_clip        = 1.0
            hardware.compile          = false
            training.epochs           = 80
            training.batch_size       = 8       # per-GPU
            training.grad_accum_steps = 4
            training.lr               = 3e-4
            training.weight_decay     = 1e-2
            training.early_stop       = 10
    model, train_ds, val_ds, loss_fn
        Self-explanatory.
    optimizer_factory(model) -> Optimizer
    scheduler_factory(opt, steps) -> Scheduler or None
    metric_fn(pred, target) -> float       # lower is better
    """
    # ---- 0. DDP bootstrap -------------------------------------------------
    rank, world_size, local_rank, device = setup_ddp()
    _pin_to_numa_node(local_rank, gpus_per_node=world_size)
    _seed_rank(int(cfg.get("seed", 1337) if hasattr(cfg, "get") else 1337), rank)
    configure_device_environment(cfg)

    # ---- 1. Move + DDP-wrap model -----------------------------------------
    model = model.to(device)
    if bool(getattr(cfg.hardware, "compile", False)):
        model = torch.compile(model, mode="reduce-overhead")
    model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                find_unused_parameters=False)

    # ---- 2. Loaders -------------------------------------------------------
    bs   = int(cfg.training.batch_size)
    nw   = int(getattr(cfg.training, "num_workers", 8))
    train_loader = make_ddp_loader(train_ds, bs, rank, world_size,
                                   num_workers=nw, shuffle=True)
    val_loader   = make_ddp_loader(val_ds,   bs, rank, world_size,
                                   num_workers=nw, shuffle=False,
                                   drop_last=False)

    # ---- 3. Optim / sched / amp -------------------------------------------
    opt   = optimizer_factory(model)
    sched = scheduler_factory(opt, len(train_loader) * int(cfg.training.epochs)) \
            if scheduler_factory is not None else None

    precision = str(getattr(cfg.hardware, "precision", "bf16")).lower()
    amp_dtype = {"bf16": torch.bfloat16,
                 "fp16": torch.float16,
                 "fp32": torch.float32}[precision]
    use_amp = precision in ("bf16", "fp16")
    scaler  = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))
    accum   = int(getattr(cfg.training, "grad_accum_steps", 1))
    clip    = float(getattr(cfg.hardware, "grad_clip", 1.0))

    save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    patience = int(getattr(cfg.training, "early_stop", 10))
    stale    = 0

    # ---- 4. Epoch loop ----------------------------------------------------
    for epoch in range(int(cfg.training.epochs)):
        train_loader.sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        running = 0.0
        opt.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            # `batch` is a dict produced by the dataset's collate_fn; the
            # caller’s loss_fn unpacks it. Move tensors to device here.
            batch = _to_device(batch, device, non_blocking=True)

            sync_ctx = model.no_sync() if (step + 1) % accum != 0 else nullcontext()
            with sync_ctx:
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    loss = loss_fn(model, batch) / accum
                if precision == "fp16":
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            if (step + 1) % accum == 0:
                if precision == "fp16":
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                if precision == "fp16":
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                if sched is not None:
                    sched.step()
                opt.zero_grad(set_to_none=True)

            running += loss.item() * accum
            if step % 50 == 0:
                log_memory(f"{tag}_train")

        # ---- 5. Validation (rank 0 reports; all ranks contribute) ---------
        val_metric = _validate(model, val_loader, loss_fn, device, amp_dtype, use_amp)

        # All-reduce the running training loss for logging consistency
        if world_size > 1:
            t = torch.tensor(running / max(1, len(train_loader)), device=device)
            dist.all_reduce(t, op=dist.ReduceOp.AVG)
            train_loss = float(t.item())
        else:
            train_loss = running / max(1, len(train_loader))

        if is_main_process():
            log.info("epoch %3d | train %.4f | val %.4f | %.1fs",
                     epoch, train_loss, val_metric, time.time() - t0)
            # ---- 6. Best-checkpoint logic (rank 0 only) -------------------
            if val_metric < best_val:
                best_val = val_metric; stale = 0
                ck = save_dir / f"{tag}_best.pt"
                # Save the underlying module (unwrap DDP)
                torch.save({
                    "epoch":     epoch,
                    "model":     model.module.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict() if sched else None,
                    "val":       val_metric,
                    "cfg":       _to_plain(cfg),
                }, ck)
                log.info("  -> new best, saved %s", ck)
            else:
                stale += 1

        # All ranks need to see the early-stop decision. Broadcast.
        stop = torch.tensor(stale >= patience, device=device, dtype=torch.uint8)
        if world_size > 1:
            dist.broadcast(stop, src=0)
        if bool(stop.item()):
            if is_main_process():
                log.info("Early stopping at epoch %d (patience %d).", epoch, patience)
            break

        ddp_barrier()

    cleanup_ddp()
    return {"best_val": best_val}


# =====================================================================
#  Validation helper
# =====================================================================

@torch.no_grad()
def _validate(model, loader, loss_fn, device, amp_dtype, use_amp) -> float:
    model.eval()
    total = 0.0; n = 0
    for batch in loader:
        batch = _to_device(batch, device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            loss = loss_fn(model, batch)
        bs = _batch_size(batch)
        total += loss.item() * bs; n += bs

    # Average across ranks
    if dist.is_initialized():
        t = torch.tensor([total, n], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        total, n = t[0].item(), max(1.0, t[1].item())
    return total / n


# =====================================================================
#  Small utilities
# =====================================================================

def _to_device(batch, device, non_blocking=True):
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=non_blocking)
    if isinstance(batch, dict):
        return {k: _to_device(v, device, non_blocking) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to_device(v, device, non_blocking) for v in batch)
    return batch


def _batch_size(batch) -> int:
    if torch.is_tensor(batch):
        return batch.shape[0]
    if isinstance(batch, dict):
        for v in batch.values():
            if torch.is_tensor(v):
                return v.shape[0]
    if isinstance(batch, (list, tuple)):
        for v in batch:
            if torch.is_tensor(v):
                return v.shape[0]
    return 1


def _to_plain(cfg):
    try:
        from omegaconf import OmegaConf
        return OmegaConf.to_container(cfg, resolve=True)
    except Exception:
        return dict(cfg) if hasattr(cfg, "__iter__") else cfg


__all__ = ["train_ddp", "make_ddp_loader"]
