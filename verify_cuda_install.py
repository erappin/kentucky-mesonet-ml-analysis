#!/usr/bin/env python
"""
verify_cuda_install.py
======================

End-to-end sanity check after running ``setup_environment_linux.sh``.
Verifies that the conda env is healthy, that both A6000s are visible
and BF16-capable, that NCCL works, that the project's public API
imports cleanly under the new CUDA modules, and that a tiny synthetic
training step runs to completion on both GPUs.

Exit codes:
    0 — everything OK, safe to start a real training run
    1 — a hard failure (no CUDA, NCCL broken, import error)
    2 — a soft warning (e.g. one GPU only, TF32 disabled)

Run from the project root:
    python verify_cuda_install.py
"""

from __future__ import annotations

import os
import sys
import traceback

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
WARN = "\033[33mWARN\033[0m"


# Module-level worker so mp.spawn (which re-imports this file) can pickle/find it.
def _nccl_worker(rank, world, q):
    try:
        import torch
        import torch.distributed as dist
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29501")
        dist.init_process_group("nccl", rank=rank, world_size=world)
        t = torch.ones(1, device=f"cuda:{rank}") * (rank + 1)
        dist.all_reduce(t)
        dist.destroy_process_group()
        if rank == 0:
            q.put(int(t.item()))
    except Exception as e:
        if rank == 0:
            q.put(f"err:{e}")


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    def check(label: str, ok: bool, detail: str = "", warning_only: bool = False) -> None:
        tag = (WARN if warning_only and not ok else (PASS if ok else FAIL))
        print(f"  [{tag}] {label}  {detail}")
        if not ok:
            (warnings if warning_only else errors).append(label)

    # -----------------------------------------------------------------
    # 1. Core CUDA visibility
    # -----------------------------------------------------------------
    print("\n[1] CUDA visibility")
    try:
        import torch
        check("torch import",       True,  f"torch=={torch.__version__}")
        check("torch.cuda built",   torch.version.cuda is not None,
              f"cuda={torch.version.cuda}")
        check("torch.cuda available", torch.cuda.is_available())
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        check("device count >= 1",  n >= 1,    f"{n} device(s)")
        check("device count == 2",  n == 2,    f"{n} device(s)", warning_only=True)
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            check(f"GPU {i} is A6000",  "A6000" in p.name, p.name, warning_only=True)
            check(f"GPU {i} sm_86",     p.major == 8 and p.minor == 6,
                  f"sm_{p.major}{p.minor}")
            check(f"GPU {i} >= 40 GB",  p.total_memory / 1024**3 >= 40,
                  f"{p.total_memory/1024**3:.1f} GB")
        check("BF16 supported", torch.cuda.is_bf16_supported() if n else False)
    except Exception:
        errors.append("torch import failed")
        traceback.print_exc()

    # -----------------------------------------------------------------
    # 2. NCCL
    # -----------------------------------------------------------------
    print("\n[2] NCCL")
    try:
        import torch
        if torch.cuda.is_available():
            v = torch.cuda.nccl.version()
            check("NCCL version", v is not None, str(v))
        else:
            check("NCCL test", False, "no CUDA")
    except Exception:
        errors.append("NCCL probe")
        traceback.print_exc()

    # -----------------------------------------------------------------
    # 3. Project imports (CUDA-side)
    # -----------------------------------------------------------------
    print("\n[3] Project imports")
    public_api = [
        "src.utils.cuda_utils",
        "src.models.diffusion_cuda",
        "src.training.trainer_ddp",
        "src.training.tasks",
        "src.inference.interpolate_ddp",
    ]
    for mod in public_api:
        try:
            __import__(mod)
            check(f"import {mod}", True)
        except Exception as e:
            check(f"import {mod}", False, str(e))

    # -----------------------------------------------------------------
    # 4. Tiny synthetic training step
    # -----------------------------------------------------------------
    print("\n[4] Synthetic training step on each GPU")
    try:
        import torch
        import torch.nn as nn
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                d = torch.device(f"cuda:{i}")
                net = nn.Sequential(
                    nn.Conv2d(8, 32, 3, padding=1), nn.SiLU(),
                    nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                    nn.Conv2d(32, 1, 1),
                ).to(d)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
                x = torch.randn(4, 8, 64, 64, device=d)
                y = torch.randn(4, 1, 64, 64, device=d)
                for _ in range(3):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = nn.functional.mse_loss(net(x), y)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                check(f"GPU {i} bf16 train step", True, f"final loss={loss.item():.4f}")
        else:
            check("synthetic training step", False, "no CUDA")
    except Exception:
        errors.append("synthetic training step")
        traceback.print_exc()

    # -----------------------------------------------------------------
    # 5. NCCL all-reduce smoke test (only if 2+ GPUs)
    # -----------------------------------------------------------------
    print("\n[5] Two-GPU NCCL all-reduce smoke test")
    try:
        import torch
        if torch.cuda.device_count() >= 2:
            import torch.multiprocessing as mp
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            mp.spawn(_nccl_worker, args=(2, q), nprocs=2, join=True, daemon=False)
            result = q.get(timeout=60) if not q.empty() else None
            check("NCCL all_reduce", result == 3, f"got {result}")
        else:
            check("NCCL all_reduce (skipped)", True, "only one GPU", warning_only=True)
    except Exception:
        errors.append("NCCL smoke test")
        traceback.print_exc()

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    if errors:
        print(f"\033[31mFAILED:\033[0m {len(errors)} hard error(s)")
        for e in errors: print(f"  - {e}")
        return 1
    if warnings:
        print(f"\033[33mPASSED WITH WARNINGS:\033[0m {len(warnings)} item(s)")
        for w in warnings: print(f"  - {w}")
        return 2
    print("\033[32mAll checks passed.\033[0m Safe to start training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
