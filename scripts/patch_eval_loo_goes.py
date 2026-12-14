#!/usr/bin/env python3
"""
patch_eval_loo_goes.py - Part B 5d: teach evaluate_leave_station_out.py to
reconstruct the GOES configuration from the checkpoint, exactly as it already
does for HRRR. Because train_unet_ddp.py saves "config": vars(args), the
goesbase arm (mask_goes=True) and the goes arm (mask_goes=False) each evaluate
under the configuration they were trained with, automatically.

Run from the repo root (idempotent-guarded, writes a .bak first):
    python scripts/patch_eval_loo_goes.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

TARGET = Path("scripts/evaluate_leave_station_out.py")


def sub(src: str, old: str, new: str, tag: str) -> str:
    n = src.count(old)
    assert n == 1, f"[{tag}] anchor found {n} times (expected 1); the server " \
                   f"file differs from the patched baseline -- do not force."
    return src.replace(old, new)


def main() -> int:
    src = TARGET.read_text()
    if "use_goes" in src:
        print("already patched (use_goes present); nothing to do")
        return 0
    shutil.copy2(TARGET, TARGET.with_suffix(".py.bak"))

    src = sub(src,
        '    cfg = TileDatasetConfig(variable=args.variable, tile=args.tile, samples_per_epoch=1,\n'
        '                            use_hrrr=ck["config"].get("use_hrrr", False))\n'
        '    HRRR = (ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr") \\\n'
        '        if cfg.use_hrrr else None\n'
        '    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times,\n'
        '                     norm_stats=ck["norm"], split="val", hrrr_zarr=HRRR)\n',
        '    cfg = TileDatasetConfig(variable=args.variable, tile=args.tile, samples_per_epoch=1,\n'
        '                            use_hrrr=ck["config"].get("use_hrrr", False),\n'
        '                            use_goes=ck["config"].get("use_goes", False),\n'
        '                            mask_goes=ck["config"].get("mask_goes", False))\n'
        '    HRRR = (ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr") \\\n'
        '        if cfg.use_hrrr else None\n'
        '    GOES = (ROOT / "data" / "cache" / "covariate_goes.zarr") \\\n'
        '        if cfg.use_goes else None\n'
        '    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times,\n'
        '                     norm_stats=ck["norm"], split="val", hrrr_zarr=HRRR,\n'
        '                     goes_zarr=GOES)\n',
        "eval-cfg")

    TARGET.write_text(src)
    import py_compile
    py_compile.compile(str(TARGET), doraise=True)
    print(f"patched {TARGET} (backup at {TARGET}.bak); arms now evaluate under "
          f"their own trained GOES configuration")
    return 0


if __name__ == "__main__":
    sys.exit(main())
