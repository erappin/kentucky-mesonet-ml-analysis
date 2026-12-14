#!/usr/bin/env python3
"""
patch_train_unet_goes.py - Part B 5d: add the GOES flags to the Part A U-Net
trainer so both A/B arms launch from the exact production configuration.

Adds to scripts/train_unet_ddp.py:
  * --use-goes / --mask-goes CLI flags
  * goes flags into both TileDatasetConfig constructions
  * goes_zarr plumbed into both TileDataset constructions

Run from the repo root (idempotent-guarded, writes a .bak first):
    python scripts/patch_train_unet_goes.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

TARGET = Path("scripts/train_unet_ddp.py")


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
        '    ap.add_argument("--quantiles", default="",\n',
        '    ap.add_argument("--use-goes", action="store_true",\n'
        '                    help="append GOES channels (swdn_proxy, log-COD, validity) "\n'
        '                         "from covariate_goes.zarr (Part B 5d)")\n'
        '    ap.add_argument("--mask-goes", action="store_true",\n'
        '                    help="zero the GOES channels (A/B baseline arm; keeps the "\n'
        '                         "26-channel architecture identical across arms)")\n'
        '    ap.add_argument("--quantiles", default="",\n',
        "args")

    src = sub(src,
        '    train_cfg = TileDatasetConfig(variable=args.variable, use_hrrr=args.use_hrrr, **common)\n'
        '    HRRR = (ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr") if args.use_hrrr else None\n'
        '    train_ds = TileDataset(train_cfg, grid, CACHE, STATIC, times=train_times,\n'
        '                           split="train", hrrr_zarr=HRRR)\n',
        '    train_cfg = TileDatasetConfig(variable=args.variable, use_hrrr=args.use_hrrr,\n'
        '                                  use_goes=args.use_goes, mask_goes=args.mask_goes,\n'
        '                                  **common)\n'
        '    HRRR = (ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr") if args.use_hrrr else None\n'
        '    GOES = (ROOT / "data" / "cache" / "covariate_goes.zarr") if args.use_goes else None\n'
        '    train_ds = TileDataset(train_cfg, grid, CACHE, STATIC, times=train_times,\n'
        '                           split="train", hrrr_zarr=HRRR, goes_zarr=GOES)\n',
        "train-ds")

    src = sub(src,
        '    val_cfg = TileDatasetConfig(variable=args.variable, tile=args.tile, use_hrrr=args.use_hrrr,\n'
        '                                samples_per_epoch=max(500, args.samples_per_epoch // 8))\n'
        '    val_ds = TileDataset(val_cfg, grid, CACHE, STATIC, times=val_times,\n'
        '                         norm_stats=train_ds.norm, split="val", hrrr_zarr=HRRR)\n',
        '    val_cfg = TileDatasetConfig(variable=args.variable, tile=args.tile, use_hrrr=args.use_hrrr,\n'
        '                                use_goes=args.use_goes, mask_goes=args.mask_goes,\n'
        '                                samples_per_epoch=max(500, args.samples_per_epoch // 8))\n'
        '    val_ds = TileDataset(val_cfg, grid, CACHE, STATIC, times=val_times,\n'
        '                         norm_stats=train_ds.norm, split="val", hrrr_zarr=HRRR,\n'
        '                         goes_zarr=GOES)\n',
        "val-ds")

    TARGET.write_text(src)
    import py_compile
    py_compile.compile(str(TARGET), doraise=True)
    print(f"patched {TARGET} (backup at {TARGET}.bak)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
