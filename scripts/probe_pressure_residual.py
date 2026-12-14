#!/usr/bin/env python
"""Sanity-check the station_pressure HRRR residual channel.

Question: is the Pa->hPa fix actually producing a sane residual, or is the
matching-field tile still on the wrong scale (which would inject noise and
explain why HRRR made pressure WORSE in JJA/SON)?

Builds one pressure tile with the CURRENT dataset code and inspects:
  - the raw HRRR sp values (should be ~101000 Pa)
  - the matching-field tile AFTER conversion+normalize (should be O(1), same
    z-scored scale as the station IDW channel)
  - the residual channel itself (idw_residual_hrrr): should be small and
    centered near 0, NOT thousands.

Also checks the checkpoint timestamp vs the file mtime of tile_dataset.py as a
weak proxy for "was the model trained after the fix landed."

Usage:  python scripts/probe_pressure_residual.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
HRRR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
CKPT = ROOT / "checkpoints" / "unet_station_pressure_pathB_hrrr.pt"
TDS = ROOT / "src" / "data" / "tile_dataset.py"


def main():
    # 1) is the fix even present in the source?
    src = TDS.read_text()
    has_fix = "phys = phys / 100.0" in src
    print(f"[1] tile_dataset.py has 'sp /= 100' fix: {has_fix}")

    # 2) weak proxy: was the checkpoint written after the source was last edited?
    if CKPT.exists():
        ck_m = CKPT.stat().st_mtime
        td_m = TDS.stat().st_mtime
        print(f"[2] checkpoint mtime {'AFTER' if ck_m > td_m else 'BEFORE'} "
              f"tile_dataset.py mtime "
              f"(ckpt={ck_m:.0f}, src={td_m:.0f}) "
              f"-> {'trained with current code' if ck_m > td_m else 'MAY predate the fix; RETRAIN'}")
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        print(f"    checkpoint config use_hrrr={ck['config'].get('use_hrrr')}, "
              f"in_channels={ck['in_channels']}, norm={ck['norm']}")
    else:
        print(f"[2] checkpoint {CKPT} not found.")

    # 3) build ONE pressure tile with current code and inspect the residual
    grid = GridSpec()
    times = np.arange("2024-07-15", "2024-07-16", np.timedelta64(1, "h"),
                      dtype="datetime64[h]").astype("datetime64[ns]")
    cfg = TileDatasetConfig(variable="station_pressure", tile=256,
                            samples_per_epoch=4, use_hrrr=True)
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times,
                     split="val", hrrr_zarr=HRRR)
    print(f"\n[3] pressure norm stats: {ds.norm}")

    # raw HRRR sp for a usable timestep (inspect units directly)
    t0 = ds._usable_times[0]
    import zarr
    g = zarr.open(str(HRRR), mode="r")
    ti = ds._hrrr_tset[np.datetime64(t0, "ns")]
    sp_raw = np.asarray(g["sp"][ti])
    print(f"    raw HRRR sp[{ti}]: min={np.nanmin(sp_raw):.0f} "
          f"max={np.nanmax(sp_raw):.0f} mean={np.nanmean(sp_raw):.0f}  "
          f"(expect Pa ~70000-103000)")

    # pull a sample and isolate the residual channel (last channel, index 22)
    s = ds[0]
    x = s["x"].numpy() if hasattr(s["x"], "numpy") else np.asarray(s["x"])
    resid = x[-1]  # idw_residual_hrrr is the final channel
    print(f"    residual channel (idx {x.shape[0]-1}): "
          f"min={resid.min():.3f} max={resid.max():.3f} "
          f"mean={resid.mean():.3f} std={resid.std():.3f}")
    ok = abs(resid.mean()) < 3 and resid.std() < 5
    print(f"    -> residual is {'SANE (O(1), fix working)' if ok else 'SUSPECT (too large; fix NOT effective)'}")

    # also show the matching-field HRRR channel (sp converted+normalized).
    # in the 23-ch layout the 9 raw HRRR fields are channels 13..21; sp is the
    # 3rd HRRR field (t2m,d2m,sp,...) so channel 15.
    spc = x[15]
    print(f"    HRRR sp channel (idx 15, post convert+norm): "
          f"min={spc.min():.3f} max={spc.max():.3f} mean={spc.mean():.3f} "
          f"(expect O(1) z-scored, NOT ~1000)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
