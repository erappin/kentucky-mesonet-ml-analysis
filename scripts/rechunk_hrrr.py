#!/usr/bin/env python
"""Rechunk the HRRR covariate Zarr to time=1 chunks for fast per-timestep reads.

The fetch writes chunks of (24, 512, 512) — 24 timesteps stacked per chunk —
so reading a single hour decompresses 24 hours' worth of data. The dataset
only ever reads one timestep at a time, so we rechunk to (1, ny, nx): each
hour is independently compressed and a single-timestep read touches exactly
one chunk per field.

Usage:
    python scripts/rechunk_hrrr.py
    python scripts/rechunk_hrrr.py --src data/cache/hrrr/covariate_hrrr.zarr \
                                   --dst data/cache/hrrr/covariate_hrrr_t1.zarr
"""
import argparse
import os
import shutil
import time

import xarray as xr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/cache/hrrr/covariate_hrrr.zarr")
    ap.add_argument("--dst", default="data/cache/hrrr/covariate_hrrr_t1.zarr")
    args = ap.parse_args()

    t0 = time.time()
    ds = xr.open_zarr(args.src)
    print("source dims :", dict(ds.sizes))
    print("source chunks (t2m):", ds["t2m"].chunks)

    # one timestep per chunk, full spatial extent (each field ~6.4 MB/timestep)
    ds = ds.chunk({"time": 1, "y": -1, "x": -1})

    # Inherited per-variable encoding still carries the OLD chunk shape; if we
    # don't clear it, to_zarr will try to honor (24,512,512) and either error
    # or silently keep the old layout. Clear encoding on every var and coord.
    for v in ds.data_vars:
        ds[v].encoding.clear()
    for c in ds.coords:
        ds[c].encoding.clear()

    if os.path.exists(args.dst):
        print(f"removing existing {args.dst}")
        shutil.rmtree(args.dst)

    ds.to_zarr(args.dst, mode="w")
    print(f"rechunked in {time.time() - t0:.1f}s -> {args.dst}")

    # verify the new chunking and time a single-timestep read
    d2 = xr.open_zarr(args.dst)
    print("new chunks (t2m):", d2["t2m"].chunks)
    t1 = time.time()
    _ = d2["t2m"].isel(time=0).values
    print(f"new full-field t2m read (1 timestep): {(time.time() - t1) * 1000:.1f} ms")

    # sanity: values unchanged
    import numpy as np
    a = ds["t2m"].isel(time=12).values
    b = d2["t2m"].isel(time=12).values
    print(f"values identical: {np.array_equal(np.nan_to_num(a), np.nan_to_num(b))}")


if __name__ == "__main__":
    raise SystemExit(main())
