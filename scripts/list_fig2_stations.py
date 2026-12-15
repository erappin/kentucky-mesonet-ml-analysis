#!/usr/bin/env python3
"""Read-only: name the exact stations that conditioned the Paper B Fig. 2 member.

Rebuilds the station list the same way predict_diffusion_loo.py did when it
dumped the field (same dataset class, same hour, same tile bounds from the
saved .npz), then redoes the caption's spread-by-distance numbers using only
those stations. No GPU, no model; reads the station cache and the static grid.
Run from the repo root:  python scripts/list_fig2_stations.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig

NPZ = ROOT / "outputs/reports/field_members_air_temperature_2025-02-07T00.npz"
CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
HOUR = "2025-02-07T00"
TRIM = 4

z = np.load(NPZ, allow_pickle=False)
meta = json.loads(str(z["meta"]))
r0, c0, T = int(z["r0"]), int(z["c0"]), int(meta["tile"])
members = z["members"].astype(np.float64)

grid = GridSpec()
y = 2025
times = np.arange(f"{y}-01-01T00", f"{y+1}-01-01T00", np.timedelta64(1, "h"),
                  dtype="datetime64[h]").astype("datetime64[ns]")
cfg = TileDatasetConfig(variable=meta["variable"], tile=T, samples_per_epoch=1)
ds = TileDataset(cfg, grid, CACHE, STATIC, times=times, split="test")

# the same lookup and tile test as dump_field_hour()
t = np.datetime64(HOUR, "h").astype("datetime64[ns]")
keep = ds._by_time.get(np.datetime64(t, "h"))
assert keep, f"no valid observations at {HOUR}"
ny, nx = grid.shape
xs, ys = grid.x_coords, grid.y_coords
r1, c1 = min(r0 + T, ny), min(c0 + T, nx)
x0m, x1m = xs[c0], xs[c1 - 1]
y0m, y1m = ys[r0], ys[r1 - 1]
held_in = [(sid, float(val)) for sid, val in keep
           if x0m <= ds.sta_xy[sid][0] <= x1m and y0m <= ds.sta_xy[sid][1] <= y1m]
reporting = {sid for sid, _ in keep}
px0, px1 = xs[c0 + TRIM], xs[c1 - 1 - TRIM]
py0, py1 = ys[r0 + TRIM], ys[r1 - 1 - TRIM]


def on_plot(sid):
    x, yy = ds.sta_xy[sid]
    return px0 <= x <= px1 and py0 <= yy <= py1


print(f"member meta says {meta['n_stations_in_tile']}; rebuilt list has {len(held_in)}")
print("\nstations that conditioned the member:")
for sid, val in sorted(held_in):
    lo, la = ds.sta_lonlat[sid]
    print(f"  {sid:6s} {la:9.5f} {lo:10.5f}  {val:6.2f} deg C  {'on plot' if on_plot(sid) else 'OFF PLOT (2 km border)'}")
silent = sorted(s for s, (x, yy) in ds.sta_xy.items()
                if x0m <= x <= x1m and y0m <= yy <= y1m and s not in reporting)
print("\nstations inside the tile with no valid temperature at that hour:")
for sid in silent:
    lo, la = ds.sta_lonlat[sid]
    print(f"  {sid:6s} {la:9.5f} {lo:10.5f}  {'on plot' if on_plot(sid) else 'OFF PLOT (2 km border)'}")
if not silent:
    print("  none")

# caption numbers from the plotted cells, distance to the stations that conditioned the member
m = members[:, TRIM:-TRIM, TRIM:-TRIM]
var_ = np.nanvar(m, axis=0, ddof=1)
ok = np.isfinite(var_)
hh, ww = var_.shape
gx, gy = np.meshgrid(xs[c0 + TRIM:c0 + TRIM + ww], ys[r0 + TRIM:r0 + TRIM + hh])
sxy = np.array([ds.sta_xy[s] for s, _ in held_in])
d_km = np.sqrt((gx[..., None] - sxy[:, 0]) ** 2 + (gy[..., None] - sxy[:, 1]) ** 2).min(-1) / 1000.0
print("\ncaption numbers, conditioning stations only:")
print("median raw spread: %.2f deg C" % np.nanmedian(np.sqrt(var_)))
for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 1e9)):
    k = (d_km >= a) & (d_km < b) & ok
    if k.any():
        lab = f"{a}-{b} km" if b < 1e9 else f">= {a} km"
        print(f"  {lab:>9}: rms spread {np.sqrt(np.nanmean(var_[k])):.2f} deg C ({int(k.sum())} cells)")
