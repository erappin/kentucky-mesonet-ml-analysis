#!/usr/bin/env python3
"""Read-only check for Paper B Fig. 2: which stations condition the member.

The figure is drawn 4 cells (2 km) inside the tile the member actually saw, so
stations in that 2 km border condition the member but sit off the plot. This
counts them and recomputes the caption's spread-by-distance numbers with them.
Run from the repo root:  python scripts/check_fig2_count.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.grid import GridSpec

NPZ = "outputs/reports/field_members_air_temperature_2025-02-07T00.npz"
SITES = "KYmesDATA_2021_2025/KYMN_Fall2025_Sites.csv"
TRIM, CELL_KM = 4, 0.5

z = np.load(NPZ, allow_pickle=False)
meta = json.loads(str(z["meta"]))
print("member meta:", meta)
r0, c0 = int(z["r0"]), int(z["c0"])
members = z["members"].astype(float)
ny, nx = members.shape[1:]
lon2d, lat2d = GridSpec().lonlat_fields()
lonF, latF = lon2d[r0:r0 + ny, c0:c0 + nx], lat2d[r0:r0 + ny, c0:c0 + nx]
lonP, latP = lonF[TRIM:-TRIM, TRIM:-TRIM], latF[TRIM:-TRIM, TRIM:-TRIM]

sites = pd.read_csv(SITES)
latc = [c for c in sites.columns if "lat" in c.lower()][0]
lonc = [c for c in sites.columns if "lon" in c.lower()][0]
idc = sites.columns[0]
lat0 = float(np.nanmean(latP))


def xy(lon, lat):
    return (np.asarray(lon) * 111.32 * np.cos(np.radians(lat0)),
            np.asarray(lat) * 110.57)


sx, sy = xy(sites[lonc], sites[latc])


def inside(lo, la):
    gx, gy = xy(lo.ravel(), la.ravel())
    d, _ = cKDTree(np.c_[gx, gy]).query(np.c_[sx, sy])
    return d < CELL_KM


inP, inF = inside(lonP, latP), inside(lonF, latF)
print(f"\nA. stations inside the plotted area:            {int(inP.sum())}")
print(f"B. stations inside the full tile:               {int(inF.sum())}")
print(f"C. stations the member says it conditioned on:  {meta.get('n_stations_in_tile')}")
edge = inF & ~inP
if edge.any():
    print("\nin the 2 km border, off the plot:")
    print(sites.loc[edge, [idc, latc, lonc]].to_string(index=False))

m = members[:, TRIM:-TRIM, TRIM:-TRIM]
var_ = np.nanvar(m, axis=0, ddof=1)
ok = np.isfinite(var_)
gx, gy = xy(lonP.ravel(), latP.ravel())
d_cell = cKDTree(np.c_[sx[inF], sy[inF]]).query(np.c_[gx, gy])[0].reshape(var_.shape)
print("\nwith every full-tile station counted:")
print("median raw spread: %.2f deg C" % np.nanmedian(np.sqrt(var_)))
for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 1e9)):
    k = (d_cell >= a) & (d_cell < b) & ok
    if k.any():
        lab = f"{a}-{b} km" if b < 1e9 else f">= {a} km"
        print(f"  {lab:>9}: rms spread {np.sqrt(np.nanmean(var_[k])):.2f} deg C ({int(k.sum())} cells)")
