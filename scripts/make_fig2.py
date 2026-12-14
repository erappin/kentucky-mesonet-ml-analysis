#!/usr/bin/env python3
"""
make_fig2.py - Part B Fig. 2: example-hour predictive mean and spread maps
with station overlay, from a dumped member-field npz.

Input npz schema (written by the field-dump mode of the member predictor):
    members : float32 (m, ny, nx)   sampled fields, physical units
    meta    : str (json)            {"variable", "time", "n_members"}
Plots panel (a) ensemble mean, panel (b) ensemble spread (std), Kentucky
masked if mask provided, stations overlaid from the sites CSV.

Run from the repo root:
    python scripts/make_fig2.py --npz outputs/reports/field_members_T_20250207T00.npz \
        --sites-csv KYmesDATA_2021_2025/KYMN_Fall2025_Sites.csv \
        --out figures/fig2_mean_spread.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--sites-csv", default="KYmesDATA_2021_2025/KYMN_Fall2025_Sites.csv")
    ap.add_argument("--out", default="figures/fig2_mean_spread.pdf")
    ap.add_argument("--cmap-mean", default="RdYlBu_r")
    ap.add_argument("--cmap-spread", default="viridis")
    ap.add_argument("--trim", type=int, default=4,
                    help="edge cells to trim (tile-boundary conditioning artifact)")
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=False)
    members = z["members"]
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    var = meta.get("variable", "air_temperature")
    when = meta.get("time", "")
    if args.trim > 0:
        members = members[:, args.trim:-args.trim, args.trim:-args.trim]
    mean = np.nanmean(members, axis=0)
    spread = np.nanstd(members, axis=0, ddof=1)
    m = members.shape[0]

    from src.utils.grid import GridSpec
    grid = GridSpec()
    lon2d, lat2d = grid.lonlat_fields()
    # tile dumps carry their grid origin; slice coordinates to the tile
    if "r0" in z:
        r0, c0 = int(z["r0"]) + args.trim, int(z["c0"]) + args.trim
        H, W = mean.shape
        lon2d = lon2d[r0:r0 + H, c0:c0 + W]
        lat2d = lat2d[r0:r0 + H, c0:c0 + W]

    sites = pd.read_csv(args.sites_csv)
    latc = [c for c in sites.columns if "lat" in c.lower()][0]
    lonc = [c for c in sites.columns if "lon" in c.lower()][0]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for ax, fld, cmap, lab, unit in (
            (axes[0], mean, args.cmap_mean, f"(a) Predictive mean ({m} members)", "deg C"),
            (axes[1], spread, args.cmap_spread, "(b) Predictive spread (std)", "deg C")):
        pc = ax.pcolormesh(lon2d, lat2d, fld, cmap=cmap, shading="auto")
        inb = ((sites[lonc] >= lon2d.min()) & (sites[lonc] <= lon2d.max())
               & (sites[latc] >= lat2d.min()) & (sites[latc] <= lat2d.max()))
        ax.scatter(sites.loc[inb, lonc], sites.loc[inb, latc], s=9, c="k",
                   marker="o", linewidths=0, alpha=0.9)
        ax.set_xlim(lon2d.min(), lon2d.max()); ax.set_ylim(lat2d.min(), lat2d.max())
        ax.set_title(lab, fontsize=10, loc="left")
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        cb = fig.colorbar(pc, ax=ax, shrink=0.9, pad=0.02)
        cb.set_label(unit, fontsize=8)
    fig.suptitle(f"{var} {when}", fontsize=10, y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=250, bbox_inches="tight")
    print(f"wrote {args.out} (+ .png) | members={m} var={var} time={when}")


if __name__ == "__main__":
    main()
