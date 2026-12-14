#!/usr/bin/env python3
"""
make_fig2_v4.py  (Paper B Fig. 2 at print size, 2026-11-30)

v4 = v3 (md5 2dc10c26) with one fix: the PDF now stores its two map layers at
--dpi (600) instead of matplotlib's 100 ppi default for rasterized artists, so
the PDF meets AMS's halftone resolution. Everything else, including the PNG, is
unchanged; the run prints the PNG md5 so it can be compared with the v3 run.

v3 = v2 (md5 8b4184c2) drawn at the 6.5 in width it prints at, so the lettering
prints at 9 pt (8.5 pt tick labels) instead of about 6 pt: degree-labeled ticks
in place of crowded decimal ones, true map aspect, no code-style title line,
600 dpi PNG plus vector PDF. Data handling and printed numbers are unchanged
from v2, so its printout should match the v2 run line for line.

Same input and panel (a) as make_fig2.py (md5 043490e7). Panel (b), as in v2:
  * spread is smoothed with a Gaussian kernel (default 1.5 km) applied to the
    member VARIANCE, then square-rooted, to remove the sampling noise of a
    16-member standard deviation (about 18% per cell) that hid the pattern;
  * single-hue sequential colormap (light = low spread, dark = high spread),
    floor tinted so low values stay distinct from the white page;
  * color range from the 2nd to 98th percentile of the smoothed field, rounded
    to 0.05 deg C, with extend arrows marking the clipped tails;
  * station markers ringed in white so they read on dark and light fill.
It also prints the numbers the caption needs: raw and smoothed spread
percentiles, and mean raw spread binned by distance to the nearest
conditioning station.

Run from the repo root (plot only, no GPU, seconds):
    python scripts/make_fig2_v4.py \
        --npz outputs/reports/field_members_air_temperature_2025-02-07T00.npz \
        --out figures/fig2_mean_spread_v4.pdf
Writes the .pdf and a 600 dpi .png beside it; earlier figures are untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CELL_KM = 0.5
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
}


def die(msg):
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def xy_km(lon, lat, lat0):
    """Local equirectangular projection, adequate across a 128 km tile."""
    return (np.asarray(lon) * 111.32 * np.cos(np.radians(lat0)), np.asarray(lat) * 110.57)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--sites-csv", default="KYmesDATA_2021_2025/KYMN_Fall2025_Sites.csv")
    ap.add_argument("--out", default="figures/fig2_mean_spread_v4.pdf")
    ap.add_argument("--cmap-mean", default="RdYlBu_r")
    ap.add_argument("--trim", type=int, default=4, help="edge cells to trim, as in make_fig2.py")
    ap.add_argument("--smooth-km", type=float, default=1.5, help="Gaussian sigma for the spread panel; 0 = raw")
    ap.add_argument("--spread-range", default="auto", help="'auto' (2nd-98th pct) or 'vmin,vmax' in deg C")
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()

    print("ARGV:", " ".join(sys.argv))
    print("script md5:", hashlib.md5(open(__file__, "rb").read()).hexdigest())

    z = np.load(args.npz, allow_pickle=False)
    members = z["members"].astype(np.float64)
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    var = meta.get("variable", "air_temperature")
    when = meta.get("time", "")
    m = members.shape[0]
    t = args.trim
    if t > 0:
        members = members[:, t:-t, t:-t]
    ny, nx = members.shape[1:]

    try:
        from src.utils.grid import GridSpec
        lon2d, lat2d = GridSpec().lonlat_fields()
    except Exception as ex:  # the parked Paper C grid.py patch would surface here
        die(f"GridSpec() failed ({ex}); run with the Kentucky grid active, as make_fig2.py does")
    if "r0" in z and "c0" in z:
        r0, c0 = int(z["r0"]) + t, int(z["c0"]) + t
        lon2d, lat2d = lon2d[r0:r0 + ny, c0:c0 + nx], lat2d[r0:r0 + ny, c0:c0 + nx]
    elif lon2d.shape == (ny + 2 * t, nx + 2 * t):
        lon2d, lat2d = lon2d[t:t + ny, t:t + nx], lat2d[t:t + ny, t:t + nx]
    if lon2d.shape != (ny, nx):
        die(f"grid slice {lon2d.shape} does not match the member fields {(ny, nx)}")

    mean = np.nanmean(members, axis=0)
    var_ = np.nanvar(members, axis=0, ddof=1)
    spread_raw = np.sqrt(var_)
    ok = np.isfinite(var_)
    if args.smooth_km > 0:
        sig = args.smooth_km / CELL_KM
        num = ndimage.gaussian_filter(np.where(ok, var_, 0.0), sig)
        den = ndimage.gaussian_filter(ok.astype(float), sig)
        spread = np.sqrt(num / np.maximum(den, 1e-12))
        spread[~ok] = np.nan
    else:
        spread = spread_raw

    if args.spread_range == "auto":
        lo, hi = np.nanpercentile(spread, [2, 98])
        vmin, vmax = np.floor(lo * 20) / 20, np.ceil(hi * 20) / 20
    else:
        vmin, vmax = (float(v) for v in args.spread_range.split(","))

    sites = pd.read_csv(args.sites_csv)
    latc = [c for c in sites.columns if "lat" in c.lower()][0]
    lonc = [c for c in sites.columns if "lon" in c.lower()][0]
    slon, slat = sites[lonc].to_numpy(float), sites[latc].to_numpy(float)

    # caption numbers: which stations sit inside the tile, and spread against distance to them
    lat0 = float(np.nanmean(lat2d))
    gx, gy = xy_km(lon2d.ravel(), lat2d.ravel(), lat0)
    sx, sy = xy_km(slon, slat, lat0)
    d_site_to_cell, _ = cKDTree(np.c_[gx, gy]).query(np.c_[sx, sy])
    inside = d_site_to_cell < CELL_KM
    if inside.sum() == 0:
        die("no station falls inside the tile; check the sites CSV and grid slice")
    d_cell, _ = cKDTree(np.c_[sx[inside], sy[inside]]).query(np.c_[gx, gy])
    d_cell = d_cell.reshape(ny, nx)
    p = lambda a: np.nanpercentile(a, [5, 50, 95])
    print(f"\n{var} {when}: {m} members, tile {ny} x {nx} cells after trimming {t}, "
          f"{int(inside.sum())} conditioning stations inside the tile")
    print("raw spread      5/50/95 pct: %.3f / %.3f / %.3f deg C" % tuple(p(spread_raw)))
    print("smoothed spread 5/50/95 pct: %.3f / %.3f / %.3f deg C  (sigma %.1f km)"
          % (*p(spread), args.smooth_km))
    print("color range: %.2f to %.2f deg C" % (vmin, vmax))
    print("mean RAW spread by distance to the nearest conditioning station:")
    for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 1e9)):
        k = (d_cell >= a) & (d_cell < b) & ok
        if k.any():
            lab = f"{a}-{b} km" if b < 1e9 else f">= {a} km"
            print(f"  {lab:>10}: {np.sqrt(np.nanmean(var_[k])):.3f} deg C  ({int(k.sum())} cells)")

    base = plt.get_cmap("Purples")
    cmap_spread = LinearSegmentedColormap.from_list("Purples_tinted", base(np.linspace(0.18, 1.0, 256)))

    plt.rcParams.update(STYLE)
    lon_ticks = [v for v in np.arange(-90.0, -80.0, 0.4) if np.nanmin(lon2d) < v < np.nanmax(lon2d)]
    lat_ticks = [v for v in np.arange(35.0, 40.0, 0.4) if np.nanmin(lat2d) < v < np.nanmax(lat2d)]
    fmt_lon = FuncFormatter(lambda v, _: f"{abs(v):.1f}°W")
    fmt_lat = FuncFormatter(lambda v, _: f"{v:.1f}°N")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85), layout="constrained")
    panels = (
        (axes[0], mean, args.cmap_mean, None, None, "(a) Predictive mean", "neither"),
        (axes[1], spread, cmap_spread, vmin, vmax,
         "(b) Spread" + (f" ({args.smooth_km:g} km smoothing)" if args.smooth_km > 0 else ""), "both"),
    )
    for ax, fld, cmap, lo_, hi_, title, ext in panels:
        pm = ax.pcolormesh(lon2d, lat2d, fld, cmap=cmap, vmin=lo_, vmax=hi_, shading="auto", rasterized=True)
        cb = fig.colorbar(pm, ax=ax, shrink=0.92, pad=0.02, aspect=22, extend=ext)
        cb.set_label("°C")
        cb.ax.tick_params(labelsize=8.5, width=0.8)
        ax.scatter(slon, slat, s=9, c="k", edgecolors="white", linewidths=0.45, zorder=3)
        ax.set_xlim(np.nanmin(lon2d), np.nanmax(lon2d))
        ax.set_ylim(np.nanmin(lat2d), np.nanmax(lat2d))
        ax.set_aspect(1.0 / np.cos(np.radians(lat0)))   # equal kilometers on both axes
        ax.xaxis.set_major_locator(FixedLocator(lon_ticks))
        ax.yaxis.set_major_locator(FixedLocator(lat_ticks))
        ax.xaxis.set_major_formatter(fmt_lon)
        ax.yaxis.set_major_formatter(fmt_lat)
        ax.set_title(title, loc="left")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    fig.savefig(out.with_suffix(".png"), dpi=args.dpi)
    w, h = fig.get_size_inches()
    print(f"figure size {w:.2f} x {h:.2f} in, png and pdf map layers at {args.dpi} dpi")
    print("png md5:", hashlib.md5(open(out.with_suffix(".png"), "rb").read()).hexdigest())
    print(f"\nwrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
