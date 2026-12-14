#!/usr/bin/env python
"""
render_ky_maps.py
=================

Re-render the aggregate difference maps CLIPPED AND RESCALED TO KENTUCKY, from the
per-cell arrays that manuscript_figures.py archived under
outputs/manuscript_figures/arrays/. No re-aggregation: this reads the saved arrays
and redraws, so it runs in seconds.

Why this exists: the aggregate maps are rendered over the full analysis crop, which
is a rectangular window on a rotated Lambert grid and is ~2/3 outside Kentucky. The
observation interpolators extrapolate over that buffer, so the saturated color in
the out-of-state corners is extrapolation, not skill. A reader's eye goes straight
to it, which visually contradicts the Kentucky-masked numbers in the text. This
renderer:

  * blanks every cell outside the Kentucky boundary (NaN, shown transparent),
  * sets the color limits from WITHIN-Kentucky values only (default 2nd/98th pct),
  * zooms the axes to the Kentucky bounding box,
  * annotates the title with the Kentucky-domain statistic only.

The result shows the within-state structure at full contrast, which is what the
gridded figures in the manuscript need. If a variable's in-state field turns out
flat once the buffer is gone, that is itself the answer (the map adds nothing over
Table 4 and can be dropped).

Inputs, per (variable, method, year, stride), all float32, written by the year mode:
  arrays/aggmean_{var}_{method}_{year}_s{stride}.npy      (ML - baseline, time mean)
  arrays/aggspread_{var}_{method}_{year}_s{stride}.npy    (temporal std)
  arrays/aggrmse_{var}_{method}_{year}_s{stride}.npy      (sqrt(mean^2+spread^2))
  arrays/lat2d_{year}_s{stride}.npy, lon2d_{year}_s{stride}.npy
  arrays/kymask_{year}_s{stride}.npy   (bool; if absent, rebuilt from ky_outline)

Run:
  # one map
  python scripts/render_ky_maps.py --year 2025 --stride 1 \
      --variables station_pressure --methods hrrr --stat aggmean

  # everything present, all three stats
  python scripts/render_ky_maps.py --year 2025 --stride 1

  # a manuscript pair on a shared symmetric scale (see --shared-scale)
  python scripts/render_ky_maps.py --year 2025 --stride 1 \
      --variables station_pressure --methods hrrr kriging --stat aggmean --shared-scale
"""

from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("render_ky")

ARRDIR = ROOT / "outputs" / "manuscript_figures" / "arrays"
OUTDIR = ROOT / "outputs" / "manuscript_figures" / "ky_clipped"

try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k): return None

UNITS = {"air_temperature": "\u00b0C", "dew_point": "\u00b0C", "station_pressure": "hPa",
         "solar_radiation": "W m\u207b\u00b2", "wind_u": "m s\u207b\u00b9", "wind_v": "m s\u207b\u00b9",
         "precip": "mm"}
LABEL = {"hrrr": "HRRR at native resolution",
         "idw": "Inverse-distance weighting of observations",
         "linear": "Linear (Delaunay) interpolation of observations",
         "linear_rbf": "Linear-kernel RBF of observations",
         "tps_rbf": "Thin-plate-spline RBF of observations",
         "kriging": "Ordinary kriging of observations"}
SHORT = {"hrrr": "HRRR", "idw": "IDW", "linear": "linear", "linear_rbf": "linear-RBF",
         "tps_rbf": "TPS-RBF", "kriging": "kriging"}
FAMILY = {"hrrr": "HRRR"}; FAMILY.update({m: "obs" for m in
          ["idw", "linear", "linear_rbf", "tps_rbf", "kriging"]})
# stat -> (colormap, is_diverging, is_signed)
STATCFG = {"aggmean": ("RdBu_r", True, True),
           "aggspread": ("viridis", False, False),
           "aggrmse": ("magma", False, False)}
STATLABEL = {"aggmean": "time-mean", "aggspread": "temporal spread", "aggrmse": "RMSE"}

KY_LAT_MIN, KY_LAT_MAX = 36.497, 39.147
KY_LON_MIN, KY_LON_MAX = -89.571, -81.965


def _rebuild_mask(lat2d, lon2d):
    """Fallback if kymask_*.npy is absent: recover the polygon from ky_outline."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MPath
    fig = plt.figure(); ax = fig.add_subplot(111)
    try:
        draw_ky(ax)
    except Exception:
        plt.close(fig); return None
    polys = []
    for ln in ax.get_lines():
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if x.size >= 3: polys.append(np.column_stack([x, y]))
    for coll in list(ax.collections):
        try:
            for p in coll.get_paths():
                v = np.asarray(p.vertices, float)
                if v.shape[0] >= 3: polys.append(v)
        except Exception: pass
    plt.close(fig)
    if not polys: return None
    pts = np.column_stack([lon2d.ravel(), lat2d.ravel()])
    inside = np.zeros(pts.shape[0], bool)
    for poly in polys:
        try: inside |= MPath(poly).contains_points(pts)
        except Exception: pass
    m = inside.reshape(lat2d.shape)
    return m if m.any() else None


def load_geometry(year, stride):
    tag = f"{year}_s{stride}"
    lat = np.load(ARRDIR / f"lat2d_{tag}.npy")
    lon = np.load(ARRDIR / f"lon2d_{tag}.npy")
    mp = ARRDIR / f"kymask_{tag}.npy"
    if mp.exists():
        mask = np.load(mp)
    else:
        log.warning("kymask_%s.npy absent; rebuilding from ky_outline", tag)
        mask = _rebuild_mask(lat, lon)
        if mask is None:
            raise SystemExit("no KY mask available and could not rebuild it")
    return lat, lon, mask


def clim_from_mask(field, mask, stat, lo=2.0, hi=98.0):
    vals = field[mask]; vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (-1.0, 1.0)
    _, _, signed = STATCFG[stat]
    if signed:
        m = float(np.nanpercentile(np.abs(vals), hi))
        m = max(m, 1e-6)
        return (-m, m)
    v0 = float(np.nanpercentile(vals, lo)); v1 = float(np.nanpercentile(vals, hi))
    if not np.isfinite(v0) or not np.isfinite(v1) or v1 <= v0:
        c = v0 if np.isfinite(v0) else 0.0
        pad = max(abs(c) * 1e-3, 1e-6); v0, v1 = c - pad, c + pad
    if stat == "aggrmse":
        v0 = 0.0
    return (v0, v1)


def render(field, lat2d, lon2d, mask, title, cbar, cmap, vmin, vmax, path, levels=21):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    masked = np.where(mask, field, np.nan)
    fig = plt.figure(figsize=(9.0, 7.2)); ax = fig.add_subplot(111)
    if not np.isfinite(masked).any():
        ax.text(0.5, 0.5, title + "\n\n(no in-state data)", ha="center", va="center",
                transform=ax.transAxes); ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(path, dpi=140); plt.close(fig); return
    if vmax <= vmin:
        vmax = vmin + 1e-6
    lv = np.linspace(vmin, vmax, levels)
    cf = ax.contourf(lon2d, lat2d, masked, levels=lv, cmap=cmap, extend="both")
    draw_ky(ax, color="0.1", lw=1.1)
    ax.set_xlim(KY_LON_MIN - 0.1, KY_LON_MAX + 0.1)
    ax.set_ylim(KY_LAT_MIN - 0.1, KY_LAT_MAX + 0.1)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("longitude (\u00b0)"); ax.set_ylabel("latitude (\u00b0)")
    ax.set_aspect("equal", adjustable="box")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04); cb.set_label(cbar, fontsize=10)
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--variables", nargs="+", default=None,
                    help="default: every variable found in arrays/")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="default: every method found for each variable")
    ap.add_argument("--stat", nargs="+", default=["aggmean", "aggspread", "aggrmse"],
                    choices=["aggmean", "aggspread", "aggrmse"])
    ap.add_argument("--pct", type=float, nargs=2, default=[2.0, 98.0],
                    help="in-state percentiles for color limits (low high)")
    ap.add_argument("--shared-scale", action="store_true",
                    help="use one symmetric scale across all requested (var,method) for a stat, "
                         "so panels in a manuscript figure are directly comparable")
    ap.add_argument("--clim", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"),
                    help="force these exact color limits on every panel. Use this to make a "
                         "cross-year pair (rendered in two separate --year runs) share one scale, "
                         "e.g. the Fig 7 stability figure: pass the same --clim to both years.")
    ap.add_argument("--levels", type=int, default=21)
    ap.add_argument("--out", default=str(OUTDIR))
    args = ap.parse_args()

    tag = f"{args.year}_s{args.stride}"
    if not ARRDIR.exists():
        raise SystemExit(f"no arrays dir at {ARRDIR}; run the year aggregate first")
    lat2d, lon2d, mask = load_geometry(args.year, args.stride)
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    log.info("KY mask: %d of %d cells (%.1f%%)", int(mask.sum()), mask.size,
             100.0 * mask.sum() / mask.size)

    # discover what exists
    def discover(stat):
        found = {}
        for p in ARRDIR.glob(f"{stat}_*_{tag}.npy"):
            stem = p.name[len(stat) + 1: -len(f"_{tag}.npy")]
            # stem is  {var}_{method}; method is the trailing known token
            for m in ["linear_rbf", "tps_rbf", "hrrr", "idw", "linear", "kriging"]:
                if stem.endswith("_" + m):
                    found.setdefault(stem[: -(len(m) + 1)], []).append(m); break
        return found

    for stat in args.stat:
        cmap, diverging, signed = STATCFG[stat]
        avail = discover(stat)
        if not avail:
            log.warning("no %s arrays found for %s", stat, tag); continue
        variables = args.variables or sorted(avail)
        # optional shared symmetric scale across the whole request for this stat
        shared = None
        if args.shared_scale:
            allv = []
            for var in variables:
                for m in (args.methods or avail.get(var, [])):
                    fp = ARRDIR / f"{stat}_{var}_{m}_{tag}.npy"
                    if fp.exists():
                        f = np.load(fp); allv.append(f[mask][np.isfinite(f[mask])])
            if allv:
                cat = np.concatenate(allv)
                if signed:
                    mm = max(float(np.nanpercentile(np.abs(cat), args.pct[1])), 1e-6)
                    shared = (-mm, mm)
                else:
                    lo = 0.0 if stat == "aggrmse" else float(np.nanpercentile(cat, args.pct[0]))
                    shared = (lo, max(float(np.nanpercentile(cat, args.pct[1])), lo + 1e-6))

        for var in variables:
            methods = args.methods or avail.get(var, [])
            units = UNITS.get(var, "")
            for m in methods:
                fp = ARRDIR / f"{stat}_{var}_{m}_{tag}.npy"
                if not fp.exists():
                    log.warning("missing %s", fp.name); continue
                field = np.load(fp).astype(np.float64)
                if args.clim is not None:
                    vmin, vmax = args.clim[0], args.clim[1]
                else:
                    vmin, vmax = shared if shared else clim_from_mask(field, mask, stat,
                                                                      args.pct[0], args.pct[1])
                kyval = float(np.nanmean(field[mask]))
                fam = FAMILY.get(m, "?")
                title = (f"{var}  -  {STATLABEL[stat]} (ML minus {LABEL[m]})  [{fam}]\n"
                         f"{args.year}, Kentucky domain   "
                         f"{'mean ' if stat=='aggmean' else ''}{kyval:+.2f} {units}")
                cbar = (f"{'mean' if stat=='aggmean' else STATLABEL[stat]}"
                        f"(ML - {SHORT[m]}) ({units})")
                out = outdir / f"kyclip_{stat}_{var}_ML-minus-{m}_{tag}.pdf"
                render(field, lat2d, lon2d, mask, title, cbar, cmap, vmin, vmax, out, args.levels)
                log.info("  %s  KY %s %+.3f %s -> %s", var, stat, kyval, units, out.name)

    log.info("done -> %s", outdir)
    print("wrote KY-clipped maps to", outdir)


if __name__ == "__main__":
    main()
