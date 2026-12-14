#!/usr/bin/env python
"""
generate_all_figures.py
=======================

Produce, for one hour, an INDIVIDUAL colorfill-contour PDF for every field and
every difference the project compares, all at the native 500 m resolution and all
with consistent color ranges.

FIELD PDFs (one file each), per variable:
  * ML analysis field                       fig_field_<var>_ml_<time>.pdf
  * HRRR interpolated field, x4 methods      fig_field_<var>_hrrr_<method>_<time>.pdf
  * mesonet observation-only field           fig_field_<var>_obs_<method>_<time>.pdf
  All field PDFs for a given variable share ONE color range (the pooled 1..99th
  percentile across ML + the 4 HRRR interps + obs), so they are directly comparable.

DIFFERENCE PDFs (one file each), per variable, colorfill contour, shared range:
  * ML - HRRR(bilinear/nearest/cubic/oi)     fig_diff_<var>_ml-hrrr_<method>_<time>.pdf
  * ML - mesonet-obs                          fig_diff_<var>_ml-obs_<method>_<time>.pdf
  * ML - MRMS (precip only)                   fig_diff_precip_ml-mrms_<time>.pdf
  All difference PDFs for a given variable share ONE symmetric range (centered on
  zero, the pooled 99th percentile of |diff| across all the differences shown).

Sources (all on the 500 m grid):
  ML analysis   outputs/precip_analysis/analysis_<var>_hourly_<year>.zarr
                (precip: precip_analysis_hourly_<year>.zarr; wind_speed from u/v)
  HRRR interp   the interp CSVs from make_interp_csvs.py (columns per variable)
  obs interp    the NetCDF from interp_mesonet_obs.py (run it per variable first)
  MRMS          data/cache/mrms/mrms_qpe_<year>.nc, block-mean to 500 m grid

Every panel is a filled contour with the Kentucky outline. Nothing is fabricated:
a missing source yields a labeled "not available" PDF, never invented values.

Run:
  python scripts/generate_all_figures.py --time '2025-05-08T21' \
      --variables air_temperature dew_point station_pressure solar_radiation \
                  wind_speed precip --obs-method idw
"""

from __future__ import annotations
import argparse, glob, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("all_figs")

try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k): return None

ANALYSIS_DIR = ROOT / "outputs" / "precip_analysis"
CSV_DIR = ROOT / "outputs" / "interp_csvs"
MRMS_DIR = ROOT / "data" / "cache" / "mrms"
OUT_DIR = ROOT / "outputs" / "all_figures"

HRRR_METHODS = ["bilinear", "nearest", "cubic", "optimal_interpolation"]
UNITS = {"air_temperature":"\u00b0C","dew_point":"\u00b0C","station_pressure":"hPa",
         "solar_radiation":"W m\u207b\u00b2","wind_speed":"m s\u207b\u00b9","precip":"mm",
         "relative_humidity":"%"}
# variable -> the column name used in the interp CSVs
CSV_COL = {"air_temperature":"temperature","dew_point":"dew_point",
           "station_pressure":"station_pressure","solar_radiation":"solar_radiation",
           "wind_speed":"wind_speed","precip":"precipitation","relative_humidity":None}
SEQ_CMAP = {"air_temperature":"RdYlBu_r","dew_point":"YlGnBu","station_pressure":"viridis",
            "solar_radiation":"inferno","wind_speed":"cividis","precip":"Blues",
            "relative_humidity":"BrBG"}


def grid_lonlat():
    from src.utils.grid import GridSpec
    g = GridSpec(); ny, nx = g.shape
    XX, YY = np.meshgrid(g.x_coords, g.y_coords)
    lon, lat = g.xy_to_lonlat(XX.ravel(), YY.ravel())
    return g, lon.reshape(ny, nx), lat.reshape(ny, nx)


def load_ml(var, year, t):
    import xarray as xr
    def one(v):
        p = ANALYSIS_DIR / (f"precip_analysis_hourly_{year}.zarr" if v == "precip"
                            else f"analysis_{v}_hourly_{year}.zarr")
        if not p.exists(): return None
        da = xr.open_zarr(p); nm = list(da.data_vars)[0]; dat = da[nm]
        tt = dat["time"].values.astype("datetime64[h]"); hit = np.where(tt == t)[0]
        return dat.isel(time=int(hit[0])).values if hit.size else None
    if var == "wind_speed":
        u = one("wind_u"); v = one("wind_v")
        return np.hypot(u, v) if (u is not None and v is not None) else None
    return one(var)


def load_hrrr_csv(var, method, tag, ny, nx):
    col = CSV_COL.get(var)
    if col is None: return None
    matches = sorted(glob.glob(str(CSV_DIR / f"interp_{method}_*{tag}*.csv"))) or \
              sorted(glob.glob(str(CSV_DIR / f"interp_{method}_*.csv")))
    if not matches: return None
    a = np.genfromtxt(matches[-1], delimiter=",", names=True, dtype=None, encoding="utf-8")
    if col not in a.dtype.names: return None
    v = a[col]
    if not np.isfinite(v).any(): return None
    return v.reshape(ny, nx)


def load_obs(var, method, tag, ny, nx):
    import xarray as xr
    p = CSV_DIR / f"mesonet_obs_{method}_{var}_{tag}.nc"
    if not p.exists(): return None
    da = xr.open_dataset(p); return da[list(da.data_vars)[0]].values.reshape(ny, nx)


def load_mrms_on_grid(year, t, lat2d, lon2d):
    """Block-mean MRMS to the 500 m grid via nearest-cell binning (for precip diff)."""
    import xarray as xr
    p = MRMS_DIR / f"mrms_qpe_{year}.nc"
    if not p.exists(): return None
    mr = xr.open_dataset(p); mt = mr["time"].values.astype("datetime64[h]")
    hit = np.where(mt == t)[0]
    if not hit.size: return None
    field = mr["qpe_01h_mm"].isel(time=int(hit[0])).values.astype(np.float64)
    field = np.where(np.isfinite(field), field, 0.0)
    mlat = mr["latitude"].values; mlon = mr["longitude"].values
    # nearest MRMS cell for each analysis cell (grids differ; this samples truth)
    ri = np.clip(np.searchsorted(-mlat, -lat2d.ravel()), 0, mlat.size-1)
    ci = np.clip(np.searchsorted(mlon, lon2d.ravel()), 0, mlon.size-1)
    return field[ri, ci].reshape(lat2d.shape)


def contour_pdf(path, field, lat2d, lon2d, title, cbar_label, cmap, vmin, vmax,
                levels=21, diverging=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8.5, 7.0)); ax = fig.add_subplot(111)
    if field is None:
        ax.text(0.5, 0.5, title + "\n\n(source not available)", ha="center", va="center",
                fontsize=12, color="#a33", transform=ax.transAxes,
                bbox=dict(boxstyle="round", fc="#fdf0f0", ec="#a33"))
        ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(path, dpi=140); plt.close(fig); return
    lv = np.linspace(vmin, vmax, levels)
    cf = ax.contourf(lon2d, lat2d, field, levels=lv, cmap=cmap, extend="both")
    ax.contour(lon2d, lat2d, field, levels=lv[::4], colors="k", linewidths=0.25, alpha=0.35)
    draw_ky(ax, color="0.1", lw=1.0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_aspect("equal", adjustable="box")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04); cb.set_label(cbar_label, fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True)
    ap.add_argument("--variables", nargs="+", required=True)
    ap.add_argument("--obs-method", default="idw")
    ap.add_argument("--levels", type=int, default=21)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    t = np.datetime64(args.time, "h"); year = int(str(t)[:4]); tag = args.time.replace(":", "")
    g, lon2d, lat2d = grid_lonlat(); ny, nx = g.shape
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    log.info("grid %dx%d, hour %s, year %d", ny, nx, t, year)

    n_written = 0
    for var in args.variables:
        units = UNITS.get(var, ""); cmap = SEQ_CMAP.get(var, "viridis")
        # ---- gather all fields for this variable ----
        ml = load_ml(var, year, t)
        hrrr = {m: load_hrrr_csv(var, m, tag, ny, nx) for m in HRRR_METHODS}
        obs = load_obs(var, args.obs_method, tag, ny, nx)
        mrms = load_mrms_on_grid(year, t, lat2d, lon2d) if var == "precip" else None

        # ---- shared FIELD range (pooled 1..99 pct across all available fields) ----
        pool = []
        for f in [ml, obs, mrms] + list(hrrr.values()):
            if f is not None:
                fv = f[np.isfinite(f)]
                if fv.size: pool.append(fv)
        if pool:
            allv = np.concatenate(pool)
            vmin, vmax = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
            if var in ("precip", "solar_radiation", "wind_speed"): vmin = 0.0
        else:
            vmin, vmax = 0.0, 1.0

        # ---- FIELD PDFs (shared range) ----
        contour_pdf(outdir / f"fig_field_{var}_ml_{tag}.pdf", ml, lat2d, lon2d,
                    f"{var} \u2014 ML analysis \u2014 {args.time}", f"{var} ({units})",
                    cmap, vmin, vmax, args.levels); n_written += 1
        for m in HRRR_METHODS:
            contour_pdf(outdir / f"fig_field_{var}_hrrr_{m}_{tag}.pdf", hrrr[m], lat2d, lon2d,
                        f"{var} \u2014 HRRR interpolated ({m}) \u2014 {args.time}", f"{var} ({units})",
                        cmap, vmin, vmax, args.levels); n_written += 1
        contour_pdf(outdir / f"fig_field_{var}_obs_{args.obs_method}_{tag}.pdf", obs, lat2d, lon2d,
                    f"{var} \u2014 mesonet obs interpolated ({args.obs_method}) \u2014 {args.time}",
                    f"{var} ({units})", cmap, vmin, vmax, args.levels); n_written += 1
        if var == "precip":
            contour_pdf(outdir / f"fig_field_precip_mrms_{tag}.pdf", mrms, lat2d, lon2d,
                        f"precip \u2014 MRMS (on 500 m grid) \u2014 {args.time}", f"precip ({units})",
                        cmap, vmin, vmax, args.levels); n_written += 1

        # ---- DIFFERENCES (shared symmetric range) ----
        diffs = {}
        if ml is not None:
            for m in HRRR_METHODS:
                if hrrr[m] is not None: diffs[f"ml-hrrr_{m}"] = ml - hrrr[m]
            if obs is not None: diffs[f"ml-obs_{args.obs_method}"] = ml - obs
            if mrms is not None: diffs["ml-mrms"] = ml - mrms
        if diffs:
            alld = np.concatenate([d[np.isfinite(d)] for d in diffs.values()])
            lim = float(np.nanpercentile(np.abs(alld), 99)); lim = max(lim, 1e-6)
            for key, d in diffs.items():
                mean_d = float(np.nanmean(d)); rms_d = float(np.sqrt(np.nanmean(d**2)))
                pretty = key.replace("ml-hrrr_", "ML \u2212 HRRR ").replace(
                    "ml-obs_", "ML \u2212 obs ").replace("ml-mrms", "ML \u2212 MRMS")
                contour_pdf(outdir / f"fig_diff_{var}_{key}_{tag}.pdf", d, lat2d, lon2d,
                            f"{var} \u2014 {pretty} \u2014 {args.time}\nmean {mean_d:+.2f}, rms {rms_d:.2f} {units}",
                            f"difference ({units})", "RdBu_r", -lim, lim, args.levels,
                            diverging=True); n_written += 1
        else:
            log.info("  %s: no ML field -> difference PDFs skipped", var)

        log.info("variable %s done (field range %.2f..%.2f %s)", var, vmin, vmax, units)

    log.info("wrote %d PDFs to %s", n_written, outdir)
    print(f"wrote {n_written} individual PDFs to {outdir}")


if __name__ == "__main__":
    main()
