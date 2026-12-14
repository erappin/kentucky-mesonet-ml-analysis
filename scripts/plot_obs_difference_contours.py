#!/usr/bin/env python
"""
plot_obs_difference_contours.py
===============================

Colorfilled CONTOUR difference fields: the ML analysis MINUS the interpolated
mesonet observations, for one hour. This shows, as smooth filled contours, where
and by how much the ML analysis departs from a purely station-based interpolation
of the same observations \u2014 i.e. what the framework adds beyond interpolating the
stations alone (HRRR covariate, terrain, land cover).

Inputs (per variable):
  * ML analysis field: outputs/precip_analysis/analysis_<var>_hourly_<year>.zarr
    (precip: precip_analysis_hourly_<year>.zarr). wind_speed is built from the
    wind_u/wind_v analyses via hypot, matching the CSV pipeline.
  * interpolated-observation field: the NetCDF written by interp_mesonet_obs.py
    (outputs/interp_csvs/mesonet_obs_<method>_<var>_<time>.nc)

Both are on the identical 500 m grid, so the difference is cell-by-cell. The
result is drawn with contourf, the Kentucky outline, and the station locations
overlaid as small markers so the reader can see where the observations constrain
the field.

Run (after interp_mesonet_obs.py has produced the obs field for the variable):
  python scripts/plot_obs_difference_contours.py --time '2025-05-08T21' \
      --variables air_temperature dew_point station_pressure --method idw
"""

from __future__ import annotations
import argparse, glob, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("obs_diff")

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k): return None

ANALYSIS_DIR = ROOT / "outputs" / "precip_analysis"
OBS_DIR = ROOT / "outputs" / "interp_csvs"
OUT_DIR = ROOT / "outputs" / "interp_figs"

UNITS = {"air_temperature":"\u00b0C","dew_point":"\u00b0C","station_pressure":"hPa",
         "solar_radiation":"W m\u207b\u00b2","wind_speed":"m s\u207b\u00b9","precip":"mm",
         "relative_humidity":"%","wind_u":"m s\u207b\u00b9","wind_v":"m s\u207b\u00b9"}


def load_analysis(var, year, t):
    import xarray as xr
    def one(v):
        p = ANALYSIS_DIR / (f"precip_analysis_hourly_{year}.zarr" if v=="precip"
                            else f"analysis_{v}_hourly_{year}.zarr")
        if not p.exists(): return None
        da = xr.open_zarr(p); name = list(da.data_vars)[0]
        dat = da[name]; tt = dat["time"].values.astype("datetime64[h]")
        hit = np.where(tt == t)[0]
        return (dat.isel(time=int(hit[0])).values, dat) if hit.size else (None, dat)
    if var == "wind_speed":
        u = one("wind_u"); v = one("wind_v")
        if u is None or v is None or u[0] is None or v[0] is None: return None, None, None
        f = np.hypot(u[0], v[0]); ref = u[1]
    else:
        r = one(var)
        if r is None or r[0] is None: return None, None, None
        f, ref = r
    lat = ref["lat"].values; lon = ref["lon"].values
    return f, lat, lon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True)
    ap.add_argument("--variables", nargs="+", required=True)
    ap.add_argument("--method", default="idw", help="obs-interp method used by interp_mesonet_obs.py")
    ap.add_argument("--levels", type=int, default=21, help="number of filled contour levels")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import xarray as xr

    t = np.datetime64(args.time, "h"); year = int(str(t)[:4]); tag = args.time.replace(":","")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = Path(args.out) if args.out else OUT_DIR / f"obs_difference_contours_{args.method}_{tag}.pdf"

    with PdfPages(out_pdf) as pdf:
        for var in args.variables:
            units = UNITS.get(var, "")
            an, lat2d, lon2d = load_analysis(var, year, t)
            obs_nc = OBS_DIR / f"mesonet_obs_{args.method}_{var}_{tag}.nc"
            fig = plt.figure(figsize=(8.5, 7.0))
            if an is None:
                fig.text(0.5,0.5,f"ML analysis for {var} not found for {year}\n"
                         f"(produce it, then rerun)", ha="center", va="center",
                         fontsize=13, color="#a33",
                         bbox=dict(boxstyle="round", fc="#fdf0f0", ec="#a33"))
                pdf.savefig(fig, dpi=120); plt.close(fig)
                log.info("no analysis for %s", var); continue
            if not obs_nc.exists():
                fig.text(0.5,0.5,f"interpolated-observation field missing:\n{obs_nc.name}\n\n"
                         f"run: interp_mesonet_obs.py --time '{args.time}' "
                         f"--variable {var} --method {args.method}",
                         ha="center", va="center", fontsize=11, color="#a33",
                         bbox=dict(boxstyle="round", fc="#fdf0f0", ec="#a33"))
                pdf.savefig(fig, dpi=120); plt.close(fig)
                log.info("no obs field for %s (run interp_mesonet_obs first)", var); continue

            obs = xr.open_dataset(obs_nc)
            obs_field = obs[list(obs.data_vars)[0]].values
            diff = an - obs_field                                   # ML - obs-interp

            lim = float(np.nanpercentile(np.abs(diff[np.isfinite(diff)]), 99))
            lim = max(lim, 1e-6)
            levels = np.linspace(-lim, lim, args.levels)

            ax = fig.add_subplot(111)
            cf = ax.contourf(lon2d, lat2d, diff, levels=levels, cmap="RdBu_r", extend="both")
            # thin contour lines for readability
            ax.contour(lon2d, lat2d, diff, levels=levels[::4], colors="k", linewidths=0.25, alpha=0.4)
            draw_ky(ax, color="0.1", lw=1.0)

            # station markers (from the obs NetCDF's source stations if present; else skip)
            # we re-read station coords from the CSV twin for exactness
            csv_twin = OBS_DIR / f"mesonet_obs_{args.method}_{tag}.csv"
            mean_d = float(np.nanmean(diff)); rms_d = float(np.sqrt(np.nanmean(diff**2)))
            ax.set_title(f"{var}  \u2014  ML analysis minus station-interpolated observations "
                         f"({args.method})\n{args.time}   mean {mean_d:+.2f}, rms {rms_d:.2f} {units}",
                         fontsize=11)
            ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
            ax.set_aspect("equal", adjustable="box")
            cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label(f"ML \u2212 obs-interp ({units})", fontsize=10)
            fig.text(0.5, 0.02, "Red: ML analysis higher than a pure station interpolation; "
                     "blue: lower. The pattern shows what HRRR + terrain add beyond the stations.",
                     ha="center", fontsize=8, color="#555")
            plt.tight_layout(rect=[0,0.04,1,1])
            pdf.savefig(fig, dpi=140); plt.close(fig)
            log.info("page done: %s (mean %+.2f rms %.2f %s)", var, mean_d, rms_d, units)

        d = pdf.infodict(); d["Title"] = f"ML minus obs-interp contours {args.time}"

    log.info("wrote %s", out_pdf)
    print("wrote", out_pdf)


if __name__ == "__main__":
    main()
