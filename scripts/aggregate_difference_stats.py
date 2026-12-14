#!/usr/bin/env python
"""
aggregate_difference_stats.py
=============================

Compute the MEAN and SPREAD of the analysis-minus-reference difference fields
across a time range (default: all of 2025), instead of a single hour, so the
figures answer "is the single-hour result representative?" rather than showing
one snapshot. For each variable and each reference it accumulates, per grid cell,
a running mean and standard deviation over every hour in the range, then draws
two colorfill-contour figures: the time-mean difference and the temporal spread.

References differenced against the ML analysis:
    ml-hrrr_<method>   ML - HRRR interpolated (bilinear/nearest/cubic/OI)
    ml-obs             ML - mesonet-obs interpolated
    ml-mrms            ML - MRMS (precip only)

MEMORY: fields are never all held at once. A Welford running accumulator keeps
only per-cell count / mean / M2 (three 1007x1586 float64 arrays per reference),
so a full year at any stride streams in constant memory.

TIME: the HRRR-interp and obs-interp references come from the per-hour CSV/NetCDF
files, which exist only for hours those scripts were run. Rather than require a
CSV per hour (there are thousands), the HRRR references are recomputed on the fly
by regridding the HRRR cube per hour (same four methods), and the obs reference
is recomputed by interpolating the station obs per hour. This makes the script
self-contained over the whole range. The single-hour CSVs are NOT needed here.

Outputs (per variable, per reference), to outputs/agg_figures/:
    fig_aggmean_<var>_<ref>_<range>.pdf     time-mean difference (diverging)
    fig_aggspread_<var>_<ref>_<range>.pdf   temporal std of the difference (sequential)
Plus a text summary of domain-averaged mean/spread per variable/reference.

Run:
  python scripts/aggregate_difference_stats.py --year 2025 \
      --variables air_temperature dew_point station_pressure solar_radiation \
                  wind_speed precip --refs ml-hrrr_bilinear ml-obs ml-mrms --stride 6
  # limit for a quick test:
  python scripts/aggregate_difference_stats.py --year 2025 --variables air_temperature \
      --refs ml-hrrr_bilinear --start 2025-04-01 --end 2025-06-01 --stride 24
"""

from __future__ import annotations
import argparse, glob, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("agg_diff")

try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k): return None

ANALYSIS_DIR = ROOT / "outputs" / "precip_analysis"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
MRMS_DIR = ROOT / "data" / "cache" / "mrms"
CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
OUT_DIR = ROOT / "outputs" / "agg_figures"

UNITS = {"air_temperature":"\u00b0C","dew_point":"\u00b0C","station_pressure":"hPa",
         "solar_radiation":"W m\u207b\u00b2","wind_speed":"m s\u207b\u00b9","precip":"mm",
         "relative_humidity":"%"}
# ML analysis var -> HRRR cube field(s) for the HRRR reference
HRRR_FIELD = {"air_temperature":"t2m","dew_point":"d2m","station_pressure":"sp",
              "solar_radiation":"dswrf"}  # wind_speed handled via u10/v10; precip has none
HRRR_INTERP = {"ml-hrrr_bilinear":"bilinear","ml-hrrr_nearest":"nearest","ml-hrrr_cubic":"cubic"}


class Welford:
    """Per-cell streaming mean/variance (Welford). Handles NaN by per-cell count."""
    def __init__(self, shape):
        self.n = np.zeros(shape, np.float64)
        self.mean = np.zeros(shape, np.float64)
        self.M2 = np.zeros(shape, np.float64)
    def update(self, x):
        good = np.isfinite(x)
        self.n[good] += 1.0
        d = np.where(good, x - self.mean, 0.0)
        self.mean += np.where(good, d / np.maximum(self.n, 1.0), 0.0)
        d2 = np.where(good, x - self.mean, 0.0)
        self.M2 += d * d2
    def finalize(self):
        mean = np.where(self.n > 0, self.mean, np.nan)
        var = np.where(self.n > 1, self.M2 / np.maximum(self.n - 1, 1.0), np.nan)
        return mean, np.sqrt(var), self.n


def load_ml_hour(var, year, t, xr):
    def one(v):
        p = ANALYSIS_DIR / (f"precip_analysis_hourly_{year}.zarr" if v == "precip"
                            else f"analysis_{v}_hourly_{year}.zarr")
        if not p.exists(): return None, None
        da = xr.open_zarr(p); nm = list(da.data_vars)[0]; dat = da[nm]
        tt = dat["time"].values.astype("datetime64[h]"); hit = np.where(tt == t)[0]
        return (dat.isel(time=int(hit[0])).values if hit.size else None), dat
    if var == "wind_speed":
        u, _ = one("wind_u"); v, ref = one("wind_v")
        return (np.hypot(u, v) if (u is not None and v is not None) else None)
    f, _ = one(var); return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--variables", nargs="+", required=True)
    ap.add_argument("--refs", nargs="+",
                    default=["ml-hrrr_bilinear", "ml-obs", "ml-mrms"],
                    help="which references: ml-hrrr_{bilinear,nearest,cubic}, ml-obs, ml-mrms")
    ap.add_argument("--start", default=None, help="YYYY-MM-DD (default Jan 1 of --year)")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD exclusive (default next Jan 1)")
    ap.add_argument("--stride", type=int, default=6, help="hours between samples (default 6)")
    ap.add_argument("--obs-method", default="idw")
    ap.add_argument("--levels", type=int, default=21)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    import xarray as xr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from src.utils.grid import GridSpec

    # local imports of the on-the-fly regridders from the sibling scripts
    from interp_mesonet_obs import station_values_from_dataset, idw as obs_idw
    try:
        from make_interp_csvs import hrrr_regrid  # (field, src_lat, src_lon, dst_lat, dst_lon, method)
    except Exception:
        hrrr_regrid = None

    g = GridSpec(); ny, nx = g.shape
    XX, YY = np.meshgrid(g.x_coords, g.y_coords)
    lon2d, lat2d = g.xy_to_lonlat(XX.ravel(), YY.ravel())
    lon2d = lon2d.reshape(ny, nx); lat2d = lat2d.reshape(ny, nx)

    start = np.datetime64(args.start or f"{args.year}-01-01", "h")
    end = np.datetime64(args.end or f"{args.year+1}-01-01", "h")
    hours = np.arange(start, end, np.timedelta64(args.stride, "h"), dtype="datetime64[h]")
    rng = f"{str(start)[:10]}_{str(end)[:10]}_s{args.stride}"
    log.info("aggregating over %d hours (%s to %s, stride %d)", hours.size, start, end, args.stride)

    # HRRR cube handles (open once)
    hz = xr.open_zarr(HRRR_ZARR)
    hz_t = hz["time"].values.astype("datetime64[h]")
    hz_idx = {t: i for i, t in enumerate(hz_t)}
    src_lat = hz["lat"].values if "lat" in hz else hz["latitude"].values
    src_lon = hz["lon"].values if "lon" in hz else hz["longitude"].values
    if src_lat.ndim == 1:
        src_lon2d, src_lat2d = np.meshgrid(src_lon, src_lat)
    else:
        src_lat2d, src_lon2d = src_lat, src_lon

    Path(args.out).mkdir(parents=True, exist_ok=True)
    summary = []

    for var in args.variables:
        units = UNITS.get(var, "")
        refs = list(args.refs)
        if var != "precip":
            refs = [r for r in refs if r != "ml-mrms"]
        # a Welford accumulator per reference
        acc = {r: Welford((ny, nx)) for r in refs}
        used = 0

        for hi, t in enumerate(hours):
            ml = load_ml_hour(var, args.year, t, xr)
            if ml is None:
                continue
            # ---- HRRR references (regrid the cube field this hour) ----
            for r in refs:
                if r.startswith("ml-hrrr_"):
                    if hrrr_regrid is None or t not in hz_idx:
                        continue
                    method = HRRR_INTERP.get(r)
                    if method is None:
                        continue
                    ii = hz_idx[t]
                    if var == "wind_speed":
                        u = hz["u10"].isel(time=ii).values.astype(np.float64)
                        v = hz["v10"].isel(time=ii).values.astype(np.float64)
                        fld = np.hypot(u, v)
                    else:
                        hf = HRRR_FIELD.get(var)
                        if hf is None:  # precip has no HRRR field -> skip HRRR ref
                            continue
                        fld = hz[hf].isel(time=ii).values.astype(np.float64)
                        if var in ("air_temperature", "dew_point"): fld = fld - 273.15
                        elif var == "station_pressure": fld = fld / 100.0
                    hgrid = hrrr_regrid(fld, src_lat2d, src_lon2d, lat2d, lon2d, method)
                    acc[r].update(ml - hgrid)
                elif r == "ml-obs":
                    try:
                        lon, lat, val = station_values_from_dataset(str(t), var)
                        obs = obs_idw(lon, lat, val, lon2d.ravel(), lat2d.ravel()).reshape(ny, nx)
                        acc[r].update(ml - obs)
                    except SystemExit:
                        pass
                elif r == "ml-mrms" and var == "precip":
                    p = MRMS_DIR / f"mrms_qpe_{args.year}.nc"
                    if p.exists():
                        mr = xr.open_dataset(p); mt = mr["time"].values.astype("datetime64[h]")
                        mhit = np.where(mt == t)[0]
                        if mhit.size:
                            mf = mr["qpe_01h_mm"].isel(time=int(mhit[0])).values.astype(np.float64)
                            mf = np.where(np.isfinite(mf), mf, 0.0)
                            mlat = mr["latitude"].values; mlon = mr["longitude"].values
                            ri = np.clip(np.searchsorted(-mlat, -lat2d.ravel()), 0, mlat.size-1)
                            ci = np.clip(np.searchsorted(mlon, lon2d.ravel()), 0, mlon.size-1)
                            acc[r].update(ml - mf[ri, ci].reshape(ny, nx))
            used += 1
            if used % 100 == 0:
                log.info("  %s: %d/%d hours accumulated", var, used, hours.size)

        # ---- finalize + plot per reference ----
        for r in refs:
            mean, spread, n = acc[r].finalize()
            if not np.isfinite(mean).any():
                log.info("  %s %s: no data accumulated, skipping", var, r); continue
            dom_mean = float(np.nanmean(mean)); dom_spread = float(np.nanmean(spread))
            summary.append((var, r, used, dom_mean, dom_spread, units))
            pretty = r.replace("ml-hrrr_", "ML \u2212 HRRR ").replace(
                "ml-obs", "ML \u2212 obs").replace("ml-mrms", "ML \u2212 MRMS")

            # time-mean difference (diverging, symmetric)
            lim = float(np.nanpercentile(np.abs(mean[np.isfinite(mean)]), 99)); lim = max(lim, 1e-6)
            _contour(Path(args.out) / f"fig_aggmean_{var}_{r}_{rng}.pdf", mean, lat2d, lon2d,
                     f"{var} \u2014 time-mean {pretty} \u2014 {args.year} ({used} hrs)\n"
                     f"domain mean {dom_mean:+.2f} {units}",
                     f"mean difference ({units})", "RdBu_r", -lim, lim, args.levels,
                     plt, PdfPages)
            # temporal spread (sequential)
            smax = float(np.nanpercentile(spread[np.isfinite(spread)], 99)); smax = max(smax, 1e-6)
            _contour(Path(args.out) / f"fig_aggspread_{var}_{r}_{rng}.pdf", spread, lat2d, lon2d,
                     f"{var} \u2014 temporal spread of {pretty} \u2014 {args.year} ({used} hrs)\n"
                     f"domain-mean spread {dom_spread:.2f} {units}",
                     f"std of difference ({units})", "viridis", 0.0, smax, args.levels,
                     plt, PdfPages)
            log.info("  %s %s: mean %+.3f spread %.3f %s (%d hrs)", var, r, dom_mean, dom_spread, units, used)

    # ---- text summary ----
    sp = Path(args.out) / f"aggregate_summary_{rng}.txt"
    with open(sp, "w") as fh:
        fh.write(f"# aggregate difference stats, {args.year}, range {rng}\n")
        fh.write(f"# {'variable':18s} {'reference':18s} {'hrs':>5} {'dom_mean':>10} {'dom_spread':>11} unit\n")
        for var, r, used, dm, ds, u in summary:
            fh.write(f"{var:18s} {r:18s} {used:>5d} {dm:>10.3f} {ds:>11.3f} {u}\n")
    log.info("wrote summary %s", sp)
    print("wrote aggregate figures + summary to", args.out)


def _contour(path, field, lat2d, lon2d, title, cbar, cmap, vmin, vmax, levels, plt, PdfPages):
    fig = plt.figure(figsize=(8.5, 7.0)); ax = fig.add_subplot(111)
    lv = np.linspace(vmin, vmax, levels)
    cf = ax.contourf(lon2d, lat2d, field, levels=lv, cmap=cmap, extend="both")
    ax.contour(lon2d, lat2d, field, levels=lv[::4], colors="k", linewidths=0.25, alpha=0.35)
    draw_ky(ax, color="0.1", lw=1.0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_aspect("equal", adjustable="box")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04); cb.set_label(cbar, fontsize=10)
    plt.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
