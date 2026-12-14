#!/usr/bin/env python
"""
generate_seasonal_figures.py
============================

Produce field and difference colorfill-contour PDFs (individual files) for FOUR
interpolation methods, across FOUR representative days and the 2025 YEAR aggregate.

The four methods are two families:
  HRRR-regrid (regrid the HRRR covariate field to 500 m):
      bilinear, nearest
  obs-interp (interpolate the station observations to 500 m):
      tps_rbf   (thin-plate-spline radial basis function)
      kriging   (ordinary kriging, fitted exponential variogram)

So each method's field is compared against the ML analysis on the same 500 m grid:
bilinear/nearest show what interpolating HRRR gives; tps_rbf/kriging show what
interpolating the stations alone gives. The ML-minus-method difference then
separates "what the framework adds over HRRR" from "what it adds over a pure
station interpolation."

PER-DAY (a single hour, e.g. 21 UTC on the chosen day):
  Field PDFs   : ML, bilinear, nearest, tps_rbf, kriging  (+ MRMS for precip)
                 shared per-variable color range across all methods.
  Diff  PDFs   : ML - each of the four methods (shared symmetric range).

PER-YEAR (2025 aggregate over all hours at --stride):
  For each variable and method, streaming Welford accumulation of ML - method,
  producing three PDFs: time-MEAN, temporal SPREAD (std), and RMSE
  (sqrt(mean^2 + std^2)) of the difference. Shared ranges within a variable.

Days: spring 2025-05-08T21 by default; summer/fall/winter chosen with the scout
(scout_spring_day.py --months ...), passed in via --days.

Run per-day set:
  python scripts/generate_seasonal_figures.py --mode days \
      --days 2025-05-08T21 2025-07-23T21 2025-10-15T21 2025-01-14T21 \
      --variables air_temperature dew_point station_pressure solar_radiation wind_speed precip

Run year aggregate:
  python scripts/generate_seasonal_figures.py --mode year --year 2025 --stride 6 \
      --variables air_temperature dew_point station_pressure solar_radiation wind_speed precip
"""

from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("seasonal_figs")

try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k): return None

ANALYSIS_DIR = ROOT / "outputs" / "precip_analysis"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
MRMS_DIR = ROOT / "data" / "cache" / "mrms"
OUT_DIR = ROOT / "outputs" / "seasonal_figures"

METHODS = ["bilinear", "nearest", "idw", "linear", "tps_rbf", "linear_rbf", "oi", "kriging"]
HRRR_METHODS = {"bilinear", "nearest"}          # regrid the HRRR field
OBS_METHODS = {"idw", "linear", "tps_rbf", "linear_rbf", "oi", "kriging"}   # interpolate the stations
METHOD_LABEL = {"bilinear":"Bilinear (HRRR)","nearest":"Nearest-neighbor (HRRR)",
                "idw":"IDW (obs)","linear":"Linear/Delaunay (obs)",
                "tps_rbf":"TPS-RBF (obs)","linear_rbf":"Linear-RBF (obs)",
                "oi":"Optimal interpolation (obs)","kriging":"Kriging (obs)"}
UNITS = {"air_temperature":"\u00b0C","dew_point":"\u00b0C","station_pressure":"hPa",
         "solar_radiation":"W m\u207b\u00b2","wind_speed":"m s\u207b\u00b9","precip":"mm",
         "relative_humidity":"%"}
HRRR_FIELD = {"air_temperature":"t2m","dew_point":"d2m","station_pressure":"sp","solar_radiation":"dswrf"}
SEQ_CMAP = {"air_temperature":"RdYlBu_r","dew_point":"YlGnBu","station_pressure":"viridis",
            "solar_radiation":"inferno","wind_speed":"cividis","precip":"Blues","relative_humidity":"BrBG"}


class Welford:
    def __init__(self, shape):
        self.n = np.zeros(shape); self.mean = np.zeros(shape); self.M2 = np.zeros(shape)
    def update(self, x):
        g = np.isfinite(x); self.n[g] += 1
        d = np.where(g, x-self.mean, 0.0); self.mean += np.where(g, d/np.maximum(self.n, 1), 0.0)
        d2 = np.where(g, x-self.mean, 0.0); self.M2 += d*d2
    def finalize(self):
        mean = np.where(self.n > 0, self.mean, np.nan)
        var = np.where(self.n > 1, self.M2/np.maximum(self.n-1, 1), np.nan)
        return mean, np.sqrt(var)


def grid_lonlat():
    from src.utils.grid import GridSpec
    g = GridSpec(); ny, nx = g.shape
    XX, YY = np.meshgrid(g.x_coords, g.y_coords)
    lon, lat = g.xy_to_lonlat(XX.ravel(), YY.ravel())
    return g, lon.reshape(ny, nx), lat.reshape(ny, nx)


def load_ml(var, year, t, xr):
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


def hrrr_method_field(var, method, t, hz, hz_idx, src_lat2d, src_lon2d, lat2d, lon2d, hrrr_regrid):
    if t not in hz_idx: return None
    ii = hz_idx[t]
    if var == "wind_speed":
        u = hz["u10"].isel(time=ii).values.astype(np.float64)
        v = hz["v10"].isel(time=ii).values.astype(np.float64)
        fld = np.hypot(u, v)
    else:
        hf = HRRR_FIELD.get(var)
        if hf is None: return None  # precip: no HRRR field
        fld = hz[hf].isel(time=ii).values.astype(np.float64)
        if var in ("air_temperature", "dew_point"): fld = fld - 273.15
        elif var == "station_pressure": fld = fld / 100.0
    return hrrr_regrid(fld, src_lat2d, src_lon2d, lat2d, lon2d, method)


def obs_method_field(var, method, t, lat2d, lon2d, obs_interp):
    """method: tps_rbf or kriging. obs_interp(var, method_key, t) -> (ny,nx) or None."""
    key = {"idw": "idw", "linear": "linear", "tps_rbf": "rbf", "linear_rbf": "linear_rbf",
           "oi": "oi", "kriging": "kriging"}[method]
    return obs_interp(var, key, str(t))


def contour(path, field, lat2d, lon2d, title, cbar, cmap, vmin, vmax, levels, plt):
    fig = plt.figure(figsize=(8.5, 7.0)); ax = fig.add_subplot(111)
    if field is None or not np.isfinite(field).any():
        ax.text(0.5, 0.5, title + "\n\n(source not available)", ha="center", va="center",
                fontsize=12, color="#a33", transform=ax.transAxes,
                bbox=dict(boxstyle="round", fc="#fdf0f0", ec="#a33"))
        ax.set_xticks([]); ax.set_yticks([]); fig.savefig(path, dpi=140); plt.close(fig); return
    lv = np.linspace(vmin, vmax, levels)
    cf = ax.contourf(lon2d, lat2d, field, levels=lv, cmap=cmap, extend="both")
    ax.contour(lon2d, lat2d, field, levels=lv[::4], colors="k", linewidths=0.25, alpha=0.35)
    draw_ky(ax, color="0.1", lw=1.0)
    ax.set_title(title, fontsize=11); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_aspect("equal", adjustable="box")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04); cb.set_label(cbar, fontsize=10)
    plt.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def build_obs_interp(lat2d, lon2d):
    """Return a callable obs_interp(var, method_key, t_str) using interp_mesonet_obs."""
    from interp_mesonet_obs import station_values_from_dataset, idw as _idw
    from src.utils.grid import GridSpec
    g = GridSpec(); ny, nx = g.shape
    def obs_interp(var, key, tstr):
        try:
            lon, lat, val = station_values_from_dataset(tstr, var)
        except SystemExit:
            return None
        good = np.isfinite(val) & np.isfinite(lon) & np.isfinite(lat)
        lon, lat, val = lon[good], lat[good], val[good]
        if val.size < 3: return None
        ny_, nx_ = lat2d.shape
        glon = lon2d.ravel(); glat = lat2d.ravel()
        if key == "idw":
            return _idw(lon, lat, val, glon, glat).reshape(ny_, nx_)
        elif key == "linear":
            from scipy.interpolate import griddata
            f = griddata(np.column_stack([lon, lat]), val, (glon, glat), method="linear")
            return np.where(np.isfinite(f), f, _idw(lon, lat, val, glon, glat)).reshape(ny_, nx_)
        elif key == "rbf":
            from scipy.interpolate import RBFInterpolator
            latc = float(np.nanmean(lat2d)); sx = np.cos(np.deg2rad(latc))
            rbf = RBFInterpolator(np.column_stack([lon*sx, lat]), val,
                                  kernel="thin_plate_spline", smoothing=1e-3)
            return rbf(np.column_stack([lon2d.ravel()*sx, lat2d.ravel()])).reshape(ny, nx)
        elif key == "linear_rbf":
            from scipy.interpolate import RBFInterpolator
            latc = float(np.nanmean(lat2d)); sx = np.cos(np.deg2rad(latc))
            rbf = RBFInterpolator(np.column_stack([lon*sx, lat]), val,
                                  kernel="linear", smoothing=1e-3)
            return rbf(np.column_stack([lon2d.ravel()*sx, lat2d.ravel()])).reshape(ny, nx)
        elif key == "oi":
            from generate_ky_crop_figures import _oi
            return _oi(lon, lat, val, glon, glat).reshape(ny_, nx_)
        elif key == "kriging":
            return _krige(lon, lat, val, lat2d, lon2d, ny, nx)
    return obs_interp


def _krige(lon, lat, val, lat2d, lon2d, ny, nx):
    from scipy.optimize import curve_fit
    mperdeg = 111_320.0; latc = float(np.nanmean(lat2d)); sx = np.cos(np.deg2rad(latc))*mperdeg
    stx = lon*sx; sty = lat*mperdeg; n = len(val)
    dxx = stx[:, None]-stx[None, :]; dyy = sty[:, None]-sty[None, :]; dist = np.hypot(dxx, dyy)
    semi = 0.5*(val[:, None]-val[None, :])**2
    iu = np.triu_indices(n, k=1); dd = dist[iu]; ss = semi[iu]
    maxlag = np.percentile(dd, 90); nb = 15; edges = np.linspace(0, maxlag, nb+1)
    centers, gamma = [], []
    for bi in range(nb):
        sel = (dd >= edges[bi]) & (dd < edges[bi+1])
        if sel.sum() >= 5: centers.append(0.5*(edges[bi]+edges[bi+1])); gamma.append(ss[sel].mean())
    centers = np.array(centers); gamma = np.array(gamma)
    def em(h, nug, sill, rng): return nug + sill*(1-np.exp(-h/np.maximum(rng, 1)))
    vv = float(np.var(val))
    try:
        popt, _ = curve_fit(em, centers, gamma, p0=[0.1*vv, 0.9*vv, max(maxlag/3, 1e3)],
                            maxfev=10000, bounds=([0, 0, 1e3], [vv*2, vv*3, maxlag]))
        nug, sill, rng = popt
    except Exception:
        nug, sill, rng = 0.1*vv, 0.9*vv, max(maxlag/3, 1e3)
    def cov(h): return (nug+sill) - em(h, nug, sill, rng)
    K = np.zeros((n+1, n+1)); K[:n, :n] = cov(dist); K[:n, n] = 1; K[n, :n] = 1
    Kinv = np.linalg.pinv(K)
    gx = lon2d.ravel()*sx; gy = lat2d.ravel()*mperdeg
    out = np.empty(gx.shape); CH = 50_000
    for i in range(0, gx.size, CH):
        gxx = gx[i:i+CH][:, None]-stx[None, :]; gyy = gy[i:i+CH][:, None]-sty[None, :]
        gd = np.hypot(gxx, gyy)
        rhs = np.empty((gd.shape[0], n+1)); rhs[:, :n] = cov(gd); rhs[:, n] = 1.0
        wfull = rhs @ Kinv; out[i:i+CH] = wfull[:, :n] @ val
    out = np.clip(out, val.min()-abs(val.min())*0.1-1, val.max()+abs(val.max())*0.1+1)
    return out.reshape(ny, nx)


def load_mrms(year, t, lat2d, lon2d, xr):
    p = MRMS_DIR / f"mrms_qpe_{year}.nc"
    if not p.exists(): return None
    mr = xr.open_dataset(p); mt = mr["time"].values.astype("datetime64[h]")
    hit = np.where(mt == t)[0]
    if not hit.size: return None
    f = mr["qpe_01h_mm"].isel(time=int(hit[0])).values.astype(np.float64)
    f = np.where(np.isfinite(f), f, 0.0)
    mlat = mr["latitude"].values; mlon = mr["longitude"].values
    ri = np.clip(np.searchsorted(-mlat, -lat2d.ravel()), 0, mlat.size-1)
    ci = np.clip(np.searchsorted(mlon, lon2d.ravel()), 0, mlon.size-1)
    return f[ri, ci].reshape(lat2d.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["days", "year"], required=True)
    ap.add_argument("--days", nargs="+", default=["2025-05-08T21"])
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--variables", nargs="+", required=True)
    ap.add_argument("--levels", type=int, default=21)
    ap.add_argument("--crop", action="store_true",
                    help="year mode: aggregate on the tight KY crop (KY bounds + 0.2 deg) "
                         "instead of the full native grid. Faster, less memory, matches the "
                         "displayed figures. Recommended for stride-1.")
    ap.add_argument("--cached", action="store_true",
                    help="year mode: use the geometry-caching obs interpolator (bit-identical, "
                         "~10x faster obs methods). Recommended for stride-1.")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    import xarray as xr
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_interp_csvs import hrrr_regrid

    g, LON, LAT = grid_lonlat(); NY, NX = g.shape
    if args.crop and args.mode == "year":
        from generate_ky_crop_figures import crop_indices
        r0, r1, c0, c1 = crop_indices(LAT, LON, 0.2)
        lat2d = LAT[r0:r1, c0:c1]; lon2d = LON[r0:r1, c0:c1]
        crop_slice = (r0, r1, c0, c1)
        log.info("year aggregate on KY crop: %dx%d (from native %dx%d)",
                 lat2d.shape[0], lat2d.shape[1], NY, NX)
    else:
        lat2d, lon2d = LAT, LON; crop_slice = None
    ny, nx = lat2d.shape
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    if args.cached:
        from cached_obs_interp import build_cached_obs_interp
        obs_interp = build_cached_obs_interp(lat2d, lon2d)
        log.info("using geometry-caching obs interpolator")
    else:
        obs_interp = build_obs_interp(lat2d, lon2d)

    hz = xr.open_zarr(HRRR_ZARR); hz_t = hz["time"].values.astype("datetime64[h]")
    hz_idx = {t: i for i, t in enumerate(hz_t)}
    src_lat = hz["lat"].values if "lat" in hz else hz["latitude"].values
    src_lon = hz["lon"].values if "lon" in hz else hz["longitude"].values
    if src_lat.ndim == 1:
        src_lon2d, src_lat2d = np.meshgrid(src_lon, src_lat)
    else:
        src_lat2d, src_lon2d = src_lat, src_lon

    def method_field(var, method, t):
        if method in HRRR_METHODS:
            return hrrr_method_field(var, method, t, hz, hz_idx, src_lat2d, src_lon2d,
                                     lat2d, lon2d, hrrr_regrid)
        else:
            return obs_method_field(var, method, t, lat2d, lon2d, obs_interp)

    if args.mode == "days":
        for dtag in args.days:
            t = np.datetime64(dtag, "h"); year = int(str(t)[:4]); tag = dtag.replace(":", "")
            log.info("=== day %s ===", dtag)
            for var in args.variables:
                units = UNITS.get(var, ""); cmap = SEQ_CMAP.get(var, "viridis")
                ml = load_ml(var, year, t, xr)
                fields = {m: method_field(var, m, t) for m in METHODS}
                mrms = load_mrms(year, t, lat2d, lon2d, xr) if var == "precip" else None
                # shared field range
                pool = [f[np.isfinite(f)] for f in ([ml, mrms] + list(fields.values())) if f is not None and np.isfinite(f).any()]
                if pool:
                    allv = np.concatenate(pool); vmin, vmax = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
                    if var in ("precip", "solar_radiation", "wind_speed"): vmin = 0.0
                else:
                    vmin, vmax = 0.0, 1.0
                contour(outdir/f"fig_field_{var}_ml_{tag}.pdf", ml, lat2d, lon2d,
                        f"{var} \u2014 ML analysis \u2014 {dtag}", f"{var} ({units})", cmap, vmin, vmax, args.levels, plt)
                for m in METHODS:
                    contour(outdir/f"fig_field_{var}_{m}_{tag}.pdf", fields[m], lat2d, lon2d,
                            f"{var} \u2014 {METHOD_LABEL[m]} \u2014 {dtag}", f"{var} ({units})", cmap, vmin, vmax, args.levels, plt)
                if var == "precip":
                    contour(outdir/f"fig_field_precip_mrms_{tag}.pdf", mrms, lat2d, lon2d,
                            f"precip \u2014 MRMS \u2014 {dtag}", f"precip ({units})", cmap, vmin, vmax, args.levels, plt)
                # differences (shared symmetric range)
                if ml is not None:
                    diffs = {m: ml - fields[m] for m in METHODS if fields[m] is not None}
                    if diffs:
                        alld = np.concatenate([d[np.isfinite(d)] for d in diffs.values()])
                        lim = max(float(np.nanpercentile(np.abs(alld), 99)), 1e-6)
                        for m, d in diffs.items():
                            md = float(np.nanmean(d)); rd = float(np.sqrt(np.nanmean(d**2)))
                            contour(outdir/f"fig_diff_{var}_ml-{m}_{tag}.pdf", d, lat2d, lon2d,
                                    f"{var} \u2014 ML \u2212 {METHOD_LABEL[m]} \u2014 {dtag}\nmean {md:+.2f}, rms {rd:.2f} {units}",
                                    f"difference ({units})", "RdBu_r", -lim, lim, args.levels, plt)
                log.info("  %s done", var)

    else:  # year aggregate
        year = args.year
        # Preload the full-year station dataset(s) ONCE so per-hour station
        # lookups are pure dict indexing rather than rebuilding a TileDataset
        # (~14 s) every hour, which otherwise dominates the year loop.
        try:
            from interp_mesonet_obs import preload_year_stations
            preload_year_stations(args.variables, year)
            log.info("station preload complete; per-hour lookups now cached")
        except Exception as e:
            log.warning("station preload failed (%s); falling back to per-hour load", e)
        start = np.datetime64(f"{year}-01-01", "h"); end = np.datetime64(f"{year+1}-01-01", "h")
        hours = np.arange(start, end, np.timedelta64(args.stride, "h"), dtype="datetime64[h]")
        rng = f"{year}_s{args.stride}"
        log.info("year aggregate: %d hours, stride %d", hours.size, args.stride)
        for var in args.variables:
            units = UNITS.get(var, "")
            acc = {m: Welford((ny, nx)) for m in METHODS}
            used = {m: 0 for m in METHODS}
            for hi, t in enumerate(hours):
                ml = load_ml(var, year, t, xr)
                if ml is None: continue
                if crop_slice is not None:
                    r0, r1, c0, c1 = crop_slice
                    ml = ml[r0:r1, c0:c1]
                for m in METHODS:
                    f = method_field(var, m, t)
                    if f is not None:
                        acc[m].update(ml - f); used[m] += 1
                if (hi+1) % 100 == 0:
                    log.info("  %s: %d/%d hours", var, hi+1, hours.size)
            for m in METHODS:
                if used[m] == 0:
                    log.info("  %s %s: no data", var, m); continue
                mean, spread = acc[m].finalize()
                rmse = np.sqrt(mean**2 + spread**2)   # RMSE = sqrt(bias^2 + variance)
                lab = METHOD_LABEL[m]
                lim = max(float(np.nanpercentile(np.abs(mean[np.isfinite(mean)]), 99)), 1e-6)
                contour(outdir/f"fig_aggmean_{var}_ml-{m}_{rng}.pdf", mean, lat2d, lon2d,
                        f"{var} \u2014 time-mean ML \u2212 {lab} \u2014 {year} ({used[m]} hrs)\n"
                        f"domain mean {float(np.nanmean(mean)):+.2f} {units}",
                        f"mean diff ({units})", "RdBu_r", -lim, lim, args.levels, plt)
                smax = max(float(np.nanpercentile(spread[np.isfinite(spread)], 99)), 1e-6)
                contour(outdir/f"fig_aggspread_{var}_ml-{m}_{rng}.pdf", spread, lat2d, lon2d,
                        f"{var} \u2014 temporal spread ML \u2212 {lab} \u2014 {year} ({used[m]} hrs)\n"
                        f"domain-mean spread {float(np.nanmean(spread)):.2f} {units}",
                        f"std ({units})", "viridis", 0.0, smax, args.levels, plt)
                rmax = max(float(np.nanpercentile(rmse[np.isfinite(rmse)], 99)), 1e-6)
                contour(outdir/f"fig_aggrmse_{var}_ml-{m}_{rng}.pdf", rmse, lat2d, lon2d,
                        f"{var} \u2014 RMSE of ML \u2212 {lab} \u2014 {year} ({used[m]} hrs)\n"
                        f"domain-mean RMSE {float(np.nanmean(rmse)):.2f} {units}",
                        f"RMSE ({units})", "magma", 0.0, rmax, args.levels, plt)
                log.info("  %s %s: mean %+.3f spread %.3f rmse %.3f %s (%d hrs)",
                         var, m, float(np.nanmean(mean)), float(np.nanmean(spread)),
                         float(np.nanmean(rmse)), units, used[m])

    log.info("done -> %s", outdir)
    print("wrote figures to", outdir)


if __name__ == "__main__":
    main()
