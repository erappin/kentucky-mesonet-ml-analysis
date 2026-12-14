#!/usr/bin/env python
"""
interp_mesonet_obs.py
=====================

Interpolate the RAW Kentucky Mesonet station observations onto the 500 m analysis
grid, for one hour, so they can be differenced (as colorfilled contours) against
the ML analysis and against the HRRR interpolations.

This is a STATION-ONLY interpolation: it uses only the mesonet observations at
their locations, with no HRRR covariate and no terrain model. That is the point
of the comparison -- it isolates what a purely observational interpolation of the
sparse network looks like, so the ML-minus-observation difference field shows what
the framework adds beyond interpolating the stations alone.

Methods (choose with --method, default idw):
  idw     inverse-distance weighting (power 2), the classic station interpolator
  linear  Delaunay linear interpolation (griddata), NaN outside the hull filled by idw
  rbf     thin-plate-spline radial basis function, smoothest -> best for contours
  oi      HRRR-free optimal interpolation: a constant background (domain mean) plus
          Gaussian-covariance station innovations (self-contained, no HRRR)

Output:
  * a CSV parallel to make_interp_csvs.py:
      latitude, longitude, <variable>_obs_interp
    at outputs/interp_csvs/mesonet_obs_<method>_<time>.csv
  * a NetCDF field (y,x) at outputs/interp_csvs/mesonet_obs_<method>_<var>_<time>.nc
    for direct contouring, with lat/lon 2-D coords.

Variables: any of the mesonet variables present in the station parquet
  (air_temperature, dew_point, station_pressure, solar_radiation, wind_speed,
   relative_humidity, precip, ...). Wind speed is derived from components if the
   parquet stores u/v rather than speed.

Run:
  python scripts/interp_mesonet_obs.py --time '2025-05-08T21' --variable air_temperature
  python scripts/interp_mesonet_obs.py --time '2025-05-08T21' --variable air_temperature --method rbf
"""

from __future__ import annotations
import argparse, csv, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("obs_interp")

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
OUT_DIR = ROOT / "outputs" / "interp_csvs"


# ---- module-level cache: build the TileDataset ONCE per variable and reuse it
# across all hours. Constructing a TileDataset reloads 86 stations and rescans
# usable hours (~14 s), so doing it per hour is the dominant cost in a year loop.
# Cache keyed on (variable, id(times_array)-independent) -> we cache on variable
# plus a coarse time-range signature so a full-year dataset is built one time.
_DS_CACHE = {}

def _get_dataset(variable, times):
    """Return a cached TileDataset for (variable, time-range). Built once."""
    from src.utils.grid import GridSpec
    from src.data.tile_dataset import TileDataset, TileDatasetConfig
    tmin = np.datetime64(times.min(), "h"); tmax = np.datetime64(times.max(), "h")
    key = (variable, str(tmin), str(tmax), int(times.size))
    ds = _DS_CACHE.get(key)
    if ds is None:
        grid = GridSpec()
        cfg = TileDatasetConfig(variable=variable, use_hrrr=False, tile=256, samples_per_epoch=1)
        ds = TileDataset(cfg, grid, CACHE, STATIC, times=times, split="test", hrrr_zarr=None)
        _DS_CACHE[key] = ds
    return ds


def preload_year_stations(variables, year):
    """Build and cache one full-year TileDataset per variable up front, so the
    per-hour station lookups in a year aggregate are pure dict indexing. Call
    once before the hour loop. Returns the hours array covered."""
    times = np.arange(f"{year}-01-01T00", f"{year+1}-01-01T00",
                      np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
    needed = set()
    for v in variables:
        needed.update(("wind_u", "wind_v") if v == "wind_speed" else (v,))
    for v in sorted(needed):
        _get_dataset(v, times)
        log.info("preloaded full-year station dataset for %s", v)
    return times


def station_values_from_dataset(t, variable):
    """Return (lon, lat, value) for the variable at hour t. Uses a cached
    full-year TileDataset when one has been preloaded (see preload_year_stations),
    otherwise falls back to a single-hour dataset. Either way the parquet has no
    lat/lon, so coordinates come from ds.sta_lonlat. wind_speed from u/v."""
    th = np.datetime64(np.datetime64(t, "h"), "ns")

    def _find_ds(var):
        # prefer a cached dataset whose time range covers th
        for (cv, tmin, tmax, n), ds in _DS_CACHE.items():
            if cv == var and np.datetime64(tmin, "ns") <= th <= np.datetime64(tmax, "ns"):
                return ds
        # fall back: build a single-hour dataset (and cache it)
        return _get_dataset(var, np.array([th]))

    def obs_for(var):
        ds = _find_ds(var)
        keep = ds._by_time.get(th)
        if not keep:
            return None
        ids = [sid for sid, _ in keep]
        vals = np.array([v for _, v in keep], np.float64)
        lon = np.array([ds.sta_lonlat.get(s, (np.nan, np.nan))[0] for s in ids], np.float64)
        lat = np.array([ds.sta_lonlat.get(s, (np.nan, np.nan))[1] for s in ids], np.float64)
        return lon, lat, vals

    def obs_for_ids(var):
        ds = _find_ds(var)
        keep = ds._by_time.get(th)
        if not keep:
            return None
        out = {}
        for sid, val in keep:
            lo, la = ds.sta_lonlat.get(sid, (np.nan, np.nan))
            out[sid] = (lo, la, val)
        return out

    if variable == "wind_speed":
        u = obs_for_ids("wind_u"); v = obs_for_ids("wind_v")
        if not u or not v:
            raise SystemExit("wind_u/wind_v station obs unavailable; cannot form wind_speed")
        common = sorted(set(u) & set(v))
        if not common:
            raise SystemExit("no stations with both wind_u and wind_v at this hour")
        lon = np.array([u[s][0] for s in common], np.float64)
        lat = np.array([u[s][1] for s in common], np.float64)
        spd = np.array([np.hypot(u[s][2], v[s][2]) for s in common], np.float64)
        return lon, lat, spd
    got = obs_for(variable)
    if got is None:
        raise SystemExit(f"variable '{variable}' not found at {t}")
    return got


def _station_values_single_hour(t, variable):
    """Original per-hour implementation, kept for reference / non-year callers."""
    from src.utils.grid import GridSpec
    from src.data.tile_dataset import TileDataset, TileDatasetConfig
    grid = GridSpec()
    th = np.datetime64(np.datetime64(t, "h"), "ns")
    times = np.array([th])

    def obs_for(var):
        cfg = TileDatasetConfig(variable=var, use_hrrr=False, tile=256, samples_per_epoch=1)
        ds = TileDataset(cfg, grid, CACHE, STATIC, times=times, split="test", hrrr_zarr=None)
        keep = ds._by_time.get(th)
        if not keep:
            return None
        ids = [sid for sid, _ in keep]
        vals = np.array([v for _, v in keep], np.float64)
        lon = np.array([ds.sta_lonlat.get(s, (np.nan, np.nan))[0] for s in ids], np.float64)
        lat = np.array([ds.sta_lonlat.get(s, (np.nan, np.nan))[1] for s in ids], np.float64)
        return lon, lat, vals

    def obs_for_ids(var):
        cfg = TileDatasetConfig(variable=var, use_hrrr=False, tile=256, samples_per_epoch=1)
        ds = TileDataset(cfg, grid, CACHE, STATIC, times=times, split="test", hrrr_zarr=None)
        keep = ds._by_time.get(th)
        if not keep:
            return None
        out = {}
        for sid, val in keep:
            lo, la = ds.sta_lonlat.get(sid, (np.nan, np.nan))
            out[sid] = (lo, la, val)
        return out

    if variable == "wind_speed":
        u = obs_for_ids("wind_u"); v = obs_for_ids("wind_v")
        if not u or not v:
            raise SystemExit("wind_u/wind_v station obs unavailable; cannot form wind_speed")
        common = sorted(set(u) & set(v))
        if not common:
            raise SystemExit("no stations with both wind_u and wind_v at this hour")
        lon = np.array([u[s][0] for s in common], np.float64)
        lat = np.array([u[s][1] for s in common], np.float64)
        spd = np.array([np.hypot(u[s][2], v[s][2]) for s in common], np.float64)
        return lon, lat, spd
    got = obs_for(variable)
    if got is None:
        raise SystemExit(f"variable '{variable}' not found at {t}")
    return got


def idw(lon, lat, val, glon, glat, power=2.0, mperdeg=111_320.0):
    latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc)) * mperdeg
    sxp = lon * sx; syp = lat * mperdeg
    gx = (glon * sx); gy = (glat * mperdeg)
    out = np.empty(gx.shape, np.float64)
    CH = 200_000
    for i in range(0, gx.size, CH):
        dx = gx[i:i+CH][:, None] - sxp[None, :]
        dy = gy[i:i+CH][:, None] - syp[None, :]
        d = np.hypot(dx, dy)
        wts = 1.0 / np.maximum(d, 1.0) ** power
        out[i:i+CH] = (wts * val[None, :]).sum(1) / wts.sum(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True)
    ap.add_argument("--variable", required=True)
    ap.add_argument("--method", choices=["idw","linear","rbf","linear_rbf","oi","kriging"], default="idw")
    ap.add_argument("--power", type=float, default=2.0, help="IDW power")
    ap.add_argument("--oi-length-km", type=float, default=60.0)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    import xarray as xr
    from src.utils.grid import GridSpec

    t = np.datetime64(args.time, "h")
    grid = GridSpec()
    ny, nx = grid.shape
    XX, YY = np.meshgrid(grid.x_coords, grid.y_coords)
    glon, glat = grid.xy_to_lonlat(XX.ravel(), YY.ravel())

    lon, lat, val = station_values_from_dataset(t, args.variable)
    good = np.isfinite(val) & np.isfinite(lon) & np.isfinite(lat)
    lon, lat, val = lon[good], lat[good], val[good]
    log.info("%s at %s: %d stations, value range %.3f..%.3f",
             args.variable, t, val.size, np.nanmin(val), np.nanmax(val))
    if val.size < 3:
        raise SystemExit("need >=3 stations to interpolate")

    m = args.method
    if m == "idw":
        field = idw(lon, lat, val, glon, glat, power=args.power)
    elif m == "linear":
        from scipy.interpolate import griddata
        field = griddata(np.column_stack([lon, lat]), val, (glon, glat), method="linear")
        fill = idw(lon, lat, val, glon, glat, power=args.power)
        field = np.where(np.isfinite(field), field, fill)
    elif m == "rbf":
        from scipy.interpolate import RBFInterpolator
        # thin-plate spline; scale lon/lat to metres-ish for isotropy
        latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc))
        pts = np.column_stack([lon * sx, lat])
        rbf = RBFInterpolator(pts, val, kernel="thin_plate_spline", smoothing=1e-3)
        field = rbf(np.column_stack([glon * sx, glat]))
    elif m == "linear_rbf":
        from scipy.interpolate import RBFInterpolator
        # radial basis function with a LINEAR kernel phi(r)=r (conditionally
        # positive-definite; a light smoothing keeps the system well-conditioned).
        latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc))
        pts = np.column_stack([lon * sx, lat])
        rbf = RBFInterpolator(pts, val, kernel="linear", smoothing=1e-3)
        field = rbf(np.column_stack([glon * sx, glat]))
    elif m == "oi":
        bg = float(np.nanmean(val))
        L = args.oi_length_km * 1000.0
        mperdeg = 111_320.0; latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc)) * mperdeg
        stx = lon * sx; sty = lat * mperdeg
        innov = val - bg
        dxx = stx[:, None]-stx[None, :]; dyy = sty[:, None]-sty[None, :]
        Css = np.exp(-(dxx**2+dyy**2)/(2*L*L)) + 1e-3*np.eye(len(stx))
        wts = np.linalg.solve(Css, innov)
        gx = glon * sx; gy = glat * mperdeg
        corr = np.zeros(gx.shape); CH = 200_000
        for i in range(0, gx.size, CH):
            gxx = gx[i:i+CH][:, None]-stx[None, :]; gyy = gy[i:i+CH][:, None]-sty[None, :]
            corr[i:i+CH] = np.exp(-(gxx**2+gyy**2)/(2*L*L)) @ wts
        field = bg + corr
    elif m == "kriging":
        # Ordinary kriging with an exponential variogram fit to the empirical
        # semivariance of the station values. Self-contained (no pykrige needed).
        mperdeg = 111_320.0; latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc)) * mperdeg
        stx = lon * sx; sty = lat * mperdeg
        n = len(val)
        # pairwise distances (m) and semivariances
        dxx = stx[:, None]-stx[None, :]; dyy = sty[:, None]-sty[None, :]
        dist = np.hypot(dxx, dyy)
        semi = 0.5 * (val[:, None]-val[None, :])**2
        iu = np.triu_indices(n, k=1)
        dd = dist[iu]; ss = semi[iu]
        # bin the empirical variogram (15 lag bins to the median max range)
        maxlag = np.percentile(dd, 90); nb = 15
        edges = np.linspace(0, maxlag, nb+1)
        centers, gamma = [], []
        for bi in range(nb):
            sel = (dd >= edges[bi]) & (dd < edges[bi+1])
            if sel.sum() >= 5:
                centers.append(0.5*(edges[bi]+edges[bi+1])); gamma.append(ss[sel].mean())
        centers = np.array(centers); gamma = np.array(gamma)
        # fit exponential model gamma(h) = nugget + sill*(1-exp(-h/range))
        from scipy.optimize import curve_fit
        def expmodel(h, nugget, sill, rng):
            return nugget + sill * (1.0 - np.exp(-h / np.maximum(rng, 1.0)))
        var_v = float(np.var(val))
        try:
            p0 = [0.1*var_v, 0.9*var_v, max(maxlag/3, 1e3)]
            # bound the range to the actual data extent so the fit cannot run away
            # to an unphysical multi-domain-width value; sill bounded near data var.
            popt, _ = curve_fit(expmodel, centers, gamma, p0=p0, maxfev=10000,
                                bounds=([0, 0, 1e3], [var_v*2, var_v*3, maxlag]))
            nugget, sill, rng = popt
        except Exception:
            nugget, sill, rng = 0.1*var_v, 0.9*var_v, max(maxlag/3, 1e3)
        log.info("kriging variogram: nugget=%.4g sill=%.4g range=%.0f m", nugget, sill, rng)
        def cov(h):  # covariance = sill+nugget at 0, decaying
            return (nugget + sill) - expmodel(h, nugget, sill, rng)
        # ordinary-kriging system with Lagrange multiplier
        K = np.zeros((n+1, n+1))
        K[:n, :n] = cov(dist)
        K[:n, n] = 1.0; K[n, :n] = 1.0; K[n, n] = 0.0
        Kinv = np.linalg.pinv(K)
        gx = glon * sx; gy = glat * mperdeg
        field = np.empty(gx.shape, np.float64); CH = 50_000
        for i in range(0, gx.size, CH):
            gxx = gx[i:i+CH][:, None]-stx[None, :]; gyy = gy[i:i+CH][:, None]-sty[None, :]
            gd = np.hypot(gxx, gyy)
            rhs = np.empty((gd.shape[0], n+1)); rhs[:, :n] = cov(gd); rhs[:, n] = 1.0
            wfull = rhs @ Kinv          # (chunk, n+1) full weights incl. Lagrange term
            field[i:i+CH] = wfull[:, :n] @ val   # station weights on the values
        # kriging can extrapolate wildly outside the hull; clip to station envelope
        field = np.clip(field, val.min()-abs(val.min())*0.1-1, val.max()+abs(val.max())*0.1+1)

    field = field.reshape(ny, nx)
    lon2d = glon.reshape(ny, nx); lat2d = glat.reshape(ny, nx)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    tag = args.time.replace(":", "")
    # CSV (flat, parallel to the interp CSVs)
    csv_path = Path(args.out) / f"mesonet_obs_{m}_{tag}.csv"
    colname = f"{args.variable}_obs_interp"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["latitude", "longitude", colname])
        lo = lon2d.ravel(); la = lat2d.ravel(); fv = field.ravel()
        for i in range(fv.size):
            w.writerow([f"{la[i]:.5f}", f"{lo[i]:.5f}",
                        "" if not np.isfinite(fv[i]) else f"{fv[i]:.4f}"])
    # NetCDF field for contouring
    nc_path = Path(args.out) / f"mesonet_obs_{m}_{args.variable}_{tag}.nc"
    da = xr.DataArray(field, dims=("y", "x"),
                      coords={"lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)},
                      name=f"{args.variable}_obs_interp")
    da.attrs.update(method=m, variable=args.variable, time=str(t), source="mesonet stations only")
    da.to_dataset().to_netcdf(nc_path)
    log.info("wrote %s and %s", csv_path.name, nc_path.name)
    print("wrote", csv_path)
    print("wrote", nc_path)


if __name__ == "__main__":
    main()
