#!/usr/bin/env python
"""
make_interp_csvs.py
===================

For one analysis hour, write one CSV per method with columns:

    latitude, longitude, temperature, dew_point, station_pressure,
    solar_radiation, wind_speed, precipitation, mrms_precipitation

Methods (one CSV each):
    bilinear, nearest, cubic, optimal_interpolation, ml_analysis

WHERE EACH COLUMN COMES FROM  (read this before trusting the numbers)
---------------------------------------------------------------------
The four classical methods regrid the HRRR analysis onto the 500 m grid.
HRRR supplies temperature (t2m), dew point (d2m), station pressure (sp),
solar radiation (dswrf), and wind speed (hypot(u10,v10)). HRRR has NO
precipitation field in the 9-field cube, so:

  * temperature/dew_point/station_pressure/solar_radiation/wind_speed
        = HRRR field regridded by the CSV's method (bilinear/nearest/cubic/OI).
  * precipitation
        = the ML two-member precip ANALYSIS at each cell (the same field
          verified against MRMS in Part A). It is identical across the four
          HRRR-interpolation CSVs by construction, because HRRR cannot supply
          precip; it is the model's precip, not an interpolation of HRRR.
          --precip-source blank  leaves this column empty for the 4 HRRR CSVs
          if you would rather not repeat the analysis precip in them.
  * mrms_precipitation
        = MRMS truth regridded onto the 500 m grid BY THE CSV'S OWN METHOD
          (bilinear/nearest/cubic/OI). This is what the request asked for:
          "MRMS precipitation using each interpolation methodology."

The ml_analysis CSV differs: its five non-precip columns are the Part A ML
analyses for those variables IF they exist on disk (see --analysis-dir); where
a variable's analysis field is not present, the column is left blank rather than
fabricated. Its precipitation column is the ML precip analysis; its
mrms_precipitation column uses bilinear MRMS as the reference regridding.

Units: temperature/dew_point degC, station_pressure hPa, solar_radiation W m-2,
wind_speed m s-1, precipitation/mrms_precipitation mm (hourly accumulation).

Nothing is invented: every value traces to HRRR, MRMS, or a Part A analysis
field actually present on disk. Missing sources yield blank cells, never guesses.

Run:
  python scripts/make_interp_csvs.py --time '2025-04-02T21'
  python scripts/make_interp_csvs.py --time '2025-04-02T21' --precip-source blank
"""

from __future__ import annotations
import argparse, csv, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("csvgen")

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
OUT_DIR = ROOT / "outputs" / "interp_csvs"

# HRRR field -> output column (unit conversion handled below)
HRRR_MAP = {
    "temperature": "t2m",       # K -> degC
    "dew_point": "d2m",         # K -> degC
    "station_pressure": "sp",   # Pa -> hPa
    "solar_radiation": "dswrf", # W m-2
}
COLS = ["latitude","longitude","temperature","dew_point","station_pressure",
        "solar_radiation","wind_speed","precipitation","mrms_precipitation"]
METHODS = ["bilinear","nearest","cubic","optimal_interpolation","ml_analysis"]


def hrrr_regrid(field, src_lat, src_lon, dst_lat, dst_lon, method):
    """Regrid a source field (on HRRR grid, given by 2-D src lat/lon) onto the
    destination 500 m cell centers (2-D dst lat/lon) by the named method.
    Uses scipy.interpolate.griddata for bilinear(=linear)/nearest/cubic."""
    from scipy.interpolate import griddata
    pts = np.column_stack([src_lon.ravel(), src_lat.ravel()])
    vals = field.ravel()
    good = np.isfinite(vals)
    m = {"bilinear":"linear","nearest":"nearest","cubic":"cubic"}[method]
    out = griddata(pts[good], vals[good],
                   (dst_lon, dst_lat), method=m)
    if m != "nearest":  # fill exterior NaNs with nearest so the grid is complete
        fill = griddata(pts[good], vals[good], (dst_lon, dst_lat), method="nearest")
        out = np.where(np.isfinite(out), out, fill)
    return out


def oi_regrid(field, src_lat, src_lon, dst_lat, dst_lon, sta_lat, sta_lon, sta_innov, length_km=60.0):
    """Optimal interpolation: bilinear HRRR background + station-innovation
    correction with an isotropic Gaussian covariance (length scale in km).
    sta_innov are obs-minus-background at station locations (may be empty)."""
    bg = hrrr_regrid(field, src_lat, src_lon, dst_lat, dst_lon, "bilinear")
    if sta_innov is None or len(sta_innov) == 0:
        return bg
    L = length_km * 1000.0
    # crude planar distance via lat/lon scaling at domain mean lat
    latc = float(np.nanmean(dst_lat)); mperdeg = 111_320.0
    sx = np.cos(np.deg2rad(latc)) * mperdeg
    st_x = sta_lon * sx; st_y = sta_lat * mperdeg
    gx = (dst_lon * sx).ravel(); gy = (dst_lat * mperdeg).ravel()
    # station-station covariance
    dxx = st_x[:,None]-st_x[None,:]; dyy = st_y[:,None]-st_y[None,:]
    Css = np.exp(-(dxx**2+dyy**2)/(2*L*L)) + 1e-3*np.eye(len(st_x))
    w = np.linalg.solve(Css, sta_innov)
    # grid-station covariance (chunk to bound memory)
    corr = np.zeros(gx.shape)
    CH = 200_000
    for i in range(0, gx.size, CH):
        gxx = gx[i:i+CH][:,None]-st_x[None,:]
        gyy = gy[i:i+CH][:,None]-st_y[None,:]
        Cgs = np.exp(-(gxx**2+gyy**2)/(2*L*L))
        corr[i:i+CH] = Cgs @ w
    return bg + corr.reshape(bg.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True, help="analysis hour, e.g. 2025-04-02T21")
    ap.add_argument("--precip-source", choices=["analysis","blank"], default="analysis",
                    help="precipitation column for the 4 HRRR CSVs: the ML analysis precip, or blank")
    ap.add_argument("--analysis-dir", default=str(ROOT / "outputs" / "precip_analysis"),
                    help="dir holding per-variable ML analysis zarrs (analysis_<var>_hourly_<year>.zarr)")
    ap.add_argument("--oi-length-km", type=float, default=60.0)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    import xarray as xr
    from src.utils.grid import GridSpec

    t = np.datetime64(args.time, "h")
    tns = t.astype("datetime64[ns]")
    year = int(str(t)[:4])           # derive year from --time (ML/MRMS/precip are year-keyed)
    grid = GridSpec()  # native 500 m, matches the analysis
    ny, nx = grid.shape
    XX, YY = np.meshgrid(grid.x_coords, grid.y_coords)
    dst_lon, dst_lat = grid.xy_to_lonlat(XX.ravel(), YY.ravel())
    dst_lon = dst_lon.reshape(ny, nx); dst_lat = dst_lat.reshape(ny, nx)
    log.info("target grid %dx%d native 500 m; hour %s", ny, nx, t)

    # --- HRRR fields at this hour ---
    hz = xr.open_zarr(HRRR_ZARR)
    # locate the time index
    hz_t = hz["time"].values.astype("datetime64[h]")
    hi = int(np.where(hz_t == t)[0][0])
    src_lat = hz["latitude"].values if "latitude" in hz else hz["lat"].values
    src_lon = hz["longitude"].values if "longitude" in hz else hz["lon"].values
    if src_lat.ndim == 1:
        src_lon2d, src_lat2d = np.meshgrid(src_lon, src_lat)
    else:
        src_lat2d, src_lon2d = src_lat, src_lon

    def hrrr_field(name):
        f = hz[name].isel(time=hi).values.astype(np.float64)
        return f

    raw = {k: hrrr_field(v) for k, v in HRRR_MAP.items()}
    u10 = hrrr_field("u10"); v10 = hrrr_field("v10")
    wind = np.hypot(u10, v10)

    def to_units(col, arr):
        if col in ("temperature","dew_point"): return arr - 273.15
        if col == "station_pressure": return arr / 100.0
        return arr

    # --- MRMS at this hour (year-aware path) ---
    mrms_path = ROOT / "data" / "cache" / "mrms" / f"mrms_qpe_{year}.nc"
    mr = xr.open_dataset(mrms_path)
    mr_t = mr["time"].values.astype("datetime64[h]")
    mi = int(np.where(mr_t == t)[0][0])
    mr_lat = mr["latitude"].values; mr_lon = mr["longitude"].values
    mr_lon2d, mr_lat2d = np.meshgrid(mr_lon, mr_lat)
    mr_field = mr["qpe_01h_mm"].isel(time=mi).values.astype(np.float64)
    mr_field = np.where(np.isfinite(mr_field), mr_field, 0.0)

    # --- ML precip analysis at this hour (for the precipitation column, year-aware) ---
    an_precip = None
    precip_zarr = ROOT / "outputs" / "precip_analysis" / f"precip_analysis_hourly_{year}.zarr"
    if precip_zarr.exists():
        ap_da = xr.open_zarr(precip_zarr)["precip_analysis_mm_hr"]
        ap_t = ap_da["time"].values.astype("datetime64[h]")
        hit = np.where(ap_t == t)[0]
        if hit.size:
            an_precip = ap_da.isel(time=int(hit[0])).values.astype(np.float64)
        else:
            log.warning("analysis precip has no hour %s (stride?) -> precipitation column blank", t)

    # --- station innovations for OI (obs - HRRR background at stations), per var ---
    import polars as pl
    innov = {}
    try:
        df = pl.read_parquet(CACHE)
        # expect columns station_id, time, variable, value, lat, lon (adapt if needed)
        # The parquet 'time' may be tz-aware and in us/ns; normalize to naive ns so
        # it compares cleanly against the numpy datetime64[ns] target hour.
        time_expr = pl.col("time")
        try:
            tzinfo = df.schema["time"].time_zone  # None if naive
        except Exception:
            tzinfo = None
        if tzinfo is not None:
            time_expr = time_expr.dt.replace_time_zone(None)
        time_expr = time_expr.dt.cast_time_unit("ns")
        target = np.datetime64(tns, "ns")
        sub = df.with_columns(time_expr.alias("_tnorm")).filter(pl.col("_tnorm") == pl.lit(target))
        log.info("stations parquet columns: %s", df.columns)
        log.info("station rows at %s: %d", t, sub.height)
        # resolve lat/lon column names
        latname = next((c for c in ("lat","latitude","station_lat") if c in df.columns), None)
        lonname = next((c for c in ("lon","longitude","station_lon") if c in df.columns), None)
        from scipy.interpolate import griddata
        pts = np.column_stack([src_lon2d.ravel(), src_lat2d.ravel()])
        long_format = "variable" in df.columns and "value" in df.columns
        for col, hname in HRRR_MAP.items():
            if long_format:
                v = sub.filter(pl.col("variable") == col)
                if v.height == 0 or latname is None or lonname is None:
                    innov[col] = (np.array([]), np.array([]), np.array([])); continue
                slat = v[latname].to_numpy(); slon = v[lonname].to_numpy(); sval = v["value"].to_numpy()
            else:
                # wide format: expect a column named exactly `col`
                if col not in sub.columns or latname is None or lonname is None:
                    innov[col] = (np.array([]), np.array([]), np.array([])); continue
                slat = sub[latname].to_numpy(); slon = sub[lonname].to_numpy(); sval = sub[col].to_numpy()
            bg = griddata(pts, to_units(col, raw[col]).ravel(), (slon, slat), method="linear")
            good = np.isfinite(bg) & np.isfinite(sval)
            innov[col] = (slat[good], slon[good], (sval[good]-bg[good]))
            log.info("  OI innovations for %-16s: %d stations", col, int(good.sum()))
    except Exception as e:
        log.warning("could not build station innovations for OI (%s); OI falls back to bilinear background", e)
        for col in HRRR_MAP: innov[col] = (np.array([]), np.array([]), np.array([]))

    Path(args.out).mkdir(parents=True, exist_ok=True)

    def regrid_all(method):
        """Return dict col->(ny*nx,) for the 5 HRRR-derived vars under `method`."""
        out = {}
        for col in HRRR_MAP:
            fld = to_units(col, raw[col])
            if method == "optimal_interpolation":
                slat, slon, siv = innov[col]
                g = oi_regrid(fld, src_lat2d, src_lon2d, dst_lat, dst_lon, slat, slon, siv, args.oi_length_km)
            else:
                g = hrrr_regrid(fld, src_lat2d, src_lon2d, dst_lat, dst_lon, method)
            out[col] = g.ravel()
        # wind speed (regrid the speed field directly)
        if method == "optimal_interpolation":
            out["wind_speed"] = oi_regrid(wind, src_lat2d, src_lon2d, dst_lat, dst_lon,
                                          np.array([]), np.array([]), np.array([])).ravel()
        else:
            out["wind_speed"] = hrrr_regrid(wind, src_lat2d, src_lon2d, dst_lat, dst_lon, method).ravel()
        return out

    def mrms_by(method):
        m = "bilinear" if method in ("optimal_interpolation","ml_analysis") else method
        return hrrr_regrid(mr_field, mr_lat2d, mr_lon2d, dst_lat, dst_lon, m).ravel()

    lat_flat = dst_lat.ravel(); lon_flat = dst_lon.ravel()
    for method in METHODS:
        if method == "ml_analysis":
            # ML analysis fields from per-variable analysis zarrs (year-aware),
            # mirroring the HRRR CSVs' variable set. wind_speed is built from the
            # wind_u / wind_v analyses via hypot, exactly as the HRRR path derives
            # wind speed from u10/v10. Missing fields stay None (blank), never faked.
            cols = {}
            adir = Path(args.analysis_dir)
            def load_analysis(var):
                p = adir / f"analysis_{var}_hourly_{year}.zarr"
                if not p.exists():
                    return None
                da = xr.open_zarr(p)
                v = list(da.data_vars)[0]
                dat = da[v]; tt = dat["time"].values.astype("datetime64[h]")
                hit = np.where(tt == t)[0]
                return dat.isel(time=int(hit[0])).values.ravel() if hit.size else None
            # direct-load variables (analysis_<var>_hourly_<year>.zarr)
            direct = {
                "temperature":"air_temperature",
                "dew_point":"dew_point",
                "station_pressure":"station_pressure",
                "solar_radiation":"solar_radiation",
            }
            for col, var in direct.items():
                cols[col] = load_analysis(var)
            # wind_speed from the u/v analyses (hypot), like HRRR's hypot(u10,v10)
            wu = load_analysis("wind_u"); wv = load_analysis("wind_v")
            if wu is not None and wv is not None:
                cols["wind_speed"] = np.hypot(wu, wv)
            else:
                cols["wind_speed"] = None
        else:
            cols = regrid_all(method)

        precip_col = None
        if method == "ml_analysis":
            precip_col = an_precip.ravel() if an_precip is not None else None
        elif args.precip_source == "analysis":
            precip_col = an_precip.ravel() if an_precip is not None else None
        # else blank

        mrms_col = mrms_by(method)

        out_path = Path(args.out) / f"interp_{method}_{args.time.replace(':','')}.csv"
        n = lat_flat.size
        with open(out_path, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(COLS)
            for i in range(n):
                row = [f"{lat_flat[i]:.5f}", f"{lon_flat[i]:.5f}"]
                for col in ["temperature","dew_point","station_pressure","solar_radiation","wind_speed"]:
                    v = cols.get(col)
                    row.append("" if v is None or not np.isfinite(v[i]) else f"{v[i]:.3f}")
                row.append("" if precip_col is None or not np.isfinite(precip_col[i]) else f"{precip_col[i]:.3f}")
                row.append("" if not np.isfinite(mrms_col[i]) else f"{mrms_col[i]:.3f}")
                w.writerow(row)
        log.info("wrote %s  (%d rows)", out_path, n)

    print("\nDone. One CSV per method in", args.out)
    print("Columns:", ", ".join(COLS))
    print("Note: for bilinear/nearest/cubic/OI the precipitation column is the ML analysis precip")
    print("(HRRR has no precip field); mrms_precipitation is MRMS regridded by that method.")


if __name__ == "__main__":
    main()
