#!/usr/bin/env python
"""
make_combined_csv.py
====================

Write ONE combined CSV per date containing, for every grid cell on the tight
Kentucky crop, the ML analysis and all EIGHT interpolation methods for each
requested variable, as columns:

    latitude, longitude,
    <var>_ml, <var>_bilinear, <var>_nearest, <var>_idw, <var>_linear,
    <var>_rbf, <var>_linear_rbf, <var>_oi, <var>_kriging,
    ... (repeated per variable) ...
    precip_mrms          (only if precip is among the variables)

Methods, three families (same as generate_ky_crop_figures.py):
  HRRR-regrid : bilinear, nearest        (regrid the HRRR field)
  obs-interp  : idw, linear, rbf, linear_rbf, oi, kriging  (interpolate stations)

Everything is a slice of the native 500 m grid cropped to KY bounds + --margin,
so all columns are cell-aligned. Missing sources leave blank cells (never faked).

Run:
  python scripts/make_combined_csv.py --time '2025-05-08T21' \
      --variables air_temperature dew_point station_pressure solar_radiation \
                  wind_speed precip
"""

from __future__ import annotations
import argparse, csv, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("combined_csv")

# reuse the crop + field machinery from the KY-crop figure script
from generate_ky_crop_figures import (
    ALL_METHODS, HRRR_METHODS, HRRR_FIELD, KY_LAT_MIN, KY_LAT_MAX, KY_LON_MIN, KY_LON_MAX,
    crop_indices, _oi, _krige)

ANALYSIS_DIR = ROOT / "outputs" / "precip_analysis"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
MRMS_DIR = ROOT / "data" / "cache" / "mrms"
OUT_DIR = ROOT / "outputs" / "interp_csvs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True)
    ap.add_argument("--variables", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    import xarray as xr
    from src.utils.grid import GridSpec
    from make_interp_csvs import hrrr_regrid
    from interp_mesonet_obs import station_values_from_dataset, idw as obs_idw

    methods = [m for m in args.methods if m in ALL_METHODS]
    t = np.datetime64(args.time, "h"); year = int(str(t)[:4]); tag = args.time.replace(":", "")

    g = GridSpec(); ny, nx = g.shape
    XX, YY = np.meshgrid(g.x_coords, g.y_coords)
    LON, LAT = g.xy_to_lonlat(XX.ravel(), YY.ravel())
    LON = LON.reshape(ny, nx); LAT = LAT.reshape(ny, nx)
    r0, r1, c0, c1 = crop_indices(LAT, LON, args.margin)
    lat2d = LAT[r0:r1, c0:c1]; lon2d = LON[r0:r1, c0:c1]
    cy, cx = lat2d.shape
    log.info("KY crop %dx%d (rows %d:%d cols %d:%d)", cy, cx, r0, r1, c0, c1)

    hz = xr.open_zarr(HRRR_ZARR); hz_t = hz["time"].values.astype("datetime64[h]")
    hz_idx = {tt: i for i, tt in enumerate(hz_t)}
    src_lat = hz["lat"].values if "lat" in hz else hz["latitude"].values
    src_lon = hz["lon"].values if "lon" in hz else hz["longitude"].values
    if src_lat.ndim == 1:
        src_lon2d, src_lat2d = np.meshgrid(src_lon, src_lat)
    else:
        src_lat2d, src_lon2d = src_lat, src_lon

    def load_ml(var):
        def one(v):
            p = ANALYSIS_DIR / (f"precip_analysis_hourly_{year}.zarr" if v == "precip"
                                else f"analysis_{v}_hourly_{year}.zarr")
            if not p.exists(): return None
            da = xr.open_zarr(p); nm = list(da.data_vars)[0]; dat = da[nm]
            tt = dat["time"].values.astype("datetime64[h]"); hit = np.where(tt == t)[0]
            return dat.isel(time=int(hit[0])).values if hit.size else None
        full = (np.hypot(one("wind_u"), one("wind_v"))
                if var == "wind_speed" and one("wind_u") is not None and one("wind_v") is not None
                else one(var))
        return full[r0:r1, c0:c1] if full is not None else None

    def hrrr_field(var, method):
        if t not in hz_idx: return None
        ii = hz_idx[t]
        if var == "wind_speed":
            fld = np.hypot(hz["u10"].isel(time=ii).values.astype(np.float64),
                           hz["v10"].isel(time=ii).values.astype(np.float64))
        else:
            hf = HRRR_FIELD.get(var)
            if hf is None: return None
            fld = hz[hf].isel(time=ii).values.astype(np.float64)
            if var in ("air_temperature", "dew_point"): fld = fld - 273.15
            elif var == "station_pressure": fld = fld / 100.0
        return hrrr_regrid(fld, src_lat2d, src_lon2d, lat2d, lon2d, method)

    def obs_field(var, method):
        try:
            lon, lat, val = station_values_from_dataset(str(t), var)
        except SystemExit:
            return None
        good = np.isfinite(val) & np.isfinite(lon) & np.isfinite(lat)
        lon, lat, val = lon[good], lat[good], val[good]
        if val.size < 3: return None
        glon = lon2d.ravel(); glat = lat2d.ravel()
        if method == "idw":
            return obs_idw(lon, lat, val, glon, glat).reshape(cy, cx)
        if method == "linear":
            from scipy.interpolate import griddata
            f = griddata(np.column_stack([lon, lat]), val, (glon, glat), method="linear")
            return np.where(np.isfinite(f), f, obs_idw(lon, lat, val, glon, glat)).reshape(cy, cx)
        if method in ("rbf", "linear_rbf"):
            from scipy.interpolate import RBFInterpolator
            latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc))
            kern = "thin_plate_spline" if method == "rbf" else "linear"
            rbf = RBFInterpolator(np.column_stack([lon*sx, lat]), val, kernel=kern, smoothing=1e-3)
            return rbf(np.column_stack([glon*sx, glat])).reshape(cy, cx)
        if method == "oi":
            return _oi(lon, lat, val, glon, glat).reshape(cy, cx)
        if method == "kriging":
            return _krige(lon, lat, val, glon, glat).reshape(cy, cx)

    def method_field(var, method):
        return hrrr_field(var, method) if method in HRRR_METHODS else obs_field(var, method)

    def load_mrms():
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
        return f[ri, ci].reshape(cy, cx)

    # ---- assemble columns ----
    columns = ["latitude", "longitude"]
    data = {"latitude": lat2d.ravel(), "longitude": lon2d.ravel()}
    for var in args.variables:
        ml = load_ml(var)
        col = f"{var}_ml"; columns.append(col)
        data[col] = ml.ravel() if ml is not None else None
        for m in methods:
            f = method_field(var, m)
            col = f"{var}_{m}"; columns.append(col)
            data[col] = f.ravel() if f is not None else None
            log.info("  %s %-12s: %s", var, m, "ok" if f is not None else "MISSING")
        if var == "precip":
            mr = load_mrms(); col = "precip_mrms"; columns.append(col)
            data[col] = mr.ravel() if mr is not None else None

    # ---- write ----
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) / f"combined_interp_{tag}.csv"
    ncell = lat2d.size
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(columns)
        for i in range(ncell):
            row = []
            for cname in columns:
                v = data[cname]
                if v is None:
                    row.append("")
                elif cname in ("latitude", "longitude"):
                    row.append(f"{v[i]:.5f}")
                else:
                    row.append("" if not np.isfinite(v[i]) else f"{v[i]:.4f}")
            w.writerow(row)
    log.info("wrote %s  (%d rows x %d cols)", out_path, ncell, len(columns))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
