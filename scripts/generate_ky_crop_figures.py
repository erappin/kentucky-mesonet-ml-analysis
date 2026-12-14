#!/usr/bin/env python
"""
generate_ky_crop_figures.py
===========================

Full fields and ML-minus-method difference fields for EIGHT interpolation methods,
rendered as colorfill contours on a TIGHT crop of the native 500 m grid that just
encompasses Kentucky (state bounds + a small margin, default 0.2 degrees), instead
of the wide multi-state buffer of the full GridSpec() grid.

The crop is an index slice of the SAME native grid, so the ML analysis, the HRRR
cube, MRMS, and the on-the-fly obs interpolations all stay cell-aligned; nothing is
reprojected, only sliced to the Kentucky bounding box.

Eight methods, three families:
  HRRR-regrid (regrid the HRRR covariate field):   bilinear, nearest
  obs-interp  (interpolate the station obs):        idw, linear, rbf, linear_rbf,
                                                     oi, kriging
Each method's field is compared against the ML analysis on the cropped grid.

Outputs (individual PDFs) to outputs/ky_crop_figures/:
  fig_field_<var>_<method>_<time>.pdf   full field (shared per-variable range)
  fig_field_<var>_ml_<time>.pdf         the ML analysis field
  fig_field_precip_mrms_<time>.pdf      MRMS (precip only)
  fig_diff_<var>_ml-<method>_<time>.pdf ML minus method (shared symmetric range)

Run:
  python scripts/generate_ky_crop_figures.py --time '2025-05-08T21' \
      --variables air_temperature dew_point station_pressure solar_radiation \
                  wind_speed precip
  python scripts/generate_ky_crop_figures.py --time '2025-05-08T21' \
      --variables air_temperature --margin 0.2 --methods idw kriging bilinear
"""

from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("ky_crop")

try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k): return None

ANALYSIS_DIR = ROOT / "outputs" / "precip_analysis"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
MRMS_DIR = ROOT / "data" / "cache" / "mrms"
OUT_DIR = ROOT / "outputs" / "ky_crop_figures"

# Kentucky state bounding box (deg); the crop is KY bounds + --margin.
KY_LAT_MIN, KY_LAT_MAX = 36.497, 39.147
KY_LON_MIN, KY_LON_MAX = -89.571, -81.965

ALL_METHODS = ["bilinear", "nearest", "idw", "linear", "rbf", "linear_rbf", "oi", "kriging"]
HRRR_METHODS = {"bilinear", "nearest"}
OBS_METHODS = {"idw", "linear", "rbf", "linear_rbf", "oi", "kriging"}
LABEL = {"bilinear":"Bilinear (HRRR)","nearest":"Nearest-neighbor (HRRR)",
         "idw":"IDW (obs)","linear":"Linear/Delaunay (obs)","rbf":"TPS-RBF (obs)",
         "linear_rbf":"Linear-RBF (obs)","oi":"Optimal interpolation (obs)","kriging":"Kriging (obs)"}
UNITS = {"air_temperature":"\u00b0C","dew_point":"\u00b0C","station_pressure":"hPa",
         "solar_radiation":"W m\u207b\u00b2","wind_speed":"m s\u207b\u00b9","precip":"mm","relative_humidity":"%"}
HRRR_FIELD = {"air_temperature":"t2m","dew_point":"d2m","station_pressure":"sp","solar_radiation":"dswrf"}
SEQ_CMAP = {"air_temperature":"RdYlBu_r","dew_point":"YlGnBu","station_pressure":"viridis",
            "solar_radiation":"inferno","wind_speed":"cividis","precip":"Blues","relative_humidity":"BrBG"}


def crop_indices(lat2d, lon2d, margin):
    """Row/col slice of the native grid covering KY bounds + margin."""
    latmin, latmax = KY_LAT_MIN - margin, KY_LAT_MAX + margin
    lonmin, lonmax = KY_LON_MIN - margin, KY_LON_MAX + margin
    inside = (lat2d >= latmin) & (lat2d <= latmax) & (lon2d >= lonmin) & (lon2d <= lonmax)
    rows = np.where(inside.any(axis=1))[0]
    cols = np.where(inside.any(axis=0))[0]
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    return r0, r1, c0, c1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True)
    ap.add_argument("--variables", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS,
                    help="subset of the 8 methods (default all)")
    ap.add_argument("--margin", type=float, default=0.2, help="degrees added around KY bounds")
    ap.add_argument("--levels", type=int, default=21)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    import xarray as xr
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.utils.grid import GridSpec
    from make_interp_csvs import hrrr_regrid
    from interp_mesonet_obs import station_values_from_dataset, idw as obs_idw

    methods = [m for m in args.methods if m in ALL_METHODS]
    t = np.datetime64(args.time, "h"); year = int(str(t)[:4]); tag = args.time.replace(":", "")

    # full native grid, then crop indices
    g = GridSpec(); ny, nx = g.shape
    XX, YY = np.meshgrid(g.x_coords, g.y_coords)
    LON, LAT = g.xy_to_lonlat(XX.ravel(), YY.ravel())
    LON = LON.reshape(ny, nx); LAT = LAT.reshape(ny, nx)
    r0, r1, c0, c1 = crop_indices(LAT, LON, args.margin)
    lat2d = LAT[r0:r1, c0:c1]; lon2d = LON[r0:r1, c0:c1]
    cy, cx = lat2d.shape
    log.info("crop: native %dx%d -> KY %dx%d  (rows %d:%d cols %d:%d, margin %.2f deg)",
             ny, nx, cy, cx, r0, r1, c0, c1, args.margin)
    log.info("crop bounds: lat %.2f..%.2f  lon %.2f..%.2f",
             lat2d.min(), lat2d.max(), lon2d.min(), lon2d.max())

    # HRRR cube handles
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
        if var == "wind_speed":
            u = one("wind_u"); v = one("wind_v")
            full = np.hypot(u, v) if (u is not None and v is not None) else None
        else:
            full = one(var)
        return full[r0:r1, c0:c1] if full is not None else None

    def hrrr_field(var, method):
        if t not in hz_idx: return None
        ii = hz_idx[t]
        if var == "wind_speed":
            u = hz["u10"].isel(time=ii).values.astype(np.float64)
            v = hz["v10"].isel(time=ii).values.astype(np.float64)
            fld = np.hypot(u, v)
        else:
            hf = HRRR_FIELD.get(var)
            if hf is None: return None
            fld = hz[hf].isel(time=ii).values.astype(np.float64)
            if var in ("air_temperature", "dew_point"): fld = fld - 273.15
            elif var == "station_pressure": fld = fld / 100.0
        # regrid onto the CROPPED cell centers directly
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
            fill = obs_idw(lon, lat, val, glon, glat)
            return np.where(np.isfinite(f), f, fill).reshape(cy, cx)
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

    def load_mrms(var):
        if var != "precip": return None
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

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)

    for var in args.variables:
        units = UNITS.get(var, ""); cmap = SEQ_CMAP.get(var, "viridis")
        ml = load_ml(var)
        fields = {m: method_field(var, m) for m in methods}
        mrms = load_mrms(var)
        # shared field range
        pool = [f[np.isfinite(f)] for f in ([ml, mrms] + list(fields.values()))
                if f is not None and np.isfinite(f).any()]
        if pool:
            allv = np.concatenate(pool); vmin, vmax = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
            if var in ("precip", "solar_radiation", "wind_speed"): vmin = 0.0
        else:
            vmin, vmax = 0.0, 1.0
        _contour(outdir/f"fig_field_{var}_ml_{tag}.pdf", ml, lat2d, lon2d,
                 f"{var} \u2014 ML analysis \u2014 {args.time}", f"{var} ({units})", cmap, vmin, vmax, args.levels, plt)
        for m in methods:
            _contour(outdir/f"fig_field_{var}_{m}_{tag}.pdf", fields[m], lat2d, lon2d,
                     f"{var} \u2014 {LABEL[m]} \u2014 {args.time}", f"{var} ({units})", cmap, vmin, vmax, args.levels, plt)
        if mrms is not None:
            _contour(outdir/f"fig_field_precip_mrms_{tag}.pdf", mrms, lat2d, lon2d,
                     f"precip \u2014 MRMS \u2014 {args.time}", f"precip ({units})", cmap, vmin, vmax, args.levels, plt)
        # differences (shared symmetric range)
        if ml is not None:
            diffs = {m: ml - fields[m] for m in methods if fields[m] is not None}
            if diffs:
                alld = np.concatenate([d[np.isfinite(d)] for d in diffs.values()])
                lim = max(float(np.nanpercentile(np.abs(alld), 99)), 1e-6)
                for m, d in diffs.items():
                    md = float(np.nanmean(d)); rd = float(np.sqrt(np.nanmean(d**2)))
                    _contour(outdir/f"fig_diff_{var}_ml-{m}_{tag}.pdf", d, lat2d, lon2d,
                             f"{var} \u2014 ML \u2212 {LABEL[m]} \u2014 {args.time}\nmean {md:+.2f}, rms {rd:.2f} {units}",
                             f"difference ({units})", "RdBu_r", -lim, lim, args.levels, plt)
        log.info("%s done (%d methods)", var, len(methods))

    log.info("wrote figures to %s", outdir)
    print("wrote figures to", outdir)


def _oi(lon, lat, val, glon, glat, length_km=60.0):
    bg = float(np.nanmean(val)); L = length_km*1000.0
    mperdeg = 111_320.0; latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc))*mperdeg
    stx = lon*sx; sty = lat*mperdeg; innov = val - bg
    dxx = stx[:, None]-stx[None, :]; dyy = sty[:, None]-sty[None, :]
    Css = np.exp(-(dxx**2+dyy**2)/(2*L*L)) + 1e-3*np.eye(len(stx))
    wts = np.linalg.solve(Css, innov)
    gx = glon*sx; gy = glat*mperdeg; corr = np.zeros(gx.shape); CH = 100_000
    for i in range(0, gx.size, CH):
        gxx = gx[i:i+CH][:, None]-stx[None, :]; gyy = gy[i:i+CH][:, None]-sty[None, :]
        corr[i:i+CH] = np.exp(-(gxx**2+gyy**2)/(2*L*L)) @ wts
    return bg + corr


def _krige(lon, lat, val, glon, glat):
    from scipy.optimize import curve_fit
    mperdeg = 111_320.0; latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc))*mperdeg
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
    gx = glon*sx; gy = glat*mperdeg; out = np.empty(gx.shape); CH = 50_000
    for i in range(0, gx.size, CH):
        gxx = gx[i:i+CH][:, None]-stx[None, :]; gyy = gy[i:i+CH][:, None]-sty[None, :]
        gd = np.hypot(gxx, gyy)
        rhs = np.empty((gd.shape[0], n+1)); rhs[:, :n] = cov(gd); rhs[:, n] = 1.0
        wfull = rhs @ Kinv; out[i:i+CH] = wfull[:, :n] @ val
    return np.clip(out, val.min()-abs(val.min())*0.1-1, val.max()+abs(val.max())*0.1+1)


def _contour(path, field, lat2d, lon2d, title, cbar, cmap, vmin, vmax, levels, plt):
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


if __name__ == "__main__":
    main()
