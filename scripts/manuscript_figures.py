#!/usr/bin/env python
"""
manuscript_figures.py
=====================

ONE script for all the Part A comparison figures, CSVs, and tables, using SIX
methods in two families:

  HRRR baseline (1):
      hrrr  (HRRR at native resolution; the covariate cube is already on the
             500 m ML grid, so "regridding" it is a direct crop slice, and
             bilinear/nearest/cubic regridding would all be identical - hence a
             single HRRR baseline rather than several regridding variants)
  obs-interp (5): interpolate the 82 station observations to 500 m
      idw, linear (Delaunay + IDW hull fill), linear_rbf, tps_rbf, kriging

The ML analysis (which uses BOTH HRRR and observations) is differenced against
each. ML-minus-HRRR shows what the framework adds over the HRRR field;
ML-minus-(the five obs methods) shows what it adds over pure station interpolation.

Everything renders on the tight Kentucky crop (KY bounds + --margin, default 0.2)
of the native 500 m grid, cell-aligned, no reprojection.

Modes:
  --mode days   Seasonal daily snapshots for one or more hours: field figures
                (ML + 7 methods, +MRMS for precip), ML-minus-method difference
                figures, one combined CSV per date, and a summary table.
  --mode year   Yearly aggregate across all hours at --stride: per-method
                time-mean / temporal-spread / RMSE figures and a summary table.

Variables default to the manuscript's SEVEN compared variables:
  air_temperature, dew_point, station_pressure, solar_radiation, wind_u, wind_v,
  precip  (relative_humidity and wind_direction held out, per Section 2h).

Run (daily snapshots for the 4 case-study dates):
  python scripts/manuscript_figures.py --mode days \
      --dates 2025-02-07T00 2025-05-08T21 2025-08-20T21 2025-09-25T03

Run (2025 yearly aggregate, cached, stride-1):
  python scripts/manuscript_figures.py --mode year --year 2025 --stride 1 --cached
"""

from __future__ import annotations
import argparse, csv, logging, sys
from pathlib import Path
import numpy as np

# Raise the open-file soft limit: zarr stores are backed by many chunk files and
# reading a full year across variables can transiently open a lot of them. Bump
# the soft limit toward the hard limit so chunk reads do not hit "Too many open
# files" (Errno 24). Best-effort; harmless if it cannot be raised.
try:
    import resource
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(_soft, min(_hard, 8192)), _hard))
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("manuscript_figs")

try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k): return None


def _ky_polygons():
    """Recover the Kentucky boundary vertices by drawing onto a throwaway axes and
    reading the geometry back. This works whatever draw_ky does internally (Line2D,
    LineCollection or Patch) and avoids depending on its implementation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(); ax = fig.add_subplot(111)
    try:
        draw_ky(ax)
    except Exception:
        plt.close(fig); return []
    polys = []
    for ln in ax.get_lines():
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if x.size >= 3:
            polys.append(np.column_stack([x, y]))
    for coll in list(ax.collections):
        try:
            for p in coll.get_paths():
                v = np.asarray(p.vertices, float)
                if v.shape[0] >= 3:
                    polys.append(v)
        except Exception:
            pass
    for patch in list(ax.patches):
        try:
            v = np.asarray(patch.get_path().vertices, float)
            if v.shape[0] >= 3:
                polys.append(v)
        except Exception:
            pass
    plt.close(fig)
    return polys


def ky_mask(lat2d, lon2d):
    """Boolean mask, True for cells inside the Kentucky boundary.

    The analysis crop is Kentucky's bounding box plus a margin, taken as a
    rectangular slice of a ROTATED Lambert grid, so a large share of its cells lie
    outside the state, concentrated in the corners. All 86 stations are inside
    Kentucky, so every observation interpolator EXTRAPOLATES over that buffer and a
    full-crop domain mean is dominated by extrapolation rather than by interpolation
    skill. Statistics for the paper should be reported over this mask."""
    polys = _ky_polygons()
    if not polys:
        return None
    from matplotlib.path import Path
    pts = np.column_stack([lon2d.ravel(), lat2d.ravel()])
    inside = np.zeros(pts.shape[0], bool)
    for poly in polys:
        try:
            inside |= Path(poly).contains_points(pts)
        except Exception:
            pass
    m = inside.reshape(lat2d.shape)
    return m if m.any() else None


def _stats(arr, mask):
    """(full-crop mean, Kentucky-masked mean) of a per-cell field."""
    full = float(np.nanmean(arr))
    if mask is None:
        return full, float("nan")
    sub = arr[mask]
    return full, (float(np.nanmean(sub)) if np.isfinite(sub).any() else float("nan"))

ANALYSIS_DIR = ROOT / "outputs" / "precip_analysis"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
MRMS_DIR = ROOT / "data" / "cache" / "mrms"
OUT_DIR = ROOT / "outputs" / "manuscript_figures"

HRRR_METHODS = ["hrrr"]
OBS_METHODS = ["idw", "linear", "linear_rbf", "tps_rbf", "kriging"]
ALL_METHODS = HRRR_METHODS + OBS_METHODS
FAMILY = {m: "HRRR" for m in HRRR_METHODS}
FAMILY.update({m: "obs" for m in OBS_METHODS})
LABEL = {
    "hrrr": "HRRR at native resolution",
    "idw": "Inverse-distance weighting of observations",
    "linear": "Linear (Delaunay) interpolation of observations",
    "linear_rbf": "Linear-kernel RBF of observations",
    "tps_rbf": "Thin-plate-spline RBF of observations",
    "kriging": "Ordinary kriging of observations",
}
SHORT = {
    "hrrr": "HRRR",
    "idw": "IDW (obs)", "linear": "Linear (obs)", "linear_rbf": "Linear-RBF (obs)",
    "tps_rbf": "TPS-RBF (obs)", "kriging": "Kriging (obs)",
}
MANUSCRIPT_VARS = ["air_temperature", "dew_point", "station_pressure",
                   "solar_radiation", "wind_u", "wind_v", "precip"]
UNITS = {"air_temperature": "\u00b0C", "dew_point": "\u00b0C", "station_pressure": "hPa",
         "solar_radiation": "W m\u207b\u00b2", "wind_u": "m s\u207b\u00b9", "wind_v": "m s\u207b\u00b9",
         "precip": "mm", "relative_humidity": "%"}
FIELD_CMAP = {"air_temperature": "RdYlBu_r", "dew_point": "YlGnBu", "station_pressure": "viridis",
              "solar_radiation": "inferno", "wind_u": "RdBu_r", "wind_v": "RdBu_r", "precip": "Blues"}
HRRR_FIELD = {"air_temperature": "t2m", "dew_point": "d2m", "station_pressure": "sp",
              "solar_radiation": "dswrf"}
KY_LAT_MIN, KY_LAT_MAX = 36.497, 39.147
KY_LON_MIN, KY_LON_MAX = -89.571, -81.965


class Welford:
    def __init__(self, shape):
        self.n = np.zeros(shape); self.mean = np.zeros(shape); self.M2 = np.zeros(shape)
    def update(self, x):
        g = np.isfinite(x); self.n[g] += 1
        d = np.where(g, x - self.mean, 0.0); self.mean += np.where(g, d / np.maximum(self.n, 1), 0.0)
        d2 = np.where(g, x - self.mean, 0.0); self.M2 += d * d2
    def finalize(self):
        mean = np.where(self.n > 0, self.mean, np.nan)
        var = np.where(self.n > 1, self.M2 / np.maximum(self.n - 1, 1), np.nan)
        return mean, np.sqrt(var)


def crop_indices(lat2d, lon2d, margin):
    latmin, latmax = KY_LAT_MIN - margin, KY_LAT_MAX + margin
    lonmin, lonmax = KY_LON_MIN - margin, KY_LON_MAX + margin
    inside = (lat2d >= latmin) & (lat2d <= latmax) & (lon2d >= lonmin) & (lon2d <= lonmax)
    rows = np.where(inside.any(axis=1))[0]; cols = np.where(inside.any(axis=0))[0]
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def _idw(lon, lat, val, glon, glat, power=2.0):
    mperdeg = 111_320.0; latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc)) * mperdeg
    stx = lon * sx; sty = lat * mperdeg; gx = glon * sx; gy = glat * mperdeg
    out = np.empty(gx.shape); CH = 200_000
    for i in range(0, gx.size, CH):
        dx = gx[i:i+CH][:, None] - stx[None, :]; dy = gy[i:i+CH][:, None] - sty[None, :]
        d = np.hypot(dx, dy); w = 1.0 / np.maximum(d, 1.0) ** power
        out[i:i+CH] = (w * val).sum(1) / w.sum(1)
    return out


def _linear(lon, lat, val, glon, glat):
    from scipy.interpolate import griddata
    f = griddata(np.column_stack([lon, lat]), val, (glon, glat), method="linear")
    return np.where(np.isfinite(f), f, _idw(lon, lat, val, glon, glat))


def _rbf(lon, lat, val, glon, glat, kernel):
    from scipy.interpolate import RBFInterpolator
    latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc))
    r = RBFInterpolator(np.column_stack([lon * sx, lat]), val, kernel=kernel, smoothing=1e-3)
    return r(np.column_stack([glon * sx, glat]))


def _kriging(lon, lat, val, glon, glat):
    from scipy.optimize import curve_fit
    mperdeg = 111_320.0; latc = float(np.nanmean(glat)); sx = np.cos(np.deg2rad(latc)) * mperdeg
    stx = lon * sx; sty = lat * mperdeg; n = len(val)
    dist = np.hypot(stx[:, None] - stx[None, :], sty[:, None] - sty[None, :])
    semi = 0.5 * (val[:, None] - val[None, :]) ** 2
    iu = np.triu_indices(n, k=1); dd = dist[iu]; ss = semi[iu]
    maxlag = np.percentile(dd, 90); nb = 15; edges = np.linspace(0, maxlag, nb + 1)
    centers, gamma = [], []
    for bi in range(nb):
        sel = (dd >= edges[bi]) & (dd < edges[bi+1])
        if sel.sum() >= 5:
            centers.append(0.5*(edges[bi]+edges[bi+1])); gamma.append(ss[sel].mean())
    centers = np.array(centers); gamma = np.array(gamma)
    def em(h, nug, sill, rng): return nug + sill * (1 - np.exp(-h / np.maximum(rng, 1)))
    vv = float(np.var(val))
    try:
        popt, _ = curve_fit(em, centers, gamma, p0=[0.1*vv, 0.9*vv, max(maxlag/3, 1e3)],
                            maxfev=10000, bounds=([0, 0, 1e3], [vv*2, vv*3, maxlag]))
        nug, sill, rng = popt
    except Exception:
        nug, sill, rng = 0.1*vv, 0.9*vv, max(maxlag/3, 1e3)
    def cov(h): return (nug + sill) - em(h, nug, sill, rng)
    K = np.zeros((n+1, n+1)); K[:n, :n] = cov(dist); K[:n, n] = 1; K[n, :n] = 1
    Kinv = np.linalg.pinv(K)
    gx = glon * sx; gy = glat * mperdeg; out = np.empty(gx.shape); CH = 50_000
    for i in range(0, gx.size, CH):
        gd = np.hypot(gx[i:i+CH][:, None] - stx[None, :], gy[i:i+CH][:, None] - sty[None, :])
        rhs = np.empty((gd.shape[0], n+1)); rhs[:, :n] = cov(gd); rhs[:, n] = 1.0
        wfull = rhs @ Kinv; out[i:i+CH] = wfull[:, :n] @ val
    return np.clip(out, val.min()-abs(val.min())*0.1-1, val.max()+abs(val.max())*0.1+1)


def obs_interp(method, lon, lat, val, glon, glat):
    good = np.isfinite(val) & np.isfinite(lon) & np.isfinite(lat)
    lon, lat, val = lon[good], lat[good], val[good]
    if val.size < 3:
        return None
    if method == "idw": return _idw(lon, lat, val, glon, glat)
    if method == "linear": return _linear(lon, lat, val, glon, glat)
    if method == "linear_rbf": return _rbf(lon, lat, val, glon, glat, "linear")
    if method == "tps_rbf": return _rbf(lon, lat, val, glon, glat, "thin_plate_spline")
    if method == "kriging": return _kriging(lon, lat, val, glon, glat)
    raise ValueError(method)


def contour(path, field, lat2d, lon2d, title, cbar, cmap, vmin, vmax, levels, plt):
    fig = plt.figure(figsize=(9.0, 7.2)); ax = fig.add_subplot(111)
    if field is None or not np.isfinite(field).any():
        ax.text(0.5, 0.5, title + "\n\n(source not available)", ha="center", va="center",
                fontsize=11, color="#a33", transform=ax.transAxes,
                bbox=dict(boxstyle="round", fc="#fdf0f0", ec="#a33"))
        ax.set_xticks([]); ax.set_yticks([]); fig.savefig(path, dpi=140); plt.close(fig); return
    # Guard against a degenerate range (constant/near-constant field, or pooled
    # percentiles that collapse): matplotlib requires strictly increasing levels,
    # so nudge vmin/vmax apart when they are equal or inverted.
    vmin = float(vmin); vmax = float(vmax)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        c = vmin if np.isfinite(vmin) else 0.0
        pad = max(abs(c) * 1e-3, 1e-6)
        vmin, vmax = c - pad, c + pad
    lv = np.linspace(vmin, vmax, levels)
    cf = ax.contourf(lon2d, lat2d, field, levels=lv, cmap=cmap, extend="both")
    ax.contour(lon2d, lat2d, field, levels=lv[::4], colors="k", linewidths=0.25, alpha=0.35)
    draw_ky(ax, color="0.1", lw=1.0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("longitude (\u00b0)"); ax.set_ylabel("latitude (\u00b0)")
    ax.set_aspect("equal", adjustable="box")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04); cb.set_label(cbar, fontsize=10)
    plt.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["days", "year"], required=True)
    ap.add_argument("--dates", nargs="+", default=["2025-05-08T21"])
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--grid-stride", type=int, default=1,
                    help="year mode only: subsample every Nth grid cell. Domain-mean "
                         "aggregate stats are invariant to this, but it cuts per-hour "
                         "cost ~N^2 (2 or 3 recommended for the full-year run).")
    ap.add_argument("--variables", nargs="+", default=MANUSCRIPT_VARS)
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--levels", type=int, default=21)
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    import xarray as xr
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.utils.grid import GridSpec
    from make_interp_csvs import hrrr_regrid
    from interp_mesonet_obs import station_values_from_dataset

    methods = [m for m in args.methods if m in ALL_METHODS]
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)

    g = GridSpec(); ny0, nx0 = g.shape
    XX, YY = np.meshgrid(g.x_coords, g.y_coords)
    LON, LAT = g.xy_to_lonlat(XX.ravel(), YY.ravel())
    LON = LON.reshape(ny0, nx0); LAT = LAT.reshape(ny0, nx0)
    r0, r1, c0, c1 = crop_indices(LAT, LON, args.margin)
    # spatial subsampling for --mode year: domain-mean aggregate statistics are
    # invariant to grid coarsening (subsampling cells does not change a domain
    # mean over a smooth field), but the cached obs-interp matrices scale with
    # cell count, so coarsening the grid cuts per-hour cost quadratically. Only
    # applied in year mode; day-mode snapshots stay full resolution.
    gstride = args.grid_stride if args.mode == "year" else 1
    rr = np.arange(r0, r1, gstride); cc = np.arange(c0, c1, gstride)
    lat2d = LAT[np.ix_(rr, cc)]; lon2d = LON[np.ix_(rr, cc)]
    ny, nx = lat2d.shape
    glon = lon2d.ravel(); glat = lat2d.ravel()
    log.info("KY crop %dx%d (margin %.2f deg, grid-stride %d); methods: %s",
             ny, nx, args.margin, gstride, ", ".join(methods))

    hz = xr.open_zarr(HRRR_ZARR); hz_t = hz["time"].values.astype("datetime64[h]")
    hz_idx = {t: i for i, t in enumerate(hz_t)}
    src_lat = hz["lat"].values if "lat" in hz else hz["latitude"].values
    src_lon = hz["lon"].values if "lon" in hz else hz["longitude"].values
    if src_lat.ndim == 1:
        src_lon2d, src_lat2d = np.meshgrid(src_lon, src_lat)
    else:
        src_lat2d, src_lon2d = src_lat, src_lon

    # cache opened analysis zarrs (avoids the file-handle leak from reopening).
    _ml_cache = {}
    def _open_analysis(v, year):
        key = (v, year)
        if key not in _ml_cache:
            p = ANALYSIS_DIR / (f"precip_analysis_hourly_{year}.zarr" if v == "precip"
                                else f"analysis_{v}_hourly_{year}.zarr")
            if not p.exists():
                _ml_cache[key] = None
            else:
                da = xr.open_zarr(p)
                nm = list(da.data_vars)[0]
                dat = da[nm]
                tt = dat["time"].values.astype("datetime64[h]")
                _ml_cache[key] = (dat, tt)
        return _ml_cache[key]

    # HRRR regrid was ~4.5 s/call (x2 methods = ~9 s/hour) because scipy griddata
    # re-triangulates the ~1.9M-point HRRR SOURCE grid every call, though the
    # source grid is fixed. Detect the common case where the HRRR cube is already
    # on the native ML grid (same shape) -> "regrid" to the crop is a pure index
    # slice (instant). Otherwise cache the Delaunay triangulation and reuse it.
    _hrrr_same_grid = (src_lat2d.shape == (ny0, nx0))
    _hrrr_tri = {}
    if _hrrr_same_grid:
        log.info("HRRR cube is on the native ML grid; regrid = direct crop slice (no interpolation)")

    def hrrr_regrid_fast(fld, method):
        if _hrrr_same_grid and fld.shape == (ny0, nx0):
            # fld is on the native grid; crop+subsample to the target is a slice
            return fld[np.ix_(rr, cc)]
        # fall back to a cached-triangulation regrid for a genuinely different grid
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        if "pts" not in _hrrr_tri:
            pts = np.column_stack([src_lon2d.ravel(), src_lat2d.ravel()])
            good = np.isfinite(pts).all(1)
            _hrrr_tri["pts"] = pts[good]; _hrrr_tri["good"] = good
            from scipy.spatial import Delaunay
            _hrrr_tri["tri"] = Delaunay(_hrrr_tri["pts"])
            _hrrr_tri["dst"] = np.column_stack([lon2d.ravel(), lat2d.ravel()])
        vals = fld.ravel()[_hrrr_tri["good"]]
        if method == "nearest":
            nn = NearestNDInterpolator(_hrrr_tri["pts"], vals)
            return nn(_hrrr_tri["dst"]).reshape(ny, nx)
        li = LinearNDInterpolator(_hrrr_tri["tri"], vals)
        out = li(_hrrr_tri["dst"])
        nn = NearestNDInterpolator(_hrrr_tri["pts"], vals)
        out = np.where(np.isfinite(out), out, nn(_hrrr_tri["dst"]))
        return out.reshape(ny, nx)

    def load_ml(var, year, t):
        def one(v):
            got = _open_analysis(v, year)
            if got is None: return None
            dat, tt = got
            hit = np.where(tt == t)[0]
            return dat.isel(time=int(hit[0])).values if hit.size else None
        full = one(var)
        return full[np.ix_(rr, cc)] if full is not None else None

    def hrrr_field(var, method, t):
        if t not in hz_idx: return None
        ii = hz_idx[t]
        if var in ("wind_u", "wind_v"):
            key = "u10" if var == "wind_u" else "v10"
            fld = hz[key].isel(time=ii).values.astype(np.float64)
        else:
            hf = HRRR_FIELD.get(var)
            if hf is None: return None
            fld = hz[hf].isel(time=ii).values.astype(np.float64)
            if var in ("air_temperature", "dew_point"): fld = fld - 273.15
            elif var == "station_pressure": fld = fld / 100.0
        return hrrr_regrid_fast(fld, method)

    def obs_field(var, method, t, cached_interp=None):
        if cached_interp is not None:
            key = {"idw": "idw", "linear": "linear", "linear_rbf": "linear_rbf",
                   "tps_rbf": "rbf", "kriging": "kriging"}[method]
            return cached_interp(var, key, str(t))
        try:
            lon, lat, val = station_values_from_dataset(str(t), var)
        except SystemExit:
            return None
        f = obs_interp(method, lon, lat, val, glon, glat)
        return f.reshape(ny, nx) if f is not None else None

    def method_field(var, method, t, cached_interp=None):
        return (hrrr_field(var, method, t) if method in HRRR_METHODS
                else obs_field(var, method, t, cached_interp))

    _mrms_cache = {}
    def load_mrms(var, year, t):
        if var != "precip": return None
        if year not in _mrms_cache:
            p = MRMS_DIR / f"mrms_qpe_{year}.nc"
            if not p.exists():
                _mrms_cache[year] = None
            else:
                mr = xr.open_dataset(p)
                _mrms_cache[year] = (mr, mr["time"].values.astype("datetime64[h]"),
                                     mr["latitude"].values, mr["longitude"].values)
        got = _mrms_cache[year]
        if got is None: return None
        mr, mt, mlat, mlon = got
        hit = np.where(mt == t)[0]
        if not hit.size: return None
        f = mr["qpe_01h_mm"].isel(time=int(hit[0])).values.astype(np.float64)
        f = np.where(np.isfinite(f), f, 0.0)
        ri = np.clip(np.searchsorted(-mlat, -glat), 0, mlat.size-1)
        ci = np.clip(np.searchsorted(mlon, glon), 0, mlon.size-1)
        return f[ri, ci].reshape(ny, nx)

    if args.mode == "days":
        table_path = outdir / "snapshot_summary.csv"
        with open(table_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["date", "variable", "method", "family",
                        "domain_mean_diff", "domain_rms_diff", "unit"])
            for dtag in args.dates:
                t = np.datetime64(dtag, "h"); year = int(str(t)[:4]); tag = dtag.replace(":", "")
                log.info("=== date %s ===", dtag)
                csv_cols = {"latitude": glat, "longitude": glon}
                for var in args.variables:
                    units = UNITS.get(var, ""); cmap = FIELD_CMAP.get(var, "viridis")
                    ml = load_ml(var, year, t)
                    fields = {m: method_field(var, m, t) for m in methods}
                    mrms = load_mrms(var, year, t)
                    pool = [f[np.isfinite(f)] for f in ([ml, mrms] + list(fields.values()))
                            if f is not None and np.isfinite(f).any()]
                    if pool:
                        allv = np.concatenate(pool)
                        vmin, vmax = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
                        if var in ("precip", "solar_radiation"): vmin = 0.0
                    else:
                        vmin, vmax = 0.0, 1.0
                    contour(outdir / f"field_{var}_ML-analysis_{tag}.pdf", ml, lat2d, lon2d,
                            f"{var}  -  ML stacked-ensemble analysis\n{dtag} UTC",
                            f"{var} ({units})", cmap, vmin, vmax, args.levels, plt)
                    csv_cols[f"{var}_ml"] = ml.ravel() if ml is not None else np.full(ny*nx, np.nan)
                    for m in methods:
                        fam = FAMILY[m]
                        contour(outdir / f"field_{var}_{m}_{tag}.pdf", fields[m], lat2d, lon2d,
                                f"{var}  -  {LABEL[m]}  [{fam}]\n{dtag} UTC",
                                f"{var} ({units})", cmap, vmin, vmax, args.levels, plt)
                        csv_cols[f"{var}_{m}"] = (fields[m].ravel() if fields[m] is not None
                                                  else np.full(ny*nx, np.nan))
                    if var == "precip" and mrms is not None:
                        contour(outdir / f"field_precip_MRMS_{tag}.pdf", mrms, lat2d, lon2d,
                                f"precipitation  -  MRMS gauge-corrected radar (reference)\n{dtag} UTC",
                                f"precip ({units})", cmap, vmin, vmax, args.levels, plt)
                        csv_cols["precip_mrms"] = mrms.ravel()
                    if ml is not None:
                        diffs = {m: ml - fields[m] for m in methods if fields[m] is not None}
                        if diffs:
                            alld = np.concatenate([d[np.isfinite(d)] for d in diffs.values()])
                            lim = max(float(np.nanpercentile(np.abs(alld), 99)), 1e-6)
                            for m, d in diffs.items():
                                md = float(np.nanmean(d)); rd = float(np.sqrt(np.nanmean(d**2)))
                                fam = FAMILY[m]
                                contour(outdir / f"diff_{var}_ML-minus-{m}_{tag}.pdf", d, lat2d, lon2d,
                                        f"{var}  -  ML minus {LABEL[m]}  [{fam}]\n"
                                        f"{dtag} UTC   domain mean {md:+.2f}, rms {rd:.2f} {units}",
                                        f"ML - {SHORT[m]} ({units})", "RdBu_r", -lim, lim,
                                        args.levels, plt)
                                w.writerow([dtag, var, m, fam, f"{md:.4f}", f"{rd:.4f}", units])
                    log.info("  %s: %d methods done", var, len(methods))
                cpath = outdir / f"combined_{tag}.csv"
                keys = list(csv_cols.keys())
                with open(cpath, "w", newline="") as cf:
                    wr = csv.writer(cf); wr.writerow(keys)
                    for i in range(ny*nx):
                        row = []
                        for k in keys:
                            v = csv_cols[k][i]
                            row.append(f"{v:.5f}" if k in ("latitude", "longitude")
                                       else ("" if not np.isfinite(v) else f"{v:.4f}"))
                        wr.writerow(row)
                log.info("  wrote combined CSV %s", cpath)
        log.info("wrote snapshot summary table %s", table_path)

    else:
        year = args.year
        cached_interp = None
        if args.cached:
            try:
                from interp_mesonet_obs import preload_year_stations
                preload_year_stations(args.variables, year)
                from cached_obs_interp import build_cached_obs_interp
                cached_interp = build_cached_obs_interp(lat2d, lon2d)
                log.info("using cached obs interpolator + station preload")
            except Exception as e:
                log.warning("cache setup failed (%s); using uncached path", e)
        start = np.datetime64(f"{year}-01-01", "h"); end = np.datetime64(f"{year+1}-01-01", "h")
        hours = np.arange(start, end, np.timedelta64(args.stride, "h"), dtype="datetime64[h]")
        rng = f"{year}_s{args.stride}"
        log.info("year aggregate: %d hours (stride %d)", hours.size, args.stride)
        table_path = outdir / f"aggregate_summary_{rng}.csv"
        HEADER = ["variable", "method", "family", "hours",
                  "domain_mean_diff", "domain_mean_spread", "domain_mean_rmse",
                  "ky_mean_diff", "ky_mean_spread", "ky_mean_rmse",
                  "ky_cells", "total_cells", "unit"]

        # Kentucky mask: the crop is a rectangular slice of a rotated Lambert grid, so
        # a large fraction of it is outside the state. All 86 stations are inside, so
        # the obs interpolators extrapolate over the buffer and full-crop means are
        # dominated by that extrapolation. Report both; the masked value is the one
        # the paper's claims should rest on.
        KYMASK = ky_mask(lat2d, lon2d)
        if KYMASK is None:
            log.warning("KY mask unavailable (ky_outline gave no polygon); "
                        "ky_* columns will be NaN and only full-crop stats are usable")
        else:
            log.info("KY mask: %d of %d cells inside Kentucky (%.1f%% of the crop)",
                     int(KYMASK.sum()), KYMASK.size, 100.0 * KYMASK.sum() / KYMASK.size)

        # archive the per-cell arrays so any later question (different mask, subregion,
        # elevation bins) is a cheap re-read instead of another full re-run.
        arrdir = outdir / "arrays"; arrdir.mkdir(exist_ok=True)
        np.save(arrdir / f"lat2d_{rng}.npy", lat2d.astype(np.float32))
        np.save(arrdir / f"lon2d_{rng}.npy", lon2d.astype(np.float32))
        if KYMASK is not None:
            np.save(arrdir / f"kymask_{rng}.npy", KYMASK)

        # Each variable writes its OWN summary file. This is both race-free (with
        # MAXPROC>1 several variable processes run at once) and idempotent: re-running
        # one variable rewrites only that variable's file. The combined table is then
        # rebuilt from every per-variable file present and written atomically.
        #
        # The previous code opened the combined table with mode "w" here, which wiped
        # every other variable's rows whenever a single variable was re-run. That is
        # exactly what a later `--variables precip` run did to a completed full run.
        def _per_var_path(v):
            return outdir / f"aggregate_summary_{rng}_{v}.csv"

        def _rebuild_combined():
            rows = []
            for p in sorted(outdir.glob(f"aggregate_summary_{rng}_*.csv")):
                try:
                    with open(p) as fh:
                        for d in csv.DictReader(fh):
                            rows.append([d.get(k, "") for k in HEADER])
                except Exception as e:
                    log.warning("skipping unreadable %s (%s)", p.name, e)
            order = {v: i for i, v in enumerate(MANUSCRIPT_VARS)}
            morder = {m: i for i, m in enumerate(ALL_METHODS)}
            rows.sort(key=lambda r: (order.get(r[0], 99), morder.get(r[1], 99)))
            tmp = table_path.with_suffix(".csv.tmp")
            with open(tmp, "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(HEADER); w.writerows(rows)
            import os as _os
            _os.replace(tmp, table_path)      # atomic; combined file is never partial
            return len(rows)
        for var in args.variables:
            units = UNITS.get(var, "")
            acc = {m: Welford((ny, nx)) for m in methods}
            used = {m: 0 for m in methods}
            for hi, t in enumerate(hours):
                ml = load_ml(var, year, t)
                if ml is None: continue
                for m in methods:
                    f = method_field(var, m, t, cached_interp)
                    if f is not None:
                        acc[m].update(ml - f); used[m] += 1
                if (hi+1) % 200 == 0:
                    log.info("  %s: %d/%d hours", var, hi+1, hours.size)
            rows = []
            for m in methods:
                if used[m] == 0:
                    log.info("  %s %s: no data", var, m); continue
                mean, spread = acc[m].finalize()
                rmse = np.sqrt(mean**2 + spread**2)
                fam = FAMILY[m]
                dmean, kmean = _stats(mean, KYMASK)
                dspread, kspread = _stats(spread, KYMASK)
                drmse, krmse = _stats(rmse, KYMASK)
                nky = int(KYMASK.sum()) if KYMASK is not None else 0
                rows.append((var, m, fam, used[m], dmean, dspread, drmse,
                             kmean, kspread, krmse, nky, mean.size, units))
                # archive per-cell arrays (float32) for later re-analysis
                for nm, a in (("aggmean", mean), ("aggspread", spread), ("aggrmse", rmse)):
                    np.save(arrdir / f"{nm}_{var}_{m}_{rng}.npy", a.astype(np.float32))
                # titles carry BOTH: the Kentucky value the paper claims, and the
                # full-crop value, so a reader can see how much the buffer contributes
                def _ann(kv, fv):
                    return (f"KY {kv:+.2f}, full crop {fv:+.2f} {units}"
                            if np.isfinite(kv) else f"domain mean {fv:+.2f} {units}")
                lim = max(float(np.nanpercentile(np.abs(mean[np.isfinite(mean)]), 99)), 1e-6)
                contour(outdir / f"aggmean_{var}_ML-minus-{m}_{rng}.pdf", mean, lat2d, lon2d,
                        f"{var}  -  time-mean (ML minus {LABEL[m]})  [{fam}]\n"
                        f"{year}, {used[m]} h   {_ann(kmean, dmean)}",
                        f"mean(ML - {SHORT[m]}) ({units})", "RdBu_r", -lim, lim, args.levels, plt)
                smax = max(float(np.nanpercentile(spread[np.isfinite(spread)], 99)), 1e-6)
                contour(outdir / f"aggspread_{var}_ML-minus-{m}_{rng}.pdf", spread, lat2d, lon2d,
                        f"{var}  -  temporal spread (ML minus {LABEL[m]})  [{fam}]\n"
                        f"{year}, {used[m]} h   {_ann(kspread, dspread)}",
                        f"std(ML - {SHORT[m]}) ({units})", "viridis", 0.0, smax, args.levels, plt)
                rmax = max(float(np.nanpercentile(rmse[np.isfinite(rmse)], 99)), 1e-6)
                contour(outdir / f"aggrmse_{var}_ML-minus-{m}_{rng}.pdf", rmse, lat2d, lon2d,
                        f"{var}  -  RMSE (ML minus {LABEL[m]})  [{fam}]\n"
                        f"{year}, {used[m]} h   {_ann(krmse, drmse)}",
                        f"RMSE(ML - {SHORT[m]}) ({units})", "magma", 0.0, rmax, args.levels, plt)
                log.info("  %s %s (%s): KY mean %+.4f spread %.4f rmse %.4f | "
                         "full-crop mean %+.4f spread %.4f rmse %.4f  %s (%d h)",
                         var, m, fam, kmean, kspread, krmse,
                         dmean, dspread, drmse, units, used[m])
            # write THIS variable's own summary file (race-free), then rebuild the
            # combined table from every per-variable file that exists.
            with open(_per_var_path(var), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(HEADER)
                for (v_, m_, fam_, h_, dm_, ds_, dr_, km_, ks_, kr_, nky_, ntc_, u_) in rows:
                    w.writerow([v_, m_, fam_, h_, f"{dm_:.4f}", f"{ds_:.4f}", f"{dr_:.4f}",
                                f"{km_:.4f}", f"{ks_:.4f}", f"{kr_:.4f}", nky_, ntc_, u_])
            ntot = _rebuild_combined()
            log.info("  wrote %d rows for %s; combined table now %d rows", len(rows), var, ntot)
        _rebuild_combined()
        log.info("wrote aggregate summary table %s", table_path)

    log.info("done -> %s", outdir)
    print("wrote figures + tables to", outdir)


if __name__ == "__main__":
    main()
