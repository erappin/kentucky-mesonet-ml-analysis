#!/usr/bin/env python
"""
produce_field_grid.py
=====================

Generalized dense grid-inference producer for ALL nine variables (the precip
producer, parameterized). For a given --variable and --year it writes the
two-member ML analysis field:

    outputs/precip_analysis/analysis_<variable>_hourly_<year>.zarr   (precip stays
    outputs/precip_analysis/precip_analysis_hourly_<year>.zarr for back-compat)

Reuses the VALIDATED machinery from the precip producer unchanged:
  * the 51-feature GBM assembly (nbr 24 + cov 23 + time 4), variable-agnostic;
  * the tiled 6-tensor U-Net forward with all stations as tokens;
  * the 2-member ridge blend, applied directly per cell.

Per-variable contract (confirmed from the checkpoints + ridge_stacker):

  variable          U-Net loss     out  norm    LGBM file            ridge (b0/lgbm/hrrr)   clamp
  air_temperature   mse            1    z       lgbm_air_temperature +0.140/0.631/0.355     none
  dew_point         mse            1    z       lgbm_dew_point       +0.098/0.596/0.402     none
  station_pressure  mse            1    z       lgbm_station_pressure-2.852/0.254/0.749     none
  solar_radiation   mse            1    csk     lgbm_solar_radiation -0.662/0.631/0.371     >=0
  wind_u            mse            1    z       lgbm_wind_u          -0.013/0.805/0.188     none
  wind_v            mse            1    z       lgbm_wind_v          -0.004/0.725/0.275     none
  relative_humidity mse            1    unit    lgbm_relative_humidity+0.655/0.694/0.300    [0,100]
  wind_gust_5min    crps_quantile  5    z       lgbm_wind_gust_5min_q50 +0.082/0.724/0.275 >=0
  precip            crps_quantile  5    log1pz  lgbm_precip_q50      +0.035/0.862/0.420     >=0

Denormalization is delegated to ds._denormalize, which reads the checkpoint's
norm kind ('z', 'csk', 'unit', 'log1pz') and inverts correctly. 'csk' (solar)
needs per-cell lon/lat/time, which we pass. The GBM booster already returns
physical units (it was trained on physical targets), so only the U-Net field is
denormalized.

Run one variable/year:
  python scripts/produce_field_grid.py --variable air_temperature --year 2025

Or drive all seven missing ones with run_all_fields.sh.
"""

from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig, solar_cos_zenith
import lightgbm as lgb
from src.models.attention_unet import AttentionUNet, UNetConfig, physical_output_head
from src.training.quantile import build_monotone_quantiles

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("field_grid")

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
OUT_DIR = ROOT / "outputs" / "precip_analysis"

# ------ per-variable contract table (from confirmed checkpoints + ridge_stacker) ------
VARCONF = {
    "air_temperature":  dict(quantile=False, lgbm="lgbm_air_temperature.txt",  ridge=(0.140, 0.631, 0.355), clamp=None,       unit="degC"),
    "dew_point":        dict(quantile=False, lgbm="lgbm_dew_point.txt",        ridge=(0.098, 0.596, 0.402), clamp=None,       unit="degC"),
    "station_pressure": dict(quantile=False, lgbm="lgbm_station_pressure.txt", ridge=(-2.852, 0.254, 0.749), clamp=None,      unit="hPa"),
    "solar_radiation":  dict(quantile=False, lgbm="lgbm_solar_radiation.txt",  ridge=(-0.662, 0.631, 0.371), clamp=(0.0,None), unit="W m-2"),
    "wind_u":           dict(quantile=False, lgbm="lgbm_wind_u.txt",           ridge=(-0.013, 0.805, 0.188), clamp=None,      unit="m/s"),
    "wind_v":           dict(quantile=False, lgbm="lgbm_wind_v.txt",           ridge=(-0.004, 0.725, 0.275), clamp=None,      unit="m/s"),
    "relative_humidity":dict(quantile=False, lgbm="lgbm_relative_humidity.txt",ridge=(0.655, 0.694, 0.300), clamp=(0.0,100.0),unit="%"),
    "wind_gust_5min":   dict(quantile=True,  lgbm="lgbm_wind_gust_5min_q50.txt",ridge=(0.082, 0.724, 0.275),clamp=(0.0,None), unit="m/s"),
    "precip":           dict(quantile=True,  lgbm="lgbm_precip_q50.txt",       ridge=(0.035, 0.862, 0.420), clamp=(0.0,None), unit="mm"),
}


def gbm_field_for_hour(ds, t, gbm_booster, grid):
    """51-feature GBM field (variable-agnostic; identical to the precip producer)."""
    tt = np.datetime64(t, "ns")
    keep = ds._by_time.get(tt)
    if not keep:
        return None
    ny, nx = grid.shape
    hod = int((tt - tt.astype("datetime64[D]")) / np.timedelta64(1, "h"))
    a_h = 2 * np.pi * hod / 24.0
    hod_sin, hod_cos = np.sin(a_h), np.cos(a_h)
    doy = int((tt.astype("datetime64[D]") - tt.astype("datetime64[Y]")) / np.timedelta64(1, "D"))
    doy_sin, doy_cos = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)

    ti = ds._hrrr_tset.get(tt) if getattr(ds, "_hrrr_path", None) else None
    full = ds._hrrr_timestep(ti) if ti is not None else None
    match_field = ds._hrrr_field_for_variable() if full is not None else None

    ids = [sid for sid, _ in keep]
    xy = np.array([ds.sta_xy[s] for s in ids], np.float64)
    raw_vals = np.array([v for _, v in keep], np.float64)
    lons = np.array([ds.sta_lonlat.get(s, (np.nan, np.nan))[0] for s in ids], np.float64)
    lats = np.array([ds.sta_lonlat.get(s, (np.nan, np.nan))[1] for s in ids], np.float64)
    norm_vals = ds._normalize(raw_vals, lon=lons, lat=lats, when=t)
    tree = cKDTree(xy)
    xcs = ds.grid.x_coords; ycs = ds.grid.y_coords
    XX, YY = np.meshgrid(xcs, ycs)
    cell_pts = np.stack([XX.ravel(), YY.ravel()], axis=1)
    ncell = cell_pts.shape[0]
    K = ds.cfg.k
    kk = min(K, xy.shape[0])
    dist, idx = tree.query(cell_pts, k=kk)
    dist = np.atleast_2d(dist); idx = np.atleast_2d(idx)
    if dist.shape[1] != kk:
        dist = dist.reshape(-1, kk); idx = idx.reshape(-1, kk)

    sta_elev_arr = np.array([ds.sta_elev.get(s, np.nan) for s in ids], np.float64)
    cell_elev = ds.elev_grid.ravel()
    nbr_cols = []
    for jn in range(K):
        if jn < kk:
            v = raw_vals[idx[:, jn]]; d = dist[:, jn]; de = sta_elev_arr[idx[:, jn]] - cell_elev
        else:
            v = np.full(ncell, np.nan); d = np.full(ncell, np.nan); de = np.full(ncell, np.nan)
        nbr_cols += [v, d, de]

    w = 1.0 / np.maximum(dist, 1.0) ** ds.cfg.idw_power
    idw = (w * norm_vals[idx]).sum(axis=1) / w.sum(axis=1)
    knn_val_near = norm_vals[idx[:, 0]]
    knn_dist_near = np.exp(-dist[:, 0] / 50_000.0)
    knn_count = np.full(ncell, kk / K)
    elev = ((ds.elev_grid - ds._elev_mean) / ds._elev_std).ravel()
    slope = ds.slope.ravel(); asp_s = ds.asp_sin.ravel(); asp_c = ds.asp_cos.ravel()
    clon, clat = ds.grid.xy_to_lonlat(XX.ravel(), YY.ravel())
    cos_sza = solar_cos_zenith(clat, clon, t).reshape(-1)
    cov_cols = [idw, knn_val_near, knn_dist_near, knn_count, elev, slope, asp_s, asp_c,
                np.full(ncell, hod_sin), np.full(ncell, hod_cos),
                np.full(ncell, doy_sin), np.full(ncell, doy_cos), cos_sza]
    if full is not None:
        idw_resid = np.zeros(ncell)
        for f in ds.hrrr_fields:
            mu, sd = ds._hrrr_norm[f]
            cov_cols.append((full[f].ravel() - mu) / sd)
            if f == match_field:
                phys = full[f].ravel().astype(np.float64)
                if f in ("t2m", "d2m"): phys = phys - 273.15
                elif f == "sp": phys = phys / 100.0
                idw_resid = idw - ds._normalize(phys)
        cov_cols.append(idw_resid)
    else:
        for _ in ds.hrrr_fields:
            cov_cols.append(np.zeros(ncell))
        cov_cols.append(np.zeros(ncell))

    time_cols = [np.full(ncell, hod_sin), np.full(ncell, hod_cos),
                 np.full(ncell, doy_sin), np.full(ncell, doy_cos)]
    cols = nbr_cols + cov_cols + time_cols
    X = np.stack(cols, axis=1).astype(np.float32)
    yhat = gbm_booster.predict(X)
    return yhat.reshape(ny, nx)


def _tile_taper(h, w, edge, floor=1e-3):
    """2-D separable Hann taper: ~1 in the interior, smoothly ->`floor` (not 0)
    over `edge` cells at each border. The positive floor is important: where only
    ONE tile covers a cell (the domain boundary), acc/wsum = phys*w/w = phys
    reproduces that tile exactly instead of dividing near-zero by near-zero. In
    interior overlaps, neighboring tiles contribute full interior weight, so the
    seam is smoothed by the weighted average. Verified to reduce tile-boundary
    curvature ~6x while reproducing solo-tile regions to machine precision."""
    def ramp(n):
        w1 = np.ones(n, np.float64)
        e = min(edge, n // 2)
        if e > 0:
            t = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 2 * e)[:e]))  # 0->1 over e
            w1[:e] = t; w1[-e:] = t[::-1]
        return np.maximum(w1, floor)          # never exactly zero
    wy = ramp(h); wx = ramp(w)
    return np.outer(wy, wx)


def unet_field_for_hour(ds, t, model, grid, device, tile, variable, quant, overlap=64):
    """(ny,nx) U-Net field, physical units. Handles BOTH the CRPS-quantile path
    (precip, gust) and the MSE path (seven vars). BOTH are denormalized via
    ds._denormalize using the checkpoint's norm kind.

    Tiles OVERLAP by `overlap` cells and are combined with a Hann-window feather
    blend (accumulate value*weight, divide by summed weight), so tile boundaries
    no longer leave discontinuities. With overlap=0 this reduces to the original
    hard-stitched behavior."""
    tt = np.datetime64(t, "ns")
    keep = ds._by_time.get(tt)
    if not keep:
        return None
    ny, nx = grid.shape
    hod = int((tt - tt.astype("datetime64[D]")) / np.timedelta64(1, "h"))
    a_h = 2 * np.pi * hod / 24.0
    hod_sin, hod_cos = float(np.sin(a_h)), float(np.cos(a_h))
    all_st = [(sid, val, ds.sta_xy[sid][0], ds.sta_xy[sid][1]) for sid, val in keep]
    xs = ds.grid.x_coords; ys = ds.grid.y_coords
    N = ds.cfg.max_station_tokens
    half_w = 0.5 * tile * ds.grid.dx
    step = max(1, tile - overlap)               # overlapping stride
    edge = max(1, overlap // 2)                 # taper width per border

    # accumulators for the feather blend
    acc = np.zeros((ny, nx), np.float64)
    wsum = np.zeros((ny, nx), np.float64)

    # build the list of (possibly overlapping) tile origins; make sure the last
    # row/col reaches the grid edge exactly
    r_starts = list(range(0, max(1, ny - tile + 1), step))
    if not r_starts or r_starts[-1] != ny - tile:
        r_starts.append(max(0, ny - tile))
    c_starts = list(range(0, max(1, nx - tile + 1), step))
    if not c_starts or c_starts[-1] != nx - tile:
        c_starts.append(max(0, nx - tile))
    r_starts = sorted(set(r_starts)); c_starts = sorted(set(c_starts))

    tiles, coords = [], []
    for r0 in r_starts:
        for c0 in c_starts:
            r1 = min(r0 + tile, ny); c1 = min(c0 + tile, nx)
            x = ds._build_x(t, r0, r1, c0, c1, all_st, hod_sin, hod_cos)
            C = x.shape[0]; Hh, Ww = r1 - r0, c1 - c0
            if (Hh, Ww) != (tile, tile):
                xp = np.zeros((C, tile, tile), np.float32); xp[:, :Hh, :Ww] = x; x = xp
            x0m, x1m = xs[c0], xs[min(c1, nx-1)]
            y0m, y1m = ys[r0], ys[min(r1, ny-1)]
            tile_cx, tile_cy = 0.5*(x0m+x1m), 0.5*(y0m+y1m)
            s_xy = np.zeros((N, 2), np.float32); s_elev = np.zeros((N,), np.float32)
            s_val = np.zeros((N,), np.float32); s_time = np.zeros((N, 2), np.float32)
            s_mask = np.zeros((N,), bool)
            for j, (sid, val, ssx, ssy) in enumerate(all_st[:N]):
                s_xy[j] = [(ssx-tile_cx)/half_w, (ssy-tile_cy)/half_w]
                s_elev[j] = (ds.sta_elev.get(sid, 0.0) - ds._elev_mean) / ds._elev_std
                lo, la = ds.sta_lonlat.get(sid, (None, None))
                s_val[j] = ds._normalize(np.array([val]), lon=lo, lat=la, when=t)[0]
                s_time[j] = [hod_sin, hod_cos]; s_mask[j] = True
            tiles.append((x, s_xy, s_elev, s_val, s_time, s_mask))
            coords.append((r0, r1, c0, c1, Hh, Ww))

    xb = torch.from_numpy(np.stack([a[0] for a in tiles])).to(device).contiguous(memory_format=torch.channels_last)
    sxy = torch.from_numpy(np.stack([a[1] for a in tiles])).to(device)
    sel = torch.from_numpy(np.stack([a[2] for a in tiles])).to(device)
    sva = torch.from_numpy(np.stack([a[3] for a in tiles])).to(device)
    sti = torch.from_numpy(np.stack([a[4] for a in tiles])).to(device)
    smk = torch.from_numpy(np.stack([a[5] for a in tiles])).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.inference_mode():
        pred = model(xb, sxy, sel, sva, sti, smk)
        if quant is not None:
            qz = build_monotone_quantiles(pred, quant["z_floor"])
            norm_field = qz[:, quant["median_idx"]].float().cpu().numpy()
        else:
            ph = physical_output_head(pred, variable)
            norm_field = ph.float().cpu().numpy()
            norm_field = np.squeeze(norm_field, axis=1) if norm_field.ndim == 4 else norm_field

    # denormalize each tile, then feather-accumulate into the blend buffers.
    for b, (r0, r1, c0, c1, Hh, Ww) in enumerate(coords):
        sub = norm_field[b, :Hh, :Ww]
        xx, yy = np.meshgrid(xs[c0:c1], ys[r0:r1])
        lo, la = ds.grid.xy_to_lonlat(xx.ravel(), yy.ravel())
        phys = ds._denormalize(sub.ravel(), lon=lo, lat=la, when=t).reshape(Hh, Ww)
        wgt = _tile_taper(Hh, Ww, edge)
        acc[r0:r1, c0:c1] += phys * wgt
        wsum[r0:r1, c0:c1] += wgt

    field = np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), np.nan).astype(np.float32)
    return field


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", required=True, choices=list(VARCONF.keys()))
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--ckpt", default=None, help="override U-Net ckpt path")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=64,
                    help="tile overlap in cells for feather-blended stitching "
                         "(removes tile-seam discontinuities; 0 = old hard stitch)")
    ap.add_argument("--stride-hours", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    conf = VARCONF[args.variable]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid = GridSpec()
    ny, nx = grid.shape
    log.info("variable=%s year=%d native grid %dx%d", args.variable, args.year, ny, nx)

    times_h = np.arange(f"{args.year}-01-01T00", f"{args.year+1}-01-01T00",
                        np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")

    ckpt = Path(args.ckpt) if args.ckpt else ROOT / "checkpoints" / f"unet_{args.variable}_final3yr_hrrr.pt"
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    log.info("U-Net ckpt: var=%s in=%d out=%d loss=%s norm=%s",
             ck["variable"], ck["in_channels"], ck.get("out_channels", 1), ck.get("loss"), ck["norm"]["kind"])

    cfg = TileDatasetConfig(variable=args.variable, use_hrrr=True, tile=args.tile, samples_per_epoch=1)
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times_h, norm_stats=ck["norm"],
                     split="test", hrrr_zarr=HRRR_ZARR)

    gbm_booster = lgb.Booster(model_file=str(ROOT / "models" / "lightgbm" / conf["lgbm"]))
    log.info("GBM booster: %s", conf["lgbm"])

    out_ch = ck.get("out_channels", 1)
    unet = AttentionUNet(UNetConfig(
        in_channels=ck["in_channels"], out_channels=out_ch,
        base_channels=ck["config"].get("base_channels", 64),
        depth=ck["config"].get("depth", 5), attn_at_stages=(3, 4, 5),
    )).to(device).to(memory_format=torch.channels_last)
    unet.load_state_dict(ck["model"]); unet.eval()

    quant = None
    if ck.get("loss") == "crps_quantile":
        taus = np.array(ck["quantiles"], dtype=np.float64)
        quant = {"taus": taus, "z_floor": float(ck["z_floor"]),
                 "median_idx": int(np.argmin(np.abs(taus - 0.5)))}
        log.info("CRPS-quantile: median_idx=%d", quant["median_idx"])

    b0, b1, b2 = conf["ridge"]
    log.info("2-member weights: intercept=%.4f lgbm=%.4f hrrr=%.4f", b0, b1, b2)
    clamp = conf["clamp"]

    hours = np.arange(f"{args.year}-01-01T00", f"{args.year+1}-01-01T00",
                      np.timedelta64(1, "h"), dtype="datetime64[h]")
    if args.stride_hours > 1:
        hours = hours[::args.stride_hours]
    if args.limit:
        hours = hours[:args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import xarray as xr
    XX, YY = np.meshgrid(grid.x_coords, grid.y_coords)
    lon2d, lat2d = grid.xy_to_lonlat(XX.ravel(), YY.ravel())
    lon2d = lon2d.reshape(ny, nx); lat2d = lat2d.reshape(ny, nx)

    acc_times, acc_fields = [], []
    for hi, hh in enumerate(hours):
        tt = hh.astype("datetime64[ns]")
        if ds._by_time.get(np.datetime64(tt, "ns")) is None:
            continue
        g = gbm_field_for_hour(ds, tt, gbm_booster, grid)
        if g is None:
            continue
        u = unet_field_for_hour(ds, tt, unet, grid, device, args.tile, args.variable, quant, overlap=args.overlap)
        if u is None:
            continue
        analysis = b0 + b1 * g + b2 * u
        if clamp is not None:
            lo_c, hi_c = clamp
            analysis = np.clip(analysis, lo_c, hi_c)
        acc_times.append(tt); acc_fields.append(analysis.astype(np.float32))
        if (hi + 1) % 100 == 0:
            log.info("%s %d: %d/%d hours", args.variable, args.year, hi + 1, len(hours))

    if not acc_fields:
        log.warning("no hours produced"); return
    varname = f"analysis_{args.variable}_mm_hr" if args.variable == "precip" else f"analysis_{args.variable}"
    da = xr.DataArray(np.stack(acc_fields), dims=("time", "y", "x"),
                      coords={"time": np.array(acc_times, dtype="datetime64[ns]"),
                              "lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)},
                      name=varname)
    if args.variable == "precip":
        out = OUT_DIR / f"precip_analysis_hourly_{args.year}.zarr"
        da = da.rename("precip_analysis_mm_hr")
    else:
        out = OUT_DIR / f"analysis_{args.variable}_hourly_{args.year}.zarr"
    da.to_dataset().to_zarr(out, mode="w")
    log.info("wrote %s (%d hours, %s)", out, len(acc_times), conf["unit"])
    print("wrote", out)


if __name__ == "__main__":
    main()
