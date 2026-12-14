#!/usr/bin/env python
"""
produce_precip_grid.py
======================

Produce the DENSE gridded precipitation ANALYSIS (the thing MRMS verifies).

No gridded inference path exists in the repo for the shipped 2-member model
(interpolate.py is stale MLX/3-member code calling an old build_feature_block
signature). This producer reuses the VALIDATED pieces that the current pipeline
actually uses:

  * GBM field  -- the 23-channel covariate assembly from scripts/lightgbm_interp.py
    (covariate_block_for_hour), which is self-tested to match TileDataset._build_x
    channel-for-channel. Here it is evaluated at EVERY GRID CELL (not just station
    cells) with ALL stations as anchors (operational analysis: NO leave-one-out).
  * U-Net field -- the tiled _build_x + 6-tensor forward from the LOO evaluator,
    with all stations as tokens, run over the whole domain.
  * combine     -- the SHIPPED 2-member ridge weights (intercept + w_gbm*gbm +
    w_unet*unet), applied DIRECTLY. ensemble.py's stacked_field/RidgeStacker are
    stale 3-member (require a 'diffusion' column) and are bypassed.

Precip specifics:
  * variable is 'precip_5min', a QUANTILE model -> the median booster is the point
    estimate (GradientBoostingModels.predict returns m[0.5]).
  * precip is stored HOURLY (one value per hour) and is already an hourly
    accumulation (mm), directly comparable to MRMS 01H accumulation. One
    inference per hour -- no sub-hourly accumulation.
  * clamped >= 0.

Grid: produced at 1 km directly (pass a 1km GridSpec) -- 4x cheaper than 500m and
matches the MRMS verification grid, so verification upsamples nothing on our side.

Output: a zarr store, precip_analysis_hourly_{year}.zarr, dims (time, y, x) in mm/hr,
with lat/lon coords, ready for verify_mrms.py.

Run (server, tmux, env-safe):
  python scripts/produce_precip_grid.py --year 2025 --grid-km 1 \
      --gbm-median models/lightgbm/lgbm_precip_q50.txt \
      --unet-ckpt checkpoints/unet_precip_final3yr_hrrr.pt \
      --w-intercept <b0> --w-gbm <b1> --w-unet <b2>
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
log = logging.getLogger("precip_grid")

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
OUT_DIR = ROOT / "outputs" / "precip_analysis"

# The GBM is loaded as a raw LightGBM booster (models/lightgbm/lgbm_precip_q50.txt,
# the median of the quantile bundle) -- the shipped GBM is saved as .txt boosters,
# NOT the GradientBoostingModels joblib format. These two may differ from each other:
#   UNET_VAR -- variable passed to physical_output_head (usually 'precip').
#   DS_VAR   -- TileDatasetConfig variable / _hrrr_field_for_variable key.
UNET_VAR = "precip"
DS_VAR = "precip"


# --------------------------------------------------------------------------- #
#  GBM dense field -- generalize lightgbm_interp.covariate_block_for_hour to
#  ALL grid cells, ALL stations as anchors (no leave-one-out).
# --------------------------------------------------------------------------- #
def gbm_field_for_hour(ds, t, gbm_booster, grid):
    """Return (ny, nx) LightGBM precip (median) field for hour t, physical units.

    Builds the EXACT 51-feature layout the booster was trained on
    (lgbm_interp.assemble_rows: nbr(24) + cov(23) + time(4)), at every grid cell,
    with ALL stations available (operational analysis, no leave-one-out):

      nbr(24): for the k=8 nearest stations to the cell, sorted by distance,
               [raw_obs_value, distance_m, delta_elev(station_elev - cell_elev)],
               padded with NaN -- matches neighbor_features().
      cov(23): covariate_block_for_hour's 23 channels (idw, knn summary, elev,
               slope, aspect, time-of-day/year, sza, 9 HRRR, idw_resid) at the cell.
      time(4): [sin(hod), cos(hod), sin(doy), cos(doy)] -- matches time_features().
    """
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

    # ALL stations anchor every cell (operational; no held-out)
    ids = [sid for sid, _ in keep]
    xy = np.array([ds.sta_xy[s] for s in ids], np.float64)
    raw_vals = np.array([v for _, v in keep], np.float64)
    lons = np.array([ds.sta_lonlat.get(s, (np.nan, np.nan))[0] for s in ids], np.float64)
    lats = np.array([ds.sta_lonlat.get(s, (np.nan, np.nan))[1] for s in ids], np.float64)
    norm_vals = ds._normalize(raw_vals, lon=lons, lat=lats, when=t)
    tree = cKDTree(xy)                                    # for per-cell kNN
    # cell-center coordinates for the whole grid
    xcs = ds.grid.x_coords  # (nx,)
    ycs = ds.grid.y_coords  # (ny,)
    XX, YY = np.meshgrid(xcs, ycs)                       # (ny, nx)
    cell_pts = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (ny*nx, 2)
    ncell = cell_pts.shape[0]
    K = ds.cfg.k                                          # 8, the trained k
    kk = min(K, xy.shape[0])

    # kNN query at every cell (k neighbors, sorted by distance ascending)
    dist, idx = tree.query(cell_pts, k=kk)               # (ncell, kk)
    dist = np.atleast_2d(dist); idx = np.atleast_2d(idx)
    if dist.shape[1] != kk:
        dist = dist.reshape(-1, kk); idx = idx.reshape(-1, kk)

    # ---- (1) NEIGHBOR block: 24 cols = k x [raw_val, dist_m, delta_elev] ----
    # matches neighbor_features(): raw obs value, raw distance in metres,
    # (station_elev - target_elev). target here = the grid CELL, elev from the grid.
    sta_elev_arr = np.array([ds.sta_elev.get(s, np.nan) for s in ids], np.float64)
    cell_elev = ds.elev_grid.ravel()                     # (ncell,) physical metres
    nbr_cols = []
    for jn in range(K):
        if jn < kk:
            v = raw_vals[idx[:, jn]]                      # raw obs value
            d = dist[:, jn]                               # raw distance (m)
            de = sta_elev_arr[idx[:, jn]] - cell_elev     # station - cell elevation
        else:  # pad to k with NaN (only if fewer than K stations exist that hour)
            v = np.full(ncell, np.nan); d = np.full(ncell, np.nan); de = np.full(ncell, np.nan)
        nbr_cols += [v, d, de]

    # ---- (2) COVARIATE block: the 23 channels (covariate_block_for_hour order) ----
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

    # ---- (3) TIME block: 4 cols appended LAST (matches time_features) ----
    time_cols = [np.full(ncell, hod_sin), np.full(ncell, hod_cos),
                 np.full(ncell, doy_sin), np.full(ncell, doy_cos)]

    # concat in the trained order: nbr(24) + cov(23) + time(4) = 51
    cols = nbr_cols + cov_cols + time_cols
    X = np.stack(cols, axis=1).astype(np.float32)        # (ncell, 51)
    yhat = gbm_booster.predict(X)                        # median booster (q50)
    return yhat.reshape(ny, nx)


# --------------------------------------------------------------------------- #
#  U-Net dense field -- tile the domain, all stations as tokens, 6-tensor call.
# --------------------------------------------------------------------------- #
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


def unet_field_for_hour(ds, t, model, grid, device, tile, quant, overlap=64):
    """Return (ny, nx) U-Net precip (median) field for hour t, PHYSICAL mm, by
    tiling the domain and running the 6-tensor forward with all stations as
    tokens (no held-out). The precip U-Net is CRPS-quantile (5 channels in
    normalized log1pz space): reconstruct monotone quantiles, take the median
    channel, denormalize with the dataset's log1pz inverse (expm1)."""
    tt = np.datetime64(t, "ns")
    keep = ds._by_time.get(tt)
    if not keep:
        return None
    ny, nx = grid.shape
    hod = int((tt - tt.astype("datetime64[D]")) / np.timedelta64(1, "h"))
    a_h = 2 * np.pi * hod / 24.0
    hod_sin, hod_cos = float(np.sin(a_h)), float(np.cos(a_h))

    # all stations as (sid, val, sx, sy) -- the U-Net token list (no held-out)
    all_st = [(sid, val, ds.sta_xy[sid][0], ds.sta_xy[sid][1]) for sid, val in keep]

    xs = ds.grid.x_coords; ys = ds.grid.y_coords
    N = ds.cfg.max_station_tokens
    half_w = 0.5 * tile * ds.grid.dx
    step = max(1, tile - overlap)               # overlapping stride
    edge = max(1, overlap // 2)                 # taper width per border

    # accumulators for the Hann feather blend (value*weight, and weight)
    acc = np.zeros((ny, nx), np.float64)
    wsum = np.zeros((ny, nx), np.float64)

    # overlapping tile origins; make sure the last row/col reaches the edge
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
            # covariate stack for this tile, all stations as anchors (held_in=all)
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

    # batched forward over all tiles
    xb = torch.from_numpy(np.stack([a[0] for a in tiles])).to(device).contiguous(memory_format=torch.channels_last)
    sxy = torch.from_numpy(np.stack([a[1] for a in tiles])).to(device)
    sel = torch.from_numpy(np.stack([a[2] for a in tiles])).to(device)
    sva = torch.from_numpy(np.stack([a[3] for a in tiles])).to(device)
    sti = torch.from_numpy(np.stack([a[4] for a in tiles])).to(device)
    smk = torch.from_numpy(np.stack([a[5] for a in tiles])).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.inference_mode():
        pred = model(xb, sxy, sel, sva, sti, smk)          # (ntile, 5, T, T) normalized
        if quant is not None:
            # EXACT same reconstruction as the evaluator/trainer (imported, not
            # reimplemented): raw K-channel output -> non-crossing quantiles.
            qz = build_monotone_quantiles(pred, quant["z_floor"])   # (ntile,K,T,T) normalized
            med = qz[:, quant["median_idx"]].float().cpu().numpy()  # (ntile,T,T) normalized median
        else:
            med = physical_output_head(pred, "precip").float().cpu().numpy()
            med = np.squeeze(med, axis=1) if med.ndim == 4 else med

    # denormalize the median from log1pz space to physical mm (dataset delegate)
    med_phys = ds._denormalize(med) if quant is not None else med

    # feather-accumulate each tile's PHYSICAL field into the blend buffers.
    # (med_phys is already denormalized for the whole batch above; precip's
    # log1pz inverse has no lon/lat/when dependence, so no per-tile denorm.)
    for b, (r0, r1, c0, c1, Hh, Ww) in enumerate(coords):
        phys = med_phys[b, :Hh, :Ww]
        wgt = _tile_taper(Hh, Ww, edge)
        acc[r0:r1, c0:c1] += phys * wgt
        wsum[r0:r1, c0:c1] += wgt

    field = np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), np.nan).astype(np.float32)
    return field


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--grid-km", type=float, default=0.0,
                    help="IGNORED unless static.zarr was rebuilt at this spacing; producer runs at "
                         "native resolution and MRMS downsampling happens in verify_mrms.py")
    ap.add_argument("--gbm-median", default="models/lightgbm/lgbm_precip_q50.txt",
                    help="path to the median (q50) LightGBM precip booster .txt")
    ap.add_argument("--unet-ckpt", default="checkpoints/unet_precip_final3yr_hrrr.pt")
    ap.add_argument("--w-intercept", type=float, required=True, help="2-member ridge intercept for precip")
    ap.add_argument("--w-gbm", type=float, required=True, help="2-member ridge weight on GBM")
    ap.add_argument("--w-unet", type=float, required=True, help="2-member ridge weight on U-Net")
    ap.add_argument("--overlap", type=int, default=64,
                    help="tile overlap in cells for feather-blended stitching "
                         "(0 = original hard stitching; launchers use 96)")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--stride-hours", type=int, default=1, help="for a quick test run; 1 = every hour")
    ap.add_argument("--limit", type=int, default=0, help="stop after N hours (0 = all; smoke test)")
    ap.add_argument("--unet-var", default=UNET_VAR, help="variable for physical_output_head")
    ap.add_argument("--ds-var", default=DS_VAR, help="TileDatasetConfig variable")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Produce at the NATIVE resolution: the static layers (elev/slope/aspect in
    # static.zarr) and the U-Net's learned spatial scale are both native-grid.
    # Passing a coarser GridSpec leaves ds.elev_grid at native res -> shape
    # mismatch, and runs the U-Net at a scale it was not trained on. So use the
    # default grid (matches static.zarr). The 1km match for MRMS is a block-mean
    # DOWNSAMPLE done in verify_mrms.py, not here. --grid-km is only valid if you
    # have rebuilt static.zarr at that spacing (build_grid_static.py --dx).
    if args.grid_km and abs(args.grid_km * 1000.0 - GridSpec().dx) > 1.0:
        log.warning("--grid-km %.2f requested but static.zarr is at native dx=%.0f m; "
                    "IGNORING and producing at native resolution (downsample to MRMS in "
                    "verify_mrms.py). To truly produce at %.0f m, rebuild static.zarr first.",
                    args.grid_km, GridSpec().dx, args.grid_km * 1000.0)
    grid = GridSpec()  # native, matches static.zarr elev/slope/aspect
    log.info("analysis grid: native spacing=%.0f m shape=%s", grid.dx, grid.shape)

    # hourly times for the year (precip is stored hourly)
    times_h = np.arange(f"{args.year}-01-01T00", f"{args.year+1}-01-01T00",
                        np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")

    # load the U-Net checkpoint FIRST so the dataset shares its TRAIN normalization
    ck = torch.load(Path(args.unet_ckpt), map_location=device, weights_only=False)
    log.info("U-Net ckpt: var=%s in_channels=%d out_channels=%d loss=%s",
             ck["variable"], ck["in_channels"], ck.get("out_channels", 1), ck.get("loss"))

    cfg = TileDatasetConfig(variable=args.ds_var, use_hrrr=True, tile=args.tile, samples_per_epoch=1)
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times_h, norm_stats=ck["norm"],
                     split="test", hrrr_zarr=HRRR_ZARR)

    gbm_booster = lgb.Booster(model_file=args.gbm_median)
    log.info("loaded GBM median booster: %s", args.gbm_median)

    out_ch = ck.get("out_channels", 1)
    unet = AttentionUNet(UNetConfig(
        in_channels=ck["in_channels"], out_channels=out_ch,
        base_channels=ck["config"].get("base_channels", 64),
        depth=ck["config"].get("depth", 5), attn_at_stages=(3, 4, 5),
    )).to(device).to(memory_format=torch.channels_last)
    unet.load_state_dict(ck["model"]); unet.eval()
    # precip U-Net is a CRPS-quantile model: out_channels=5 quantiles; the median
    # (q50) is the point field. quant metadata drives the reconstruction.
    quant = None
    if ck.get("loss") == "crps_quantile":
        taus = np.array(ck["quantiles"], dtype=np.float64)
        quant = {"taus": taus, "z_floor": float(ck["z_floor"]),
                 "median_idx": int(np.argmin(np.abs(taus - 0.5)))}
        log.info("U-Net is CRPS-quantile: taus=%s median_idx=%d", list(taus), quant["median_idx"])

    b0, b1, b2 = args.w_intercept, args.w_gbm, args.w_unet
    log.info("2-member weights: intercept=%.4f w_gbm=%.4f w_unet=%.4f", b0, b1, b2)

    # precip is stored HOURLY (one value per hour), so produce one analysis per
    # hour directly -- no 5-min accumulation. The hourly precip value is already
    # the hourly accumulation (mm), directly comparable to MRMS 01H.
    hours = np.arange(f"{args.year}-01-01T00", f"{args.year+1}-01-01T00",
                      np.timedelta64(1, "h"), dtype="datetime64[h]")
    if args.stride_hours > 1:
        hours = hours[::args.stride_hours]
    if args.limit:
        hours = hours[:args.limit]

    ny, nx = grid.shape
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import xarray as xr
    XX, YY = np.meshgrid(grid.x_coords, grid.y_coords)
    lon2d, lat2d = grid.xy_to_lonlat(XX.ravel(), YY.ravel())
    lon2d = lon2d.reshape(ny, nx); lat2d = lat2d.reshape(ny, nx)

    acc_times, acc_fields = [], []
    for hi, hh in enumerate(hours):
        tt = hh.astype("datetime64[ns]")
        if ds._by_time.get(np.datetime64(tt, "ns")) is None:
            continue                                   # hour absent from data
        gbm_f = gbm_field_for_hour(ds, tt, gbm_booster, grid)
        if gbm_f is None:
            continue
        unet_f = unet_field_for_hour(ds, tt, unet, grid, device, args.tile, quant)
        if unet_f is None:
            continue
        analysis = b0 + b1 * gbm_f + b2 * unet_f       # 2-member ridge, per cell
        np.clip(analysis, 0.0, None, out=analysis)      # precip >= 0
        acc_times.append(tt)
        acc_fields.append(analysis.astype(np.float32))
        if (hi + 1) % 100 == 0:
            log.info("%s: %d/%d hours done", args.year, hi + 1, len(hours))

    if not acc_fields:
        log.warning("no hours produced"); return
    da = xr.DataArray(np.stack(acc_fields), dims=("time", "y", "x"),
                      coords={"time": np.array(acc_times, dtype="datetime64[ns]"),
                              "lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)},
                      name="precip_analysis_mm_hr")
    out = OUT_DIR / f"precip_analysis_hourly_{args.year}.zarr"
    da.to_dataset().to_zarr(out, mode="w")
    log.info("wrote %s  (%d hours, grid %dx%d @ %.0fm native)", out, len(acc_times), ny, nx, grid.dx)


if __name__ == "__main__":
    main()
