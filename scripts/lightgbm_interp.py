#!/usr/bin/env python
"""LightGBM level-0 spatial interpolator  --  Phase B1 of the stacked ensemble.

The first of the three level-0 members the ridge meta-learner blends. It is a
per-cell tabular interpolator: it predicts a variable at a location from (a) the
k nearest stations' values, distances, and elevation differences; (b) the gridded
covariate stack sampled at that location (the same channels the U-Net uses); and
(c) time features. Smooth variables use squared-error loss; the heavy-tailed
variables (precip, wind_gust_5min) use quantile loss at 0.05/0.25/0.5/0.75/0.95.

LEAVE-STATION-OUT PROTOCOL (must match the U-Net so the stacker stays honest):
  * Train on 2021-2023. Each training example's TARGET is a station's observation,
    and its FEATURES are built from the k nearest OTHER stations (the target is
    never its own neighbor) plus covariates at the target's location. This is
    leave-one-out at the example level -- the model learns "predict a location
    from its neighbors + covariates", never from itself.
  * Predict on 2024 (for the ridge meta-learner) and 2025 (test) by holding each
    station out of its own neighbor pool. Output is the identical
    preds_<var>_<start>_<end>_<tag>.parquet format the U-Net writes, so the
    stacker and the existing diagnostics consume it unchanged.
  * The only residual leakage (a station appearing as a NEIGHBOR feature for
    other stations during training) is exactly what the U-Net carries too, so the
    three members share one protocol.

Reuses the validated TileDataset construction and small-tile _build_x sampling
from evaluate_leave_station_out.py / hrrr_station_bias.py. A checkpoint is loaded
only for its training norm_stats (no model is run).

Usage:
  # 1. smoke test (a few hours) BEFORE committing to a full run
  python scripts/lightgbm_interp.py --mode train --variable air_temperature --max-hours 48
  # 2. train on 2021-2023 (subsample hours with --train-stride for speed)
  python scripts/lightgbm_interp.py --mode train --variable air_temperature --train-stride 6
  # 3. LOO-predict the validation and test years
  python scripts/lightgbm_interp.py --mode predict --variable air_temperature --year 2024
  python scripts/lightgbm_interp.py --mode predict --variable air_temperature --year 2025

Models -> models/lightgbm/lgbm_<var>.txt (+ _qNN for quantile vars) + _meta.json
Preds  -> outputs/reports/preds_<var>_<start>_<end>_lgbm.parquet
"""

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import torch
    import lightgbm as lgb
    import polars as pl
except ImportError as ex:
    sys.stderr.write(f"ERROR: needs numpy+torch+lightgbm+polars ({ex}). "
                     "conda activate mesonet-interp\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
CKPT_DIR = ROOT / "checkpoints"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
MODEL_DIR = ROOT / "models" / "lightgbm"
REPORT_DIR = ROOT / "outputs" / "reports"

# variable groups (match the U-Net loss design)
QUANTILE_VARS = {"precip", "wind_gust_5min"}
QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]
TRAIN_START, TRAIN_END = "2021-01-01", "2024-01-01"   # 2021-2023 inclusive


# --------------------------------------------------------------------------- #
# dataset construction (mirrors evaluate_leave_station_out.py)
# --------------------------------------------------------------------------- #
def build_dataset(variable, start, end, checkpoint=None):
    from src.utils.grid import GridSpec
    from src.data.tile_dataset import TileDataset, TileDatasetConfig
    ckpt = Path(checkpoint or (CKPT_DIR / f"unet_{variable}_final3yr_hrrr.pt"))
    if not ckpt.exists():
        sys.stderr.write(f"ERROR: checkpoint not found at {ckpt} (needed for "
                         "training norm_stats). Pass --checkpoint.\n")
        sys.exit(2)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    grid = GridSpec()
    times = np.arange(np.datetime64(start), np.datetime64(end),
                      np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
    cfg = TileDatasetConfig(variable=variable, tile=256, samples_per_epoch=1, use_hrrr=True)
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times,
                     norm_stats=ck["norm"], split="val", hrrr_zarr=HRRR_ZARR)
    return ds, cfg


# --------------------------------------------------------------------------- #
# feature construction
# --------------------------------------------------------------------------- #
def time_features(tt):
    t = np.datetime64(tt)
    hod = int((t - t.astype("datetime64[D]")) / np.timedelta64(1, "h"))
    doy = int((t.astype("datetime64[D]") - t.astype("datetime64[Y]")) / np.timedelta64(1, "D"))
    a_h = 2 * np.pi * hod / 24.0
    a_d = 2 * np.pi * doy / 365.25
    return [np.sin(a_h), np.cos(a_h), np.sin(a_d), np.cos(a_d)]


def neighbor_features(sx, sy, keep, exclude, sta_xy, elev_map, target_elev, k):
    """k nearest valid stations to (sx,sy), excluding `exclude` ids.
    Returns a flat list [v1,d1,de1, v2,d2,de2, ...] padded to k with NaNs."""
    cand = []
    for sid, val in keep:
        if sid in exclude:
            continue
        nx, ny = sta_xy[sid]
        d = float(np.hypot(nx - sx, ny - sy))
        de = (float(elev_map[sid]) - target_elev) if (elev_map and target_elev is not None
                                                       and sid in elev_map) else np.nan
        cand.append((d, float(val), de))
    cand.sort(key=lambda r: r[0])
    feats = []
    for i in range(k):
        if i < len(cand):
            d, v, de = cand[i]
            feats += [v, d, de]
        else:
            feats += [np.nan, np.nan, np.nan]
    return feats


def station_cells(ds):
    """One-time {station_id: (row, col)} on the analysis grid, via the dataset's
    own lonlat_to_indices (so it matches _build_x's cell mapping exactly)."""
    cells = {}
    for sid, (sx, sy) in ds.sta_xy.items():
        lon, lat = ds.grid.xy_to_lonlat(np.array([sx]), np.array([sy]))
        r, c = ds.grid.lonlat_to_indices(lon, lat)
        cells[sid] = (int(r[0]), int(c[0]))
    return cells


def covariate_block_for_hour(ds, t, keep, target_ids, cells):
    """Direct, vectorized version of _build_x evaluated ONLY at the station
    cells, with each target station held out of its own IDW/KNN (leakage guard).
    Returns {target_sid: [23-channel covariate vector]} matching _build_x order:
      [idw, knn_val_near, knn_dist_near, knn_count, elev, slope, asp_sin,
       asp_cos, hod_sin, hod_cos, doy_sin, doy_cos, cos_sza,
       <9 z-scored HRRR fields>, idw_resid].
    Skips the full-tile meshgrid: the cKDTree is queried at the station cells,
    and HRRR is read at station (row,col) from the cached per-hour timestep."""
    from scipy.spatial import cKDTree
    from src.data.tile_dataset import solar_cos_zenith
    grid = ds.grid
    tt = np.datetime64(t, "ns")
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

    out = {}
    for j, tgt in enumerate(ids):
        if tgt not in target_ids:
            continue
        r, c = cells[tgt]
        sx, sy = ds.sta_xy[tgt]
        # _build_x evaluates every channel at the CELL CENTER (its meshgrid uses
        # grid.x_coords[c]/y_coords[r]), not the station's exact coordinate. Match
        # that, or knn_dist_near / cos_sza drift by a sub-grid-cell rounding.
        cx = float(ds.grid.x_coords[c]); cy = float(ds.grid.y_coords[r])
        mask = np.arange(len(ids)) != j           # held-in = all but target
        h_xy = xy[mask]; h_norm = norm_vals[mask]
        if h_xy.shape[0] == 0:
            continue
        tree = cKDTree(h_xy)
        kk = min(ds.cfg.k, h_xy.shape[0])
        dist, idx = tree.query([cx, cy], k=kk)        # cell center, 1-D -> (kk,)
        dist = np.atleast_1d(dist).astype(np.float64)
        idx = np.atleast_1d(idx)
        w = 1.0 / np.maximum(dist, 1.0) ** ds.cfg.idw_power
        idw = float((w * h_norm[idx]).sum() / w.sum())
        knn_val_near = float(h_norm[idx[0]])
        knn_dist_near = float(np.exp(-dist[0] / 50_000.0))
        knn_count = float(kk / ds.cfg.k)
        elev = float((ds.elev_grid[r, c] - ds._elev_mean) / ds._elev_std)
        slope = float(ds.slope[r, c]); asp_s = float(ds.asp_sin[r, c]); asp_c = float(ds.asp_cos[r, c])
        clon, clat = grid.xy_to_lonlat(np.array([cx]), np.array([cy]))   # cell center
        cos_sza = float(solar_cos_zenith(clat, clon, t).reshape(-1)[0])
        chans = [idw, knn_val_near, knn_dist_near, knn_count, elev, slope, asp_s, asp_c,
                 float(hod_sin), float(hod_cos), float(doy_sin), float(doy_cos), cos_sza]
        idw_resid = 0.0
        if full is not None:
            for f in ds.hrrr_fields:
                mu, sd = ds._hrrr_norm[f]
                chans.append(float((full[f][r, c] - mu) / sd))
                if f == match_field:
                    phys = float(full[f][r, c])
                    if f in ("t2m", "d2m"): phys -= 273.15
                    elif f == "sp": phys /= 100.0
                    idw_resid = idw - float(ds._normalize(np.array([phys]))[0])
            chans.append(idw_resid)
        else:
            chans.extend([0.0] * len(ds.hrrr_fields)); chans.append(0.0)
        out[tgt] = chans
    return out


def feature_names(n_cov, k):
    names = []
    for i in range(k):
        names += [f"nbr{i}_val", f"nbr{i}_dist", f"nbr{i}_delev"]
    names += [f"cov{j}" for j in range(n_cov)]
    names += ["hod_sin", "hod_cos", "doy_sin", "doy_cos"]
    return names


def assemble_rows(ds, hours, k, T, loo, want_meta=False):
    """Build (X, y, [meta]) over `hours`, DIRECT-SAMPLED (no _build_x per row).
    Each target station is held out of its own neighbor pool and its own IDW/KNN
    covariate channels -- identical to the U-Net leave-station-out protocol."""
    sta_xy = ds.sta_xy
    elev_map = ds.sta_elev
    cells = station_cells(ds)
    X, y, meta = [], [], []
    n_cov = None
    for ti, t in enumerate(hours):
        keep = ds._by_time.get(t)
        if not keep:
            continue
        target_ids = {sid for sid, _ in keep}
        cov_block = covariate_block_for_hour(ds, t, keep, target_ids, cells)
        for sid, obs in keep:
            cov = cov_block.get(sid)
            if cov is None:
                continue
            if n_cov is None:
                n_cov = len(cov)
            sx, sy = sta_xy[sid]
            t_elev = float(elev_map.get(sid)) if sid in elev_map else None
            nbr = neighbor_features(sx, sy, keep, {sid}, sta_xy, elev_map, t_elev, k)
            X.append(nbr + cov + time_features(t))
            y.append(float(obs))
            if want_meta:
                meta.append((sid, np.datetime64(t),
                             t_elev if t_elev is not None else np.nan))
        if ti % 1000 == 0:
            print(f"  {ti}/{len(hours)} hours, {len(y)} rows")
    return (np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32),
            meta, n_cov, True)


# --------------------------------------------------------------------------- #
# train / predict
# --------------------------------------------------------------------------- #
def lgb_params(objective, alpha=None):
    p = dict(objective=objective, learning_rate=0.05, num_leaves=63,
             min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, max_depth=-1, verbosity=-1, num_threads=0)
    if alpha is not None:
        p["alpha"] = alpha
    return p


def train(args):
    ds, cfg = build_dataset(args.variable, TRAIN_START, TRAIN_END, args.checkpoint)
    hours = sorted(t for t in ds._by_time.keys()
                   if np.datetime64(TRAIN_START) <= np.datetime64(t) < np.datetime64(TRAIN_END))
    if args.train_stride > 1:
        hours = hours[::args.train_stride]
    if args.max_hours:
        hours = hours[:args.max_hours]
    print(f"TRAIN {args.variable}: {len(hours)} hours (stride {args.train_stride}, tile {args.tile})")
    X, y, _, n_cov, _ = assemble_rows(ds, hours, args.k, args.tile, loo=False)
    print(f"  built {len(y):,} training rows, {X.shape[1]} features")
    fnames = feature_names(n_cov, args.k)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    is_q = args.variable in QUANTILE_VARS
    n_round = args.num_boost_round

    if is_q:
        for a in QUANTILES:
            dtr = lgb.Dataset(X, label=y, feature_name=fnames)
            bst = lgb.train(lgb_params("quantile", a), dtr, num_boost_round=n_round)
            out = MODEL_DIR / f"lgbm_{args.variable}_q{int(a*100):02d}.txt"
            bst.save_model(str(out)); print(f"  saved {out.name}")
    else:
        dtr = lgb.Dataset(X, label=y, feature_name=fnames)
        bst = lgb.train(lgb_params("regression"), dtr, num_boost_round=n_round)
        out = MODEL_DIR / f"lgbm_{args.variable}.txt"
        bst.save_model(str(out)); print(f"  saved {out.name}")

    meta = dict(variable=args.variable, k=args.k, tile=args.tile, n_cov=n_cov,
                quantile=is_q, quantiles=QUANTILES if is_q else None,
                feature_names=fnames, n_train_rows=int(len(y)),
                train_stride=args.train_stride, num_boost_round=n_round)
    (MODEL_DIR / f"lgbm_{args.variable}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  wrote meta; training complete.")


def predict(args):
    is_q = args.variable in QUANTILE_VARS
    meta_p = MODEL_DIR / f"lgbm_{args.variable}_meta.json"
    if not meta_p.exists():
        sys.stderr.write(f"ERROR: no trained model meta at {meta_p}. Train first.\n"); sys.exit(2)
    meta = json.loads(meta_p.read_text())
    k, T = meta["k"], meta["tile"]
    if is_q:
        boosters = {a: lgb.Booster(model_file=str(MODEL_DIR / f"lgbm_{args.variable}_q{int(a*100):02d}.txt"))
                    for a in QUANTILES}
    else:
        booster = lgb.Booster(model_file=str(MODEL_DIR / f"lgbm_{args.variable}.txt"))

    start, end = f"{args.year}-01-01", f"{args.year+1}-01-01"
    ds, cfg = build_dataset(args.variable, start, end, args.checkpoint)
    hours = sorted(t for t in ds._by_time.keys()
                   if np.datetime64(start) <= np.datetime64(t) < np.datetime64(end))
    if args.max_hours:
        hours = hours[:args.max_hours]
    print(f"PREDICT {args.variable} {args.year}: {len(hours)} hours (LOO)")
    X, y, mrows, n_cov, _ = assemble_rows(ds, hours, k, T, loo=True, want_meta=True)
    if n_cov != meta["n_cov"]:
        sys.stderr.write(f"ERROR: covariate count {n_cov} != trained {meta['n_cov']}. "
                         "Dataset/feature mismatch -- do not trust output.\n"); sys.exit(3)
    print(f"  built {len(y):,} prediction rows")

    if is_q:
        preds = {a: boosters[a].predict(X) for a in QUANTILES}
        y_pred = preds[0.5]   # median is the point estimate
    else:
        y_pred = booster.predict(X)

    sids = [m[0] for m in mrows]
    times = np.array([np.datetime64(m[1], "ns") for m in mrows], dtype="datetime64[ns]")
    elevs = np.array([m[2] for m in mrows], dtype="float64")
    cols = {"station_id": sids, "y_true": y.astype("float64"),
            "y_pred": np.asarray(y_pred, dtype="float64"),
            "elev_m": elevs, "time": times}
    if is_q:
        for a in QUANTILES:
            cols[f"q{int(a*100):02d}"] = np.asarray(preds[a], dtype="float64")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"preds_{args.variable}_{start}_{end}_lgbm.parquet"
    pl.DataFrame(cols).write_parquet(str(out))
    bias = float(np.mean(np.asarray(y_pred) - y))
    rmse = float(np.sqrt(np.mean((np.asarray(y_pred) - y) ** 2)))
    print(f"  wrote {out.name}  (n={len(y):,}, RMSE={rmse:.4f}, bias={bias:+.4f})")


def verify(args):
    """Prove the direct sampler reproduces _build_x channel-for-channel on a few
    station-hours, so the speedup is provably exact (not approximate)."""
    ds, cfg = build_dataset(args.variable, "2024-01-01", "2024-01-15", args.checkpoint)
    cells = station_cells(ds)
    hours = sorted(t for t in ds._by_time.keys())[:args.verify_hours or 3]
    T = 12
    worst = 0.0
    n_checked = 0
    for t in hours:
        keep = ds._by_time.get(t)
        if not keep:
            continue
        ids = [s for s, _ in keep]
        block = covariate_block_for_hour(ds, t, keep, set(ids), cells)
        for sid in ids[:args.verify_stations or 5]:
            # reference: _build_x on a tile centered on sid, with sid held OUT
            sx, sy = ds.sta_xy[sid]
            r, c = cells[sid]
            ny, nx = ds.grid.shape
            r0 = int(np.clip(r - T // 2, 0, max(0, ny - T)))
            c0 = int(np.clip(c - T // 2, 0, max(0, nx - T)))
            r1, c1 = min(r0 + T, ny), min(c0 + T, nx)
            rr, cc = r - r0, c - c0
            if not (0 <= rr < (r1 - r0) and 0 <= cc < (c1 - c0)):
                continue
            held_in = [(s2, v2, *ds.sta_xy[s2]) for s2, v2 in keep if s2 != sid]
            hod = int((np.datetime64(t, "ns") - np.datetime64(t, "ns").astype("datetime64[D]"))
                      / np.timedelta64(1, "h"))
            a_h = 2 * np.pi * hod / 24.0
            x = ds._build_x(np.datetime64(t), r0, r1, c0, c1, held_in,
                            np.sin(a_h), np.cos(a_h))
            ref = np.array([float(x[ch, rr, cc]) for ch in range(x.shape[0])])
            got = np.array(block[sid])
            d = float(np.nanmax(np.abs(ref - got)))
            worst = max(worst, d); n_checked += 1
            if d > 1e-4:
                bad = int(np.nanargmax(np.abs(ref - got)))
                print(f"  MISMATCH {sid} @ {t}: channel {bad} ref={ref[bad]:.5f} "
                      f"got={got[bad]:.5f} (Δ={d:.2e})")
    print(f"\nverified {n_checked} station-hours; max abs channel diff = {worst:.2e}")
    print("PASS — direct sampler matches _build_x" if worst < 1e-4
          else "FAIL — direct sampler diverges from _build_x; do not trust speedup")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict", "verify"])
    ap.add_argument("--variable", required=True)
    ap.add_argument("--year", type=int, help="prediction year (predict mode)")
    ap.add_argument("--verify-hours", type=int, default=3, help="hours to check (verify mode)")
    ap.add_argument("--verify-stations", type=int, default=5, help="stations/hour to check (verify mode)")
    ap.add_argument("--checkpoint", default=None, help="for norm_stats; default unet_<var>_final3yr_hrrr.pt")
    ap.add_argument("--k", type=int, default=8, help="nearest stations (default 8)")
    ap.add_argument("--tile", type=int, default=12, help="covariate sampling tile (small; default 12)")
    ap.add_argument("--train-stride", type=int, default=6,
                    help="subsample every Nth training hour for speed (default 6; trees need far "
                         "fewer than every hour). Prediction is always full-resolution.")
    ap.add_argument("--num-boost-round", type=int, default=600)
    ap.add_argument("--max-hours", type=int, default=0, help="cap hours (smoke test)")
    args = ap.parse_args()
    if args.mode == "predict" and not args.year:
        sys.stderr.write("ERROR: --year required in predict mode\n"); sys.exit(2)
    {"train": train, "predict": predict, "verify": verify}[args.mode](args)


if __name__ == "__main__":
    main()
