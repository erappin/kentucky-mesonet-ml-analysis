#!/usr/bin/env python3
"""train_csdi.py (v4) -- end-to-end CSDI gap-filler training driver.

v4 = v3 (true signatures, hourly cadence, tz-aware axes, cube+static
sampler, neighbor_ids, block_len_dist, introspected CSDITrainerConfig)
plus one change: the conformal-calibration phase runs on a STRIDED
SUBSET of the validation windows (--cal-stride, default 4). CQR needs
hundreds of nonconformity scores per variable, not tens of thousands;
at ~7 s per 32-sample/40-step window, full-2024 calibration would cost
~20 GPU-hours for no statistical gain. Stride 4 keeps ~2.5k windows
(~5 h); stride 8 keeps ~1.3k (~2.5 h). --cal-stride 1 restores the
full set.

Usage:
    python scripts/train_csdi.py --inspect
    python scripts/train_csdi.py --smoke
    python scripts/train_csdi.py --epochs 60 --batch 128
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("train_csdi")

DEF_STATION_CACHE = REPO / "data" / "cache" / "stations.parquet"
DEF_CUBE = REPO / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
DEF_STATIC = REPO / "data" / "static" / "static.zarr"
DEF_TENSOR_DIR = REPO / "data" / "processed" / "csdi_tensors"
DEF_CKPT_DIR = REPO / "checkpoints"
CADENCE_MIN = 60          # QC'd cache is hourly (verified)


# ----------------------------------------------------------------------
# Tensor builders
# ----------------------------------------------------------------------
def build_values_mask(cache_path: Path, station_ids: list[str],
                      times: pd.DatetimeIndex):
    """(n_stations, V, T) values + mask from the long-format hourly cache.
    ``times`` must be tz-aware UTC. Variables SORTED (matches window_for)."""
    assert times.tz is not None, "times axis must be tz-aware UTC"
    log.info("Loading station cache %s", cache_path)
    df = (pl.scan_parquet(cache_path)
          .filter(pl.col("station_id").is_in(station_ids)
                  & pl.col("time").is_between(times[0], times[-1]))
          .collect())
    variables = sorted(df["variable"].unique().to_list())
    log.info("%d rows, %d variables: %s", len(df), len(variables), variables)

    S, V, T = len(station_ids), len(variables), len(times)
    values = np.zeros((S, V, T), dtype=np.float32)
    mask = np.zeros((S, V, T), dtype=np.float32)

    s_idx = {sid: i for i, sid in enumerate(station_ids)}
    v_idx = {v: i for i, v in enumerate(variables)}
    t_idx = pd.Series(np.arange(T), index=times)

    sub = df.filter(pl.col("is_valid"))
    sub_times = pd.DatetimeIndex(pd.to_datetime(sub["time"].to_numpy(),
                                                utc=True))
    ti = t_idx.reindex(sub_times).to_numpy()
    ok = np.isfinite(ti)
    si = np.array([s_idx[s] for s in sub["station_id"].to_list()])
    vi = np.array([v_idx[v] for v in sub["variable"].to_list()])
    val = sub["value"].to_numpy().astype(np.float32)
    ok &= np.isfinite(val)
    ti = ti[ok].astype(np.int64)
    values[si[ok], vi[ok], ti] = val[ok]
    mask[si[ok], vi[ok], ti] = 1.0
    log.info("values/mask built: %s, valid fraction %.3f",
             values.shape, mask.mean())
    # Per-variable coverage: catches a systematically empty channel.
    for j, v in enumerate(variables):
        log.info("  valid fraction %-8s %.3f", v, mask[:, j, :].mean())
    if mask.mean() < 0.01:
        log.warning("Valid fraction < 1%% -- time-axis mismatch likely.")
    return values, mask, variables


def normalize_per_variable(values, mask):
    """Per-variable standardization over valid entries; stats returned.
    CHECK CSDITrainer does not also normalize (--normalize off if so)."""
    V = values.shape[1]
    means = np.zeros(V, dtype=np.float32)
    stds = np.ones(V, dtype=np.float32)
    out = values.copy()
    for v in range(V):
        m = mask[:, v, :] > 0
        if m.any():
            vals = values[:, v, :][m]
            means[v] = vals.mean()
            stds[v] = max(vals.std(), 1e-6)
            out[:, v, :] = (values[:, v, :] - means[v]) / stds[v]
            out[:, v, :][~m] = 0.0
    return out, means, stds


def _neighbor_ids(meta: pd.DataFrame, station_ids: list[str],
                  k: int = 8) -> np.ndarray:
    """(S, K) nearest-neighbor indices into the station axis, replicating
    NeighborIndex's planar KD-tree (lat, lon*cos(mean lat)), self
    excluded; K clipped to S-1 for small smoke runs."""
    from scipy.spatial import cKDTree
    md = meta.set_index("station_id").loc[station_ids]
    lat = md["latitude"].to_numpy()
    lon = md["longitude"].to_numpy()
    coords = np.stack([lat, lon * np.cos(np.deg2rad(lat.mean()))], axis=-1)
    tree = cKDTree(coords)
    k_eff = min(k, len(station_ids) - 1)
    out = np.zeros((len(station_ids), k_eff), dtype=np.int64)
    for i in range(len(station_ids)):
        q = np.array([lat[i], lon[i] * np.cos(np.deg2rad(lat[i]))])
        _, idx = tree.query(q, k=k_eff + 1)
        out[i] = [j for j in np.atleast_1d(idx) if j != i][:k_eff]
    log.info("neighbor_ids built: %s (k=%d)", out.shape, k_eff)
    return out


def _block_len_dist(mask: np.ndarray, seq_len: int) -> np.ndarray:
    """Empirical outage-length distribution (hourly steps) from the
    training mask: run lengths of consecutive missing steps, pooled over
    stations and variables, clipped to seq_len."""
    gaps = []
    miss = (mask == 0)
    for si in range(miss.shape[0]):
        for vi in range(miss.shape[1]):
            m = miss[si, vi]
            if m.all() or not m.any():
                continue
            d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
            gaps.extend((np.where(d == -1)[0] - np.where(d == 1)[0]).tolist())
    bld = (np.clip(np.array(gaps, dtype=np.int64), 1, seq_len)
           if gaps else np.array([1], dtype=np.int64))
    log.info("block_len_dist: %d gaps, median %d, max %d (clipped to %d)",
             len(bld), int(np.median(bld)), int(bld.max()), seq_len)
    return bld


def _load_station_coords(ids_in_cache: list[str]) -> pd.DataFrame:
    """Station lat/lon via MesonetLoader + the Fall2025 sites CSV --
    the SAME loader the fill path uses."""
    from src.data.mesonet_loader import MesonetLoader
    loader = MesonetLoader(
        data_dir=REPO / "KYmesDATA_2020_2025",
        qc_cfg=None,
        metadata_csv=REPO / "KYmesDATA_2021_2025" / "KYMN_Fall2025_Sites.csv",
    )
    md = loader.load_metadata()
    if md.empty:
        raise FileNotFoundError(
            "load_metadata() returned empty -- check metadata_csv path.")
    need = {"station_id", "latitude", "longitude"}
    missing = need - set(md.columns)
    if missing:
        raise KeyError(f"metadata lacks {missing}; loader rename map may "
                       f"need extending (got {list(md.columns)})")
    md = md[md["station_id"].isin(ids_in_cache)]
    log.info("Station coords via MesonetLoader: %d of %d cache stations",
             len(md), len(ids_in_cache))
    if len(md) < len(ids_in_cache):
        absent = sorted(set(ids_in_cache) - set(md["station_id"]))
        log.warning("In cache but NOT in sites CSV (dropped): %s", absent)
    return md[["station_id", "latitude", "longitude"]].reset_index(drop=True)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--station-cache", type=Path, default=DEF_STATION_CACHE)
    ap.add_argument("--cube", type=Path, default=DEF_CUBE)
    ap.add_argument("--static", type=Path, default=DEF_STATIC)
    ap.add_argument("--cache-root", type=Path, default=None,
                    help="compat shim: cube/static derived from this root")
    ap.add_argument("--tensor-dir", type=Path, default=DEF_TENSOR_DIR)
    ap.add_argument("--ckpt-dir", type=Path, default=DEF_CKPT_DIR)
    ap.add_argument("--train-start", default="2021-01-01")
    ap.add_argument("--train-end", default="2023-12-31T23:00")
    ap.add_argument("--val-start", default="2024-01-01")
    ap.add_argument("--val-end", default="2024-12-31T23:00")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=72,
                    help="window length in HOURLY steps (72 = 3 days)")
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--k-neighbors", type=int, default=8)
    ap.add_argument("--normalize", choices=["on", "off"], default="on")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--cal-stride", type=int, default=4,
                    help="calibrate on every Nth validation window "
                         "(1 = all; 4 ~= 2.5k windows / ~5 GPU-h)")
    ap.add_argument("--limit-stations", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--rebuild-tensors", action="store_true")
    args = ap.parse_args()

    if args.cache_root is not None:
        args.cube = args.cache_root / "hrrr" / "covariate_hrrr.zarr"
        args.static = args.cache_root.parent / "static" / "static.zarr"

    from src.imputation.training import CSDITrainer, CSDIWindowDataset  # noqa
    from src.imputation.csdi import CSDIConfig                          # noqa
    from src.features.station_covariates import (                       # noqa
        StationCovariateSampler, N_CHANNELS)

    if args.inspect:
        for obj in [CSDIWindowDataset.__init__, CSDITrainer.__init__,
                    getattr(CSDITrainer, "fit", None)]:
            if obj is not None:
                print(f"\n{obj.__qualname__}{inspect.signature(obj)}")
        try:
            from src.imputation.training import calibrate
            print(f"\ncalibrate{inspect.signature(calibrate)}")
        except ImportError:
            print("\ncalibrate not importable")
        try:
            from src.imputation.training import CSDITrainerConfig
            print("\nCSDITrainerConfig fields:")
            for f in dataclasses.fields(CSDITrainerConfig):
                d = ("<required>" if f.default is dataclasses.MISSING
                     and f.default_factory is dataclasses.MISSING
                     else f.default)
                print(f"  {f.name}: {f.type} = {d!r}")
        except Exception as e:
            print("CSDITrainerConfig not inspectable:", e)
        print(f"\nsampler channels ({N_CHANNELS}): see CHANNEL_NAMES in "
              "src/features/station_covariates.py")
        return 0

    if args.smoke:
        args.train_end = "2021-01-31T23:00"
        args.val_start, args.val_end = "2021-02-01", "2021-02-07T23:00"
        args.epochs = 2
        args.limit_stations = args.limit_stations or 3
        args.cal_stride = 1
        log.info("SMOKE: 1 month train / 1 wk val / %d stations / 2 epochs",
                 args.limit_stations)

    # ---------------- Stations + sampler ----------------
    ids_in_cache = (pl.scan_parquet(args.station_cache)
                    .select("station_id").unique().collect()
                    ["station_id"].to_list())
    meta = _load_station_coords(ids_in_cache)
    station_ids = sorted(meta["station_id"].tolist())
    if args.limit_stations:
        station_ids = station_ids[: args.limit_stations]
        meta = meta[meta["station_id"].isin(station_ids)]
    log.info("%d stations", len(station_ids))

    sampler = StationCovariateSampler(cube_path=args.cube,
                                      static_path=args.static,
                                      metadata=meta)

    def make_split(tag, t0, t1):
        times = pd.date_range(t0, t1, freq=f"{CADENCE_MIN}min", tz="UTC")
        args.tensor_dir.mkdir(parents=True, exist_ok=True)
        npz = args.tensor_dir / f"csdi_{tag}_{len(station_ids)}stn.npz"
        if npz.exists() and not args.rebuild_tensors:
            log.info("Reusing cached tensors %s", npz)
            z = np.load(npz, allow_pickle=True)
            return (z["values"], z["mask"], z["side"],
                    list(z["variables"]), times)
        values, mask, variables = build_values_mask(
            args.station_cache, station_ids, times)
        side = sampler.sample_stations(station_ids, times)
        assert side.shape == (len(station_ids), N_CHANNELS, len(times))
        log.info("side tensor NaN fraction: %.1f%%",
                 100 * float(np.isnan(side).mean()))
        tmp = npz.with_name(npz.stem + ".tmp.npz")   # savez appends .npz!
        np.savez_compressed(
            tmp, values=values, mask=mask, side=side,
            variables=np.array(variables),
            station_ids=np.array(station_ids),
            times=times.tz_convert("UTC").tz_localize(None)
                       .to_numpy(dtype="datetime64[ns]"))
        os.replace(tmp, npz)
        log.info("Wrote %s", npz)
        return values, mask, side, variables, times

    tr_vals, tr_mask, tr_side, variables, _ = make_split(
        "train", args.train_start, args.train_end)
    va_vals, va_mask, va_side, _, _ = make_split(
        "val", args.val_start, args.val_end)

    norm_path = args.tensor_dir / "csdi_norm_stats.npz"
    if args.normalize == "on":
        tr_vals, means, stds = normalize_per_variable(tr_vals, tr_mask)
        va_vals = ((va_vals - means[None, :, None]) / stds[None, :, None]
                   * va_mask + 0.0)
        np.savez(norm_path, means=means, stds=stds,
                 variables=np.array(variables))
        log.info("Normalized per variable; stats -> %s", norm_path)

    for arr, nm in [(tr_side, "train side"), (va_side, "val side")]:
        frac = np.isnan(arr).mean()
        if frac:
            log.info("%s: %.1f%% NaN -> 0", nm, 100 * frac)
        np.nan_to_num(arr, copy=False)

    # ---------------- Dataset + loaders ----------------
    neighbor_ids = _neighbor_ids(meta, station_ids, k=args.k_neighbors)
    bld = _block_len_dist(tr_mask, args.seq_len)

    train_ds = CSDIWindowDataset(tr_vals, tr_mask, tr_side, neighbor_ids,
                                 seq_len=args.seq_len, stride=args.stride)
    val_ds = CSDIWindowDataset(va_vals, va_mask, va_side, neighbor_ids,
                               seq_len=args.seq_len, stride=args.seq_len)
    log.info("train windows: %d | val windows: %d", len(train_ds), len(val_ds))

    from torch.utils.data import DataLoader, Subset
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=2, pin_memory=True)

    # ---------------- Trainer config by introspection ----------------
    from src.imputation.training import CSDITrainerConfig
    csdi_cfg = CSDIConfig(n_vars=len(variables), seq_len=args.seq_len,
                          n_side=N_CHANNELS)
    fld = {f.name: f for f in dataclasses.fields(CSDITrainerConfig)}
    cand = {"csdi": csdi_cfg, "csdi_cfg": csdi_cfg, "model_cfg": csdi_cfg,
            "cfg": csdi_cfg, "model": csdi_cfg,
            "epochs": args.epochs, "n_epochs": args.epochs,
            "max_epochs": args.epochs,
            "batch_size": args.batch, "device": "cuda",
            "lr": 2e-4, "learning_rate": 2e-4}
    kw = {k: v for k, v in cand.items() if k in fld}
    req = [n for n, f in fld.items()
           if f.default is dataclasses.MISSING
           and f.default_factory is dataclasses.MISSING and n not in kw]
    log.info("CSDITrainerConfig fields: %s", sorted(fld))
    log.info("Filling: %s", sorted(kw))
    if req:
        log.error("CSDITrainerConfig requires fields with no mapping: %s "
                  "-- add them to `cand` in scripts/train_csdi.py", req)
        return 2
    tcfg = CSDITrainerConfig(**kw)

    # Mac-lineage sweep: any device-ish field mentioning mps -> cuda.
    import torch
    for f in dataclasses.fields(CSDITrainerConfig):
        v = getattr(tcfg, f.name, None)
        if isinstance(v, str) and "mps" in v.lower():
            setattr(tcfg, f.name, "cuda")
            log.info("Overrode tcfg.%s: %r -> 'cuda'", f.name, v)
        elif isinstance(v, torch.device) and v.type == "mps":
            setattr(tcfg, f.name, torch.device("cuda"))
            log.info("Overrode tcfg.%s: mps -> cuda (torch.device)", f.name)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    trainer = CSDITrainer(tcfg, train_loader, val_loader, bld, args.ckpt_dir)
    ckpt = trainer.fit()
    log.info("Training done. Checkpoint: %s", ckpt)

    # ---------------- Conformal calibration (strided subset) ----------
    from src.imputation.training import calibrate
    net = getattr(trainer, "net", None) or getattr(trainer, "model", None)
    log.warning("calibrate() has NO n_strata parameter (verified via "
                "--inspect): conformal fit is unstratified; the decile-CQR "
                "claim for precip/gust does NOT hold until "
                "calibrate()/ConformalCalibrator grow an n_strata path.")
    if args.cal_stride > 1:
        cal_ds = Subset(val_ds, list(range(0, len(val_ds), args.cal_stride)))
        log.info("Calibration on strided subset: %d of %d windows "
                 "(--cal-stride %d)", len(cal_ds), len(val_ds),
                 args.cal_stride)
        cal_loader = DataLoader(cal_ds, batch_size=args.batch, shuffle=False,
                                num_workers=2, pin_memory=True)
    else:
        cal_loader = val_loader
    cal = calibrate(net, cal_loader, csdi_cfg, bld, alpha=args.alpha)
    cal_path = args.ckpt_dir / "conformal.json"
    if hasattr(cal, "save"):
        cal.save(cal_path)
    log.info("Conformal calibrator -> %s", cal_path)

    sampler.close()
    log.info("ALL PHASES COMPLETE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
