#!/usr/bin/env python3
"""train_csdi.py (v2) -- end-to-end CSDI gap-filler training driver.

v2 adapts to the verified data layout:
  * QC'd station cache is HOURLY (cadence 60 min), tz-aware UTC
    -> all time axes built with tz="UTC", CADENCE_MIN = 60.
  * Covariates come from the consolidated HRRR cube
    (data/cache/hrrr/covariate_hrrr.zarr, 9 fields) + static.zarr
    (4 terrain fields) via StationCovariateSampler v2 (13 channels).
  * seq_len default 72 (3-day window at hourly cadence), stride 24.

Phases:
  1. Build (n_stations, V, T) values/mask tensors from the station
     cache (variables SORTED, matching NeighborIndex.window_for).
  2. Build (n_stations, C, T) side tensor via the shared sampler
     (same code path as runtime fills -> no train/serve skew).
  3. CSDIWindowDataset train/val, CSDIConfig, CSDITrainer, fit.
  4. Conformal calibration on the validation year (n_strata=10 for
     precip/gust if calibrate() supports it; loud warning otherwise).

ADAPTATION POINTS (###ADAPT###): CSDITrainer / CSDIWindowDataset
constructor signatures were not visible when writing this. Run
--inspect first; it prints the true signatures and exits.

Usage:
    python scripts/train_csdi.py --inspect
    python scripts/train_csdi.py --smoke
    python scripts/train_csdi.py --epochs 60
"""

from __future__ import annotations

import argparse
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

# ----------------------------------------------------------------------
# Defaults -- verified layout on typhoon-prod01.
# ----------------------------------------------------------------------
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
                      times: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Pivot the QC'd long-format cache to (n_stations, V, T) values + mask.

    ``times`` must be tz-aware UTC (the cache stores datetime[us, UTC]).
    Variables are SORTED alphabetically to match NeighborIndex.window_for.
    Missing entries -> value 0, mask 0 (finite inputs for CSDINet).
    """
    assert times.tz is not None, "times axis must be tz-aware UTC"
    log.info("Loading station cache %s", cache_path)
    lf = pl.scan_parquet(cache_path).filter(
        pl.col("station_id").is_in(station_ids)
        & pl.col("time").is_between(times[0], times[-1])
    )
    df = lf.collect()
    variables = sorted(df["variable"].unique().to_list())
    log.info("%d rows, %d variables: %s", len(df), len(variables), variables)

    S, V, T = len(station_ids), len(variables), len(times)
    values = np.zeros((S, V, T), dtype=np.float32)
    mask = np.zeros((S, V, T), dtype=np.float32)

    s_idx = {sid: i for i, sid in enumerate(station_ids)}
    v_idx = {v: i for i, v in enumerate(variables)}
    t_idx = pd.Series(np.arange(T), index=times)

    sub = df.filter(pl.col("is_valid"))
    sub_times = pd.DatetimeIndex(pd.to_datetime(sub["time"].to_numpy(), utc=True))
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
    if mask.mean() < 0.01:
        log.warning("Valid fraction < 1%% -- time-axis mismatch likely "
                    "(tz or cadence). Inspect before trusting training.")
    return values, mask, variables


def normalize_per_variable(values: np.ndarray, mask: np.ndarray):
    """Per-variable standardization over valid entries. CHECK whether
    CSDITrainer normalizes internally before relying on this
    (--normalize off if so); stats saved either way."""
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


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--station-cache", type=Path, default=DEF_STATION_CACHE)
    ap.add_argument("--cube", type=Path, default=DEF_CUBE)
    ap.add_argument("--static", type=Path, default=DEF_STATIC)
    ap.add_argument("--cache-root", type=Path, default=None,
                    help="compat shim: if given, cube/static derived as "
                         "<cache-root>/hrrr/covariate_hrrr.zarr and "
                         "<cache-root>/../static/static.zarr")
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
    ap.add_argument("--normalize", choices=["on", "off"], default="on")
    ap.add_argument("--n-strata-heavy", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--limit-stations", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="3 stations, 1 month, 2 epochs")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--rebuild-tensors", action="store_true")
    args = ap.parse_args()

    if args.cache_root is not None:
        args.cube = args.cache_root / "hrrr" / "covariate_hrrr.zarr"
        args.static = (args.cache_root.parent / "static" / "static.zarr")

    from src.imputation.training import CSDITrainer, CSDIWindowDataset  # noqa
    from src.imputation.csdi import CSDIConfig                          # noqa
    from src.features.station_covariates import (                       # noqa
        StationCovariateSampler, build_side_tensor, N_CHANNELS)

    if args.inspect:
        for obj in [CSDIWindowDataset.__init__, CSDITrainer.__init__,
                    getattr(CSDITrainer, "from_config", None),
                    getattr(CSDITrainer, "fit", None)]:
            if obj is not None:
                print(f"\n{obj.__qualname__}{inspect.signature(obj)}")
                doc = inspect.getdoc(obj)
                if doc:
                    print("  " + "\n  ".join(doc.splitlines()[:6]))
        try:
            from src.imputation.training import calibrate
            print(f"\ncalibrate{inspect.signature(calibrate)}")
        except ImportError:
            print("\ncalibrate not importable")
        print(f"\nsampler channels ({N_CHANNELS}): see CHANNEL_NAMES in "
              "src/features/station_covariates.py")
        return 0

    if args.smoke:
        args.train_end = "2021-01-31T23:00"
        args.val_start, args.val_end = "2021-02-01", "2021-02-07T23:00"
        args.epochs = 2
        args.limit_stations = args.limit_stations or 3
        log.info("SMOKE: 1 month train / 1 wk val / %d stations / 2 epochs",
                 args.limit_stations)

    # ---------------- Station metadata ----------------
    # The cache itself lacks lat/lon; pull ids from the cache and coords
    # from whichever metadata source exists.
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
        assert side.shape == (len(station_ids), N_CHANNELS, len(times)), \
            f"side {side.shape} misaligned with times {len(times)}"
        nanfrac = float(np.isnan(side).mean())
        log.info("side tensor NaN fraction: %.1f%% "
                 "(low single digits = healthy; ~100%% = time matching broken)",
                 100 * nanfrac)
        tmp = npz.with_suffix(".npz.tmp")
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

    # ---------------- Dataset + trainer ----------------
    # ###ADAPT### site 1: CSDIWindowDataset ctor -- confirm via --inspect.
    train_ds = CSDIWindowDataset(tr_vals, tr_mask, tr_side,
                                 seq_len=args.seq_len, stride=args.stride)
    val_ds = CSDIWindowDataset(va_vals, va_mask, va_side,
                               seq_len=args.seq_len, stride=args.seq_len)
    log.info("train windows: %d | val windows: %d", len(train_ds), len(val_ds))

    csdi_cfg = CSDIConfig(n_vars=len(variables), seq_len=args.seq_len,
                          n_side=N_CHANNELS)

    # ###ADAPT### site 2: CSDITrainer ctor -- try-chain over the two most
    # likely shapes; use --inspect output to fix if both miss (rc=2).
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    trainer = None
    for kwargs in (
        dict(cfg=csdi_cfg, train_ds=train_ds, val_ds=val_ds,
             epochs=args.epochs, batch_size=args.batch,
             ckpt_dir=args.ckpt_dir, device="cuda"),
        dict(csdi=csdi_cfg, train_dataset=train_ds, val_dataset=val_ds,
             epochs=args.epochs, batch_size=args.batch, device="cuda"),
    ):
        try:
            trainer = CSDITrainer(**kwargs)
            log.info("CSDITrainer accepted kwargs: %s", sorted(kwargs))
            break
        except TypeError as e:
            log.warning("CSDITrainer signature mismatch (%s); trying next", e)
    if trainer is None:
        log.error("Could not construct CSDITrainer -- run --inspect and "
                  "edit ###ADAPT### site 2.")
        return 2

    trainer.fit()
    log.info("Training done.")

    # ---------------- Conformal calibration ----------------
    from src.imputation.training import calibrate
    from torch.utils.data import DataLoader
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    net = getattr(trainer, "net", None) or getattr(trainer, "model", None)
    cal_kwargs = dict(alpha=args.alpha)
    sig = inspect.signature(calibrate)
    if "n_strata" in sig.parameters:
        cal_kwargs["n_strata"] = args.n_strata_heavy
        log.info("calibrate() supports n_strata -> %d", args.n_strata_heavy)
    else:
        log.warning("calibrate() has NO n_strata parameter: it hardcodes "
                    "n_strata=1, so the manuscript's decile-CQR claim for "
                    "precip/gust will NOT hold until calibrate() grows an "
                    "n_strata argument and this phase is re-run.")
    cal = calibrate(net, val_loader, csdi_cfg, **cal_kwargs)
    cal_path = args.ckpt_dir / "conformal.json"
    if hasattr(cal, "save"):
        cal.save(cal_path)
    log.info("Conformal calibrator -> %s", cal_path)

    sampler.close()
    log.info("ALL PHASES COMPLETE.")
    return 0


def _load_station_coords(ids_in_cache: list[str]) -> pd.DataFrame:
    """Station lat/lon: the QC'd cache has no coordinates, so pull them
    from the first metadata source that exists. Candidates in order;
    extend if your metadata lives elsewhere."""
    candidates = [
        REPO / "data" / "cache" / "station_metadata.parquet",
        REPO / "data" / "processed" / "station_metadata.parquet",
        REPO / "data" / "station_metadata.csv",
        REPO / "data" / "stations_meta.csv",
    ]
    for p in candidates:
        if p.exists():
            log.info("Station coords from %s", p)
            df = (pl.read_parquet(p) if p.suffix == ".parquet"
                  else pl.read_csv(p)).to_pandas()
            cols = {c.lower(): c for c in df.columns}
            df = df.rename(columns={cols.get("lat", "latitude"): "latitude",
                                    cols.get("lon", "longitude"): "longitude"})
            need = {"station_id", "latitude", "longitude"}
            if need.issubset(df.columns):
                return df[df["station_id"].isin(ids_in_cache)][list(need)]
            log.warning("%s lacks %s; trying next", p, need - set(df.columns))
    raise FileNotFoundError(
        "No station metadata with station_id/latitude/longitude found. "
        "Add the correct path to _load_station_coords() candidates in "
        "scripts/train_csdi.py -- coordinates are required to map "
        "stations onto the covariate grid.")


if __name__ == "__main__":
    sys.exit(main())
