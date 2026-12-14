#!/usr/bin/env python
"""Localize the HRRR training freeze.

Builds the TileDataset exactly as training does, then exercises the data path
in stages with faulthandler armed. If any stage blocks for >60s, Python dumps
the live stack trace (showing the exact file:line it is stuck on) and exits, so
a hang produces a diagnosis instead of an indefinite freeze.

Stages, in order:
  1. dataset __init__         (norm-stats reads over the HRRR cube)
  2. single sample, no workers (pure _build_x / _hrrr_tile read+compute)
  3. a few more single samples (cache warm/cold behavior)
  4. DataLoader with 8 workers  (fork / worker interaction)

Usage:
    python scripts/diagnose_freeze.py
    python scripts/diagnose_freeze.py --timeout 120 --workers 8
"""
import argparse
import faulthandler
import sys
import time

import numpy as np


def _worker_init(worker_id):
    """Cap every numeric/IO thread pool we know of inside a worker."""
    import os
    for var in ("OMP_NUM_THREADS", "BLOSC_NTHREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    for mod, fn in (("numcodecs.blosc", "set_nthreads"),
                    ("blosc", "set_nthreads")):
        try:
            m = __import__(mod, fromlist=[fn]); getattr(m, fn)(1)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=60,
                    help="seconds before dumping the stack and exiting")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--spawn", action="store_true",
                    help="use spawn multiprocessing context (default: fork)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--prefetch", type=int, default=2,
                    help="DataLoader prefetch_factor (queue pressure knob)")
    ap.add_argument("--num-batches", type=int, default=5,
                    help="how many batches to pull in stage [4]")
    ap.add_argument("--variable", default="air_temperature")
    ap.add_argument("--train-start", default="2024-07-01T00")
    ap.add_argument("--train-end", default="2024-07-25T00")
    ap.add_argument("--hrrr", default="data/cache/hrrr/covariate_hrrr.zarr")
    ap.add_argument("--cache", default="data/cache/stations.parquet")
    ap.add_argument("--static", default="data/static/static.zarr")
    args = ap.parse_args()

    # if anything blocks longer than --timeout, dump all thread stacks & exit
    faulthandler.dump_traceback_later(args.timeout, exit=True)

    sys.path.insert(0, ".")
    from src.utils.grid import GridSpec
    from src.data.tile_dataset import TileDataset, TileDatasetConfig

    grid = GridSpec()
    times = np.arange(args.train_start, args.train_end, np.timedelta64(1, "h"),
                      dtype="datetime64[h]").astype("datetime64[ns]")

    print(">>> [1] building dataset (use_hrrr=True)...", flush=True)
    t0 = time.time()
    ds = TileDataset(
        TileDatasetConfig(variable=args.variable, tile=256,
                          samples_per_epoch=4000, use_hrrr=True),
        grid, args.cache, args.static,
        times=times, split="train", hrrr_zarr=args.hrrr)
    print(f">>> [1] dataset built in {time.time()-t0:.1f}s, len={len(ds)}", flush=True)

    print(">>> [2] pulling sample 0 (single process, no workers)...", flush=True)
    t0 = time.time()
    s = ds[0]
    print(f">>> [2] sample 0 OK in {time.time()-t0:.2f}s  x={tuple(s['x'].shape)}", flush=True)

    print(">>> [3] pulling 3 more single samples...", flush=True)
    for i in range(1, 4):
        t0 = time.time()
        _ = ds[i]
        print(f"    sample {i}: {time.time()-t0:.2f}s", flush=True)

    print(">>> [3b] pickling the dataset (what spawn does per worker)...", flush=True)
    import pickle
    t0 = time.time()
    blob = pickle.dumps(ds)
    print(f">>> [3b] pickle.dumps OK in {time.time()-t0:.2f}s, size={len(blob)/1e6:.1f} MB", flush=True)
    t0 = time.time()
    ds2 = pickle.loads(blob)
    print(f">>> [3b] pickle.loads (rebuilds heavy state) OK in {time.time()-t0:.2f}s, len={len(ds2)}", flush=True)
    s = ds2[0]
    print(f">>> [3b] sample from unpickled ds OK  x={tuple(s['x'].shape)}", flush=True)

    mode = "spawn" if args.spawn else "fork(default)"
    print(f">>> [4] DataLoader: workers={args.workers} batch={args.batch} "
          f"prefetch={args.prefetch} mode={mode} ...", flush=True)
    from torch.utils.data import DataLoader
    collate = getattr(ds, "collate", None)
    mp_ctx = None
    if args.spawn and args.workers > 0:
        import multiprocessing as _mp
        mp_ctx = _mp.get_context("spawn")
    kw = dict(batch_size=args.batch, num_workers=args.workers, collate_fn=collate,
              worker_init_fn=_worker_init if args.workers else None,
              multiprocessing_context=mp_ctx)
    if args.workers > 0:
        kw["prefetch_factor"] = args.prefetch
    dl = DataLoader(ds, **kw)
    it = iter(dl)
    for b in range(args.num_batches):
        t0 = time.time()
        batch = next(it)
        print(f"    batch {b}: {time.time()-t0:.2f}s  x={tuple(batch['x'].shape)}", flush=True)
    print(f">>> [4] {args.num_batches} batches via {args.workers} workers OK", flush=True)

    faulthandler.cancel_dump_traceback_later()
    print(">>> ALL OK", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
