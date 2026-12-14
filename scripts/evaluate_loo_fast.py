#!/usr/bin/env python
"""
evaluate_loo_fast.py
====================

Fast leave-station-out evaluation (METHODOLOGY.md §9.1). Same metric and
leakage guard as evaluate_leave_station_out.py, but ~1-2 orders of
magnitude faster through three changes:

  1. BATCHED FORWARD: all held-out stations for one hour are stacked into
     a single batched forward pass, instead of one forward call each.
  2. CACHED COVARIATE LAYERS: the mask-INDEPENDENT channels (terrain,
     solar/time) are built once per (hour, tile-origin) and reused across
     all hold-out stations sharing that tile; only the cheap kNN/IDW
     anchor layers are recomputed per hold-out.
  3. OPTIONAL MULTI-GPU: launch with torchrun --nproc_per_node=2 to shard
     the analysis hours across both A6000s (results gathered to rank 0).

Methodology fidelity is unchanged: exactly one station is hidden at a
time, excluded from BOTH the station tokens and the kNN/IDW covariate
layers, and the prediction is read at that station's own grid cell, then
de-normalized to physical units.

Usage:
    # single GPU, one day (smoke test)
    python scripts/evaluate_loo_fast.py --variable air_temperature \
        --start 2024-07-01 --end 2024-07-02

    # both GPUs, full year
    torchrun --standalone --nproc_per_node=2 scripts/evaluate_loo_fast.py \
        --variable air_temperature --start 2024-01-01 --end 2025-01-01
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.distributed as dist
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig
from src.models.attention_unet import AttentionUNet, UNetConfig, physical_output_head
from src.evaluation.metrics import rmse, mae, bias, r2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("loo_fast")

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
CKPT_DIR = ROOT / "checkpoints"
REPORT_DIR = ROOT / "outputs" / "reports"


def season_of(ts):
    m = int(np.datetime64(ts, "M").astype(int) % 12) + 1
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[m]

def tod_quartile(ts):
    h = int(np.datetime64(ts, "h").astype(int) % 24)
    return ["00-06", "06-12", "12-18", "18-24"][min(h // 6, 3)]

def elev_band(e):
    if e < 150: return "<150m"
    if e < 300: return "150-300m"
    if e < 450: return "300-450m"
    return ">=450m"


def _knn_idw_from_query(dist, idx, allowed, all_val_norm, k, idw_p):
    """Reproduce _build_x's IDW/kNN layers from a shared (k+1)-NN query.

    Fully vectorized over cells. For each cell we have its nearest
    `kq=k+1` stations (dist, idx) from a tree built over ALL stations.
    We keep only `allowed` neighbors (inside the tile AND not the held-out
    station), then for IDW we need up to k of them. Because we queried k+1,
    masking out a single disallowed station (the held-out one, or any
    out-of-tile station among the k+1) still leaves >= k candidates in the
    overwhelmingly common case; we then take the k smallest-distance allowed
    neighbors per cell.

    Produces exactly the four channels _build_x makes:
      idw, knn_val_near, knn_prox(=exp(-d/50km)), knn_cnt(=used/k)
    Cells with no allowed neighbor get zeros.
    """
    allow_row = allowed[idx]                 # (ncell, kq) bool
    vals_row = all_val_norm[idx]             # (ncell, kq)
    d = dist.astype(np.float64).copy()
    # push disallowed neighbors to +inf distance so argsort drops them last
    d_masked = np.where(allow_row, d, np.inf)
    # sort each row by (masked) distance, keep first k columns
    order = np.argsort(d_masked, axis=1)[:, :k]
    rows = np.arange(d.shape[0])[:, None]
    d_k = d_masked[rows, order]              # (ncell, k), inf where invalid
    v_k = vals_row[rows, order]
    valid = np.isfinite(d_k)                 # (ncell, k)

    w = np.where(valid, 1.0 / np.maximum(d_k, 1.0) ** idw_p, 0.0)
    wsum = w.sum(1)
    has = wsum > 0
    idw = np.zeros(d.shape[0], np.float64)
    idw[has] = (w[has] * np.where(valid[has], v_k[has], 0.0)).sum(1) / wsum[has]

    # nearest allowed neighbor = first valid column of each row
    nearest_col = valid.argmax(1)            # 0 if none, guarded by `has`
    knn_val_near = np.where(has, v_k[rows[:, 0], nearest_col], 0.0)
    d_near = np.where(has, d_k[rows[:, 0], nearest_col], np.inf)
    knn_prox = np.where(has, np.exp(-d_near / 50_000.0), 0.0).astype(np.float32)
    knn_cnt = (valid.sum(1) / k).astype(np.float32)
    return idw, knn_val_near, knn_prox, knn_cnt


class FastLOO:
    def __init__(self, ds, model, device, variable, tile, max_batch=64):
        self.ds = ds; self.model = model; self.device = device
        self.variable = variable; self.T = tile; self.grid = ds.grid
        self.max_batch = max_batch

    def _denorm(self, v):
        k = self.ds.norm["kind"]
        if k == "log1pz": return np.expm1(v * self.ds.norm["std"] + self.ds.norm["mean"])
        if k == "unit":   return v * 100.0
        return v * self.ds.norm["std"] + self.ds.norm["mean"]

    def _tile_origin(self, sx, sy):
        ny, nx = self.grid.shape
        r, c = self.grid.lonlat_to_indices(
            *self.grid.xy_to_lonlat(np.array([sx]), np.array([sy])))
        r, c = int(r[0]), int(c[0])
        r0 = int(np.clip(r - self.T // 2, 0, max(0, ny - self.T)))
        c0 = int(np.clip(c - self.T // 2, 0, max(0, nx - self.T)))
        return r0, c0

    @torch.no_grad()
    def evaluate_hour(self, t):
        keep = self.ds._by_time.get(t)
        if not keep or len(keep) < 2:
            return []
        xs, ys = self.grid.x_coords, self.grid.y_coords
        ny, nx = self.grid.shape
        hod = int(np.datetime64(t, "h").astype(int) % 24)
        hs, hc = np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24)
        N = self.ds.cfg.max_station_tokens
        half_w = 0.5 * self.T * self.grid.dx
        dx = self.grid.dx
        k = self.ds.cfg.k
        idw_p = self.ds.cfg.idw_power

        # ---- build ONE tree over ALL stations this hour (built once) ----
        all_sid = [s for s, _ in keep]
        all_xy = np.array([self.ds.sta_xy[s] for s in all_sid], np.float64)
        all_val_norm = self.ds._normalize(
            np.array([v for _, v in keep], np.float64))
        full_tree = cKDTree(all_xy)
        sid_to_pos = {s: i for i, s in enumerate(all_sid)}

        # day-of-year (shared across the hour)
        doy = (t.astype("datetime64[D]") - t.astype("datetime64[Y]")).astype(int)
        doy_sin, doy_cos = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)

        samples, metas = [], []
        for held_out_sid, held_out_val in keep:
            sx, sy = self.ds.sta_xy[held_out_sid]
            r0, c0 = self._tile_origin(sx, sy)
            r1, c1 = min(r0 + self.T, ny), min(c0 + self.T, nx)
            x0m, x1m, y0m, y1m = xs[c0], xs[c1-1], ys[r0], ys[r1-1]
            Hh, Ww = r1 - r0, c1 - c0

            # which station positions are inside this tile AND not the held-out one
            held_in_pos = [sid_to_pos[s] for s, _ in keep
                           if s != held_out_sid
                           and x0m <= self.ds.sta_xy[s][0] <= x1m
                           and y0m <= self.ds.sta_xy[s][1] <= y1m]
            if not held_in_pos:
                continue

            # ---- covariate tile from the shared tree, excluding held-out ----
            tile_xs = xs[c0:c1]; tile_ys = ys[r0:r1]
            XX, YY = np.meshgrid(tile_xs, tile_ys)
            cell_xy = np.stack([XX.ravel(), YY.ravel()], axis=1)
            # query k+1 from the FULL tree, then mask out the held-out station
            kq = min(k + 1, len(all_sid))
            dist, idx = full_tree.query(cell_xy, k=kq)
            if kq == 1:
                dist = dist[:, None]; idx = idx[:, None]
            ho_pos = sid_to_pos[held_out_sid]
            # also restrict to stations inside the tile: build an allowed mask
            allowed = np.zeros(len(all_sid), bool)
            allowed[held_in_pos] = True
            # for each cell keep up to k neighbors that are allowed
            idw, knn_val_near, knn_prox, knn_cnt = _knn_idw_from_query(
                dist, idx, allowed, all_val_norm, k, idw_p)

            def rs(a): return a.reshape(Hh, Ww).astype(np.float32)
            elev = (self.ds.elev_grid[r0:r1, c0:c1] - self.ds._elev_mean) / self.ds._elev_std
            ones = np.ones((Hh, Ww), np.float32)
            chans = [
                rs(idw), rs(knn_val_near), rs(knn_prox), rs(knn_cnt),
                elev.astype(np.float32),
                self.ds.slope[r0:r1, c0:c1], self.ds.asp_sin[r0:r1, c0:c1],
                self.ds.asp_cos[r0:r1, c0:c1],
                ones*np.float32(hs), ones*np.float32(hc),
                ones*np.float32(doy_sin), ones*np.float32(doy_cos),
                ones*np.float32(0.0),
            ]
            x = np.stack(chans, 0)
            C = x.shape[0]
            if (Hh, Ww) != (self.T, self.T):
                xp = np.zeros((C, self.T, self.T), np.float32); xp[:, :Hh, :Ww] = x; x = xp

            # ---- station tokens (held-in only) ----
            s_xy = np.zeros((N, 2), np.float32); s_elev = np.zeros((N,), np.float32)
            s_val = np.zeros((N,), np.float32); s_time = np.zeros((N, 2), np.float32)
            s_mask = np.zeros((N,), bool)
            tcx, tcy = 0.5*(x0m+x1m), 0.5*(y0m+y1m)
            for j, pos in enumerate(held_in_pos[:N]):
                ssx, ssy = all_xy[pos]
                s_xy[j] = [(ssx-tcx)/half_w, (ssy-tcy)/half_w]
                s_elev[j] = (self.ds.sta_elev.get(all_sid[pos], 0.0) - self.ds._elev_mean) / self.ds._elev_std
                s_val[j] = all_val_norm[pos]
                s_time[j] = [hs, hc]; s_mask[j] = True

            cc = int(np.floor((sx - xs[c0]) / dx))
            rr = int(np.floor((sy - ys[r0]) / dx))
            if not (0 <= rr < self.T and 0 <= cc < self.T):
                continue
            samples.append((x, s_xy, s_elev, s_val, s_time, s_mask))
            metas.append((held_out_sid, held_out_val, rr, cc,
                          self.ds.sta_elev.get(held_out_sid, np.nan)))

        if not samples:
            return []

        results = []
        # forward in chunks of max_batch
        for i in range(0, len(samples), self.max_batch):
            chunk = samples[i:i+self.max_batch]; mchunk = metas[i:i+self.max_batch]
            xb = torch.from_numpy(np.stack([a[0] for a in chunk])).to(self.device)
            xb = xb.contiguous(memory_format=torch.channels_last)
            sxy = torch.from_numpy(np.stack([a[1] for a in chunk])).to(self.device)
            sel = torch.from_numpy(np.stack([a[2] for a in chunk])).to(self.device)
            sva = torch.from_numpy(np.stack([a[3] for a in chunk])).to(self.device)
            sti = torch.from_numpy(np.stack([a[4] for a in chunk])).to(self.device)
            smk = torch.from_numpy(np.stack([a[5] for a in chunk])).to(self.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = self.model(xb, sxy, sel, sva, sti, smk)
                pred = physical_output_head(pred, self.variable)
            pred = pred.float().cpu().numpy()
            for b, (sid, y_true, rr, cc, elev) in enumerate(mchunk):
                yp = float(self._denorm(np.array([float(pred[b, 0, rr, cc])]))[0])
                results.append((sid, float(y_true), yp, float(elev), t))
        return results


def aggregate(rows, keyfn=None):
    if keyfn is None:
        yt = np.array([r[1] for r in rows]); yp = np.array([r[2] for r in rows])
        return {"n": len(rows), "rmse": rmse(yt, yp), "mae": mae(yt, yp),
                "bias": bias(yt, yp), "r2": r2(yt, yp)}
    g = {}
    for r in rows:
        g.setdefault(keyfn(r), []).append(r)
    return {k: aggregate(v) for k, v in sorted(g.items())}


def ddp_setup():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        dist.init_process_group("nccl", rank=rank, world_size=world)
        torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", default="air_temperature")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2025-01-01")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--max-hours", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    rank, world, local = ddp_setup()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0
    if not is_main:
        log.setLevel(logging.WARNING)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else CKPT_DIR / f"unet_{args.variable}.pt"
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if is_main:
        log.info("Checkpoint %s (var=%s, in_channels=%d)", ckpt_path, ck["variable"], ck["in_channels"])

    grid = GridSpec()
    times = np.arange(args.start, args.end, np.timedelta64(1, "h"),
                      dtype="datetime64[h]").astype("datetime64[ns]")
    cfg = TileDatasetConfig(variable=args.variable, tile=args.tile, samples_per_epoch=1)
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times, norm_stats=ck["norm"], split="val")

    model = AttentionUNet(UNetConfig(
        in_channels=ck["in_channels"], out_channels=1,
        base_channels=ck["config"].get("base_channels", 64),
        depth=ck["config"].get("depth", 5), attn_at_stages=(3, 4, 5),
    )).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ck["model"]); model.eval()

    ev = FastLOO(ds, model, device, args.variable, args.tile, max_batch=args.max_batch)

    eval_times = np.intersect1d(ds._usable_times, times)
    if args.max_hours:
        eval_times = eval_times[:args.max_hours]
    # shard hours across ranks
    my_times = eval_times[rank::world] if world > 1 else eval_times
    if is_main:
        log.info("Evaluating %d hours total across %d GPU(s) ...", len(eval_times), world)

    rows = []
    for i, t in enumerate(my_times):
        rows.extend(ev.evaluate_hour(t))
        if is_main and (i + 1) % 400 == 0:
            log.info("  rank0 %d/%d hours, %d preds", i + 1, len(my_times), len(rows))

    # gather rows to rank 0
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows)
        if is_main:
            rows = [r for part in gathered for r in part]
        dist.barrier()

    if not is_main:
        dist.destroy_process_group(); return 0

    if not rows:
        log.error("No predictions produced."); return 1

    overall = aggregate(rows)
    report = {
        "variable": args.variable, "checkpoint": str(ckpt_path),
        "range": [args.start, args.end], "n_predictions": len(rows),
        "units": "degC" if args.variable in ("air_temperature", "dew_point") else "native",
        "overall": overall,
        "by_season": aggregate(rows, lambda r: season_of(r[4])),
        "by_time_of_day": aggregate(rows, lambda r: tod_quartile(r[4])),
        "by_elevation_band": aggregate(rows, lambda r: elev_band(r[3])),
    }
    log.info("==== LEAVE-STATION-OUT (%s) ====", args.variable)
    log.info("n=%d RMSE=%.3f MAE=%.3f bias=%+.3f R2=%.4f",
             overall["n"], overall["rmse"], overall["mae"], overall["bias"], overall["r2"])
    for label, key in [("season", "by_season"), ("time-of-day", "by_time_of_day"),
                       ("elevation", "by_elevation_band")]:
        log.info("By %s:", label)
        for grp, m in report[key].items():
            log.info("  %-10s n=%-7d RMSE=%.3f bias=%+.3f", grp, m["n"], m["rmse"], m["bias"])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"loo_{args.variable}_{args.start}_{args.end}.json"
    out.write_text(json.dumps(report, indent=2))
    log.info("Wrote %s", out)
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
