#!/usr/bin/env python
"""
evaluate_leave_station_out.py
=============================

Formal leave-station-out cross-validation per METHODOLOGY.md §9.1:

    "At each analysis hour, every station in turn is hidden from the
     model's conditioning input; the model's prediction at that station's
     coordinates is then compared to the held-out observation."

This is stricter than the random 30% hold-out used during training (§8.1):
here exactly one station is hidden at a time, and the model must predict
its value from all the *other* stations. The held-out station is excluded
from BOTH the station tokens AND the IDW/kNN covariate layers (the §8.1 /
§9.1 leakage guard).

The script reuses:
    * the trained checkpoint written by train_unet_ddp.py
    * TileDataset's loaded state (station coords, terrain, normalization,
      and the _build_x covariate builder) — but NOT its random __getitem__
    * src.evaluation.metrics (rmse / mae / bias / r2)

Predictions are read at the held-out station's exact grid cell — the same
cell the target was rasterized to during training — then de-normalized to
physical units before scoring. Results are reported overall and stratified
by season (DJF/MAM/JJA/SON), time-of-day quartile, and elevation band
(§9.3).

Efficiency: the ~86 stations present at one hour are evaluated as a single
batch of tiles (one tile per held-out station), so a full year is a few
thousand batched forward passes. Use --max-hours for a quick smoke test.

Usage:
    # one-day smoke test
    python scripts/evaluate_leave_station_out.py --variable air_temperature \
        --start 2024-07-01 --end 2024-07-02

    # full validation year
    python scripts/evaluate_leave_station_out.py --variable air_temperature \
        --start 2024-01-01 --end 2025-01-01
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig
from src.models.attention_unet import AttentionUNet, UNetConfig, physical_output_head
from src.training.quantile import (
    build_monotone_quantiles, crps_from_quantiles,
)
from src.evaluation.metrics import rmse, mae, bias, r2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("loo_eval")

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
CKPT_DIR = ROOT / "checkpoints"
REPORT_DIR = ROOT / "outputs" / "reports"


def season_of(ts: np.datetime64) -> str:
    m = int(ts.astype("datetime64[M]").astype(int) % 12) + 1
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[m]


def tod_quartile(ts: np.datetime64) -> str:
    h = int(ts.astype("datetime64[h]").astype(int) % 24)
    return ["00-06", "06-12", "12-18", "18-24"][min(h // 6, 3)]


def elev_band(elev_m: float) -> str:
    if elev_m < 150:   return "<150m"
    if elev_m < 300:   return "150-300m"
    if elev_m < 450:   return "300-450m"
    return ">=450m"


class LOOEvaluator:
    """Reuses a TileDataset's loaded state to do per-station LOO prediction."""

    def __init__(self, ds: TileDataset, model, device, variable: str, tile: int,
                 quant=None):
        self.ds = ds
        self.model = model
        self.device = device
        self.variable = variable
        self.T = tile
        self.grid = ds.grid
        # CRPS-quantile config (None for MSE variables): dict with taus,
        # z_floor, median_idx. When set, the model emits K quantile channels.
        self.quant = quant
        # accumulators for CRPS (physical units), filled during prediction
        self.crps_vals = []

    def _denorm(self, v: np.ndarray, lon=None, lat=None, when=None) -> np.ndarray:
        """Invert TileDataset._normalize back to physical units. Delegates to
        the dataset so all families (incl. clear-sky-ratio 'csk', which needs
        per-point lon/lat/time) stay in one place."""
        return self.ds._denormalize(v, lon=lon, lat=lat, when=when)

    @torch.no_grad()
    def evaluate_hour(self, t: np.datetime64):
        """Return list of (station_id, y_true_phys, y_pred_phys, elev_m) for hour t."""
        keep = self.ds._by_time.get(t)
        if not keep or len(keep) < 2:
            return []
        ny, nx = self.grid.shape
        xs, ys = self.grid.x_coords, self.grid.y_coords
        results = []

        # Build one tile per held-out station, batched.
        tiles_x, metas = [], []
        for held_out_sid, held_out_val in keep:
            sx, sy = self.ds.sta_xy[held_out_sid]
            r, c = self.grid.lonlat_to_indices(
                *self.grid.xy_to_lonlat(np.array([sx]), np.array([sy])))
            r, c = int(r[0]), int(c[0])
            r0 = int(np.clip(r - self.T // 2, 0, max(0, ny - self.T)))
            c0 = int(np.clip(c - self.T // 2, 0, max(0, nx - self.T)))
            r1, c1 = min(r0 + self.T, ny), min(c0 + self.T, nx)

            # held-in = all stations in this tile EXCEPT the held-out one
            x0m, x1m = xs[c0], xs[c1 - 1]
            y0m, y1m = ys[r0], ys[r1 - 1]
            held_in = []
            for sid, val in keep:
                if sid == held_out_sid:
                    continue
                ssx, ssy = self.ds.sta_xy[sid]
                if x0m <= ssx <= x1m and y0m <= ssy <= y1m:
                    held_in.append((sid, val, ssx, ssy))
            if not held_in:
                continue  # can't predict with no anchors

            hod = int(t.astype("datetime64[h]").astype(int) % 24)
            hod_sin, hod_cos = np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24)
            x = self.ds._build_x(t, r0, r1, c0, c1, held_in, hod_sin, hod_cos)
            Hh, Ww = r1 - r0, c1 - c0
            C = x.shape[0]
            if (Hh, Ww) != (self.T, self.T):
                xp = np.zeros((C, self.T, self.T), np.float32); xp[:, :Hh, :Ww] = x; x = xp

            # station tokens from held-in only
            N = self.ds.cfg.max_station_tokens
            half_w = 0.5 * self.T * self.grid.dx
            tile_cx, tile_cy = 0.5*(x0m+x1m), 0.5*(y0m+y1m)
            s_xy = np.zeros((N, 2), np.float32); s_elev = np.zeros((N,), np.float32)
            s_val = np.zeros((N,), np.float32); s_time = np.zeros((N, 2), np.float32)
            s_mask = np.zeros((N,), bool)
            for j, (sid, val, ssx, ssy) in enumerate(held_in[:N]):
                s_xy[j] = [(ssx-tile_cx)/half_w, (ssy-tile_cy)/half_w]
                s_elev[j] = (self.ds.sta_elev.get(sid, 0.0) - self.ds._elev_mean) / self.ds._elev_std
                lo, la = self.ds.sta_lonlat.get(sid, (None, None))
                s_val[j] = self.ds._normalize(np.array([val]), lon=lo, lat=la, when=t)[0]
                s_time[j] = [hod_sin, hod_cos]
                s_mask[j] = True

            # held-out station's cell within the tile
            cc = int(np.floor((sx - xs[c0]) / self.grid.dx))
            rr = int(np.floor((sy - ys[r0]) / self.grid.dx))
            if not (0 <= rr < self.T and 0 <= cc < self.T):
                continue

            tiles_x.append((x, s_xy, s_elev, s_val, s_time, s_mask))
            metas.append((held_out_sid, held_out_val, rr, cc,
                          self.ds.sta_elev.get(held_out_sid, np.nan)))

        if not tiles_x:
            return []

        # batch forward
        xb = torch.from_numpy(np.stack([a[0] for a in tiles_x])).to(self.device)
        xb = xb.contiguous(memory_format=torch.channels_last)
        sxy = torch.from_numpy(np.stack([a[1] for a in tiles_x])).to(self.device)
        sel = torch.from_numpy(np.stack([a[2] for a in tiles_x])).to(self.device)
        sva = torch.from_numpy(np.stack([a[3] for a in tiles_x])).to(self.device)
        sti = torch.from_numpy(np.stack([a[4] for a in tiles_x])).to(self.device)
        smk = torch.from_numpy(np.stack([a[5] for a in tiles_x])).to(self.device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = self.model(xb, sxy, sel, sva, sti, smk)
            if self.quant is not None:
                # reconstruct monotone quantiles in normalized space, then keep
                # the full set (for CRPS) and the median (for the point metric).
                taus_t = torch.tensor(self.quant["taus"], device=pred.device)
                qz = build_monotone_quantiles(pred, self.quant["z_floor"])
                pred_q = qz.float().cpu().numpy()      # (B,K,T,T) normalized
            else:
                pred = physical_output_head(pred, self.variable)
                pred = pred.float().cpu().numpy()      # (B,1,T,T)

        nonneg = self.variable in ("precip", "precip_5min", "wind_gust_5min",
                                   "wind_speed_10m", "solar_radiation")
        for b, (sid, y_true, rr, cc, elev) in enumerate(metas):
            lo, la = self.ds.sta_lonlat.get(sid, (None, None))
            if self.quant is not None:
                mi = self.quant["median_idx"]
                # denorm every quantile at this cell to physical units
                qcell = pred_q[b, :, rr, cc]                       # (K,) normalized
                qphys = self._denorm(qcell, lon=lo, lat=la, when=t) # (K,) physical
                if nonneg:
                    qphys = np.clip(qphys, 0.0, None)
                qphys = np.maximum.accumulate(qphys)               # enforce order post-denorm
                y_pred = float(qphys[mi])                          # median = point pred
                # CRPS for this station-hour (physical units)
                cval = float(crps_from_quantiles(qphys[None, :],
                                                 np.array([y_true], float),
                                                 self.quant["taus"])[0])
                self.crps_vals.append(cval)
            else:
                y_pred_norm = float(pred[b, 0, rr, cc])
                y_pred = float(self._denorm(np.array([y_pred_norm]),
                                            lon=lo, lat=la, when=t)[0])
                if nonneg:
                    y_pred = max(0.0, y_pred)
            results.append((sid, float(y_true), y_pred, float(elev), t))
        return results


def aggregate(rows, keyfn=None):
    """rows: list of (sid, y_true, y_pred, elev). Return metric dict (optionally keyed)."""
    if keyfn is None:
        yt = np.array([r[1] for r in rows]); yp = np.array([r[2] for r in rows])
        return {"n": len(rows), "rmse": rmse(yt, yp), "mae": mae(yt, yp),
                "bias": bias(yt, yp), "r2": r2(yt, yp)}
    groups: dict = {}
    for r in rows:
        groups.setdefault(keyfn(r), []).append(r)
    return {k: aggregate(v) for k, v in sorted(groups.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", default="air_temperature")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2025-01-01")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--max-hours", type=int, default=0, help="0 = all hours in range")
    ap.add_argument("--quick", action="store_true",
                    help="seasonal sampling: one representative week per season "
                         "(Jan/Apr/Jul/Oct mid-month) instead of every hour in range. "
                         "Gives the HRRR-vs-baseline direction/magnitude in ~1/12 the time.")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--report-tag", default="",
                    help="optional suffix on the output JSON filename so multiple "
                         "models for the same variable/year (e.g. base vs hrrr) "
                         "do not overwrite each other's report.")
    ap.add_argument("--dump-predictions", action="store_true",
                    help="also write per-prediction rows (station, truth, pred, "
                         "elev, time) to a parquet for bias-correction and the "
                         "stacker.")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint) if args.checkpoint else CKPT_DIR / f"unet_{args.variable}.pt"
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    log.info("Loaded checkpoint %s (trained on %s, in_channels=%d)",
             ckpt_path, ck["variable"], ck["in_channels"])

    grid = GridSpec()
    times = np.arange(args.start, args.end, np.timedelta64(1, "h"),
                      dtype="datetime64[h]").astype("datetime64[ns]")

    # Build a TileDataset just to reuse its loaded state + share the TRAIN norm.
    cfg = TileDatasetConfig(variable=args.variable, tile=args.tile, samples_per_epoch=1,
                            use_hrrr=ck["config"].get("use_hrrr", False),
                            use_goes=ck["config"].get("use_goes", False),
                            mask_goes=ck["config"].get("mask_goes", False))
    HRRR = (ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr") \
        if cfg.use_hrrr else None
    GOES = (ROOT / "data" / "cache" / "covariate_goes.zarr") \
        if cfg.use_goes else None
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times,
                     norm_stats=ck["norm"], split="val", hrrr_zarr=HRRR,
                     goes_zarr=GOES)
    # Part B: GOES/HRRR inputs scaled exactly as in training, not from the cubes as they are today
    # (src/data/input_scaling.py; scripts/goes_scaling.py rebuild writes the sidecar for older checkpoints)
    from src.data.input_scaling import freeze_from_checkpoint
    freeze_from_checkpoint(ds, ck, args.checkpoint)

    out_ch = ck.get("out_channels", 1)
    model = AttentionUNet(UNetConfig(
        in_channels=ck["in_channels"], out_channels=out_ch,
        base_channels=ck["config"].get("base_channels", 64),
        depth=ck["config"].get("depth", 5), attn_at_stages=(3, 4, 5),
    )).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ck["model"])
    model.eval()

    # CRPS-quantile checkpoints carry quantile metadata; MSE ones don't.
    quant = None
    if ck.get("loss") == "crps_quantile":
        quant = {"taus": np.array(ck["quantiles"], dtype=np.float64),
                 "z_floor": float(ck["z_floor"]),
                 "median_idx": int(np.argmin(np.abs(np.array(ck["quantiles"]) - 0.5)))}
        log.info("CRPS-quantile checkpoint: taus=%s, median channel=%d",
                 ck["quantiles"], quant["median_idx"])

    ev = LOOEvaluator(ds, model, device, args.variable, args.tile, quant=quant)

    eval_times = np.intersect1d(ds._usable_times, times)
    if args.quick:
        # Keep one representative week per season: the 7 days starting on the
        # 15th of Jan, Apr, Jul, Oct of each year present in the range. This
        # preserves the DJF/MAM/JJA/SON breakdown (and the highland signal in
        # each) while cutting ~52 weeks of evaluation down to ~4.
        et = eval_times.astype("datetime64[D]")
        years = np.unique(eval_times.astype("datetime64[Y]").astype(int) + 1970)
        keep = np.zeros(len(eval_times), dtype=bool)
        windows = []
        for y in years:
            for mo in (1, 4, 7, 10):
                w0 = np.datetime64(f"{y:04d}-{mo:02d}-15", "D")
                w1 = w0 + np.timedelta64(7, "D")
                keep |= (et >= w0) & (et < w1)
                windows.append((str(w0), str(w1)))
        eval_times = eval_times[keep]
        log.info("QUICK mode: %d seasonal-week windows -> %d usable hours",
                 len(windows), len(eval_times))
    if args.max_hours:
        eval_times = eval_times[:args.max_hours]
    log.info("Evaluating %d analysis hours (variable=%s) ...", len(eval_times), args.variable)

    rows = []
    for i, t in enumerate(eval_times):
        rows.extend(ev.evaluate_hour(t))
        if (i + 1) % 200 == 0:
            log.info("  %d/%d hours, %d station-predictions so far",
                     i + 1, len(eval_times), len(rows))

    if not rows:
        log.error("No predictions produced — check the time range overlaps the cache.")
        return 1

    overall = aggregate(rows)

    report = {
        "variable": args.variable,
        "checkpoint": str(ckpt_path),
        "range": [args.start, args.end],
        "n_predictions": len(rows),
        "units": "degC" if args.variable in ("air_temperature", "dew_point") else "native",
        "overall": overall,
        "by_season": aggregate(rows, lambda r: season_of(r[4])),
        "by_time_of_day": aggregate(rows, lambda r: tod_quartile(r[4])),
        "by_elevation_band": aggregate(rows, lambda r: elev_band(r[3])),
    }

    log.info("==== LEAVE-STATION-OUT (%s) ====", args.variable)
    log.info("n=%d  RMSE=%.3f  MAE=%.3f  bias=%+.3f  R2=%.4f",
             overall["n"], overall["rmse"], overall["mae"],
             overall["bias"], overall["r2"])
    if ev.crps_vals:
        crps_mean = float(np.mean(ev.crps_vals))
        report["crps"] = crps_mean
        report["crps_n"] = len(ev.crps_vals)
        log.info("CRPS=%.4f  (mean over %d station-hours, physical units; "
                 "median quantile is the point prediction above)",
                 crps_mean, len(ev.crps_vals))
    for label, key in [("season", "by_season"), ("time-of-day", "by_time_of_day"),
                       ("elevation", "by_elevation_band")]:
        log.info("By %s:", label)
        for grp, m in report[key].items():
            log.info("  %-10s n=%-6d RMSE=%.3f bias=%+.3f", grp, m["n"], m["rmse"], m["bias"])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    if args.report_tag:
        suffix = f"_{args.report_tag}" + suffix
    out = REPORT_DIR / f"loo_{args.variable}_{args.start}_{args.end}{suffix}.json"
    out.write_text(json.dumps(report, indent=2))
    log.info("Wrote %s", out)

    # Optional: persist per-prediction rows for bias-correction / the stacker.
    # rows are (sid, y_true, y_pred, elev, time). Parquet keeps it compact.
    if args.dump_predictions:
        try:
            import polars as pl
            pred_df = pl.DataFrame(
                {"station_id": [r[0] for r in rows],
                 "y_true":     [r[1] for r in rows],
                 "y_pred":     [r[2] for r in rows],
                 "elev_m":     [r[3] for r in rows],
                 "time":       [r[4] for r in rows]})
            pq = REPORT_DIR / f"preds_{args.variable}_{args.start}_{args.end}{suffix}.parquet"
            pred_df.write_parquet(str(pq))
            log.info("Wrote %s (%d rows) for calibration/stacker", pq, len(rows))
        except Exception as e:
            log.warning("Could not write predictions parquet: %s", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
