#!/usr/bin/env python
"""
predict_diffusion_loo.py
========================

Leave-station-out prediction for the trained score-based DIFFUSION member.
Mirrors scripts/evaluate_leave_station_out.py's LOO harness EXACTLY (same
held-out protocol, same per-station-hour tile construction, same leakage guard)
but, instead of a single U-Net forward, draws an ENSEMBLE of samples from the
conditional diffusion model via HeunSamplerCUDA and takes the posterior mean as
the point estimate.

Output schema matches the other members so ridge_stacker.py / ensemble.Stacker
ingest it unchanged:
    station_id, y_true, y_pred, elev_m, time   (+ y_spread for CRPS, ignored by stacker)
written to outputs/reports/preds_<var>_<start>_<end>_diffusion.parquet

LEAKAGE GUARD (critical): held-in stations exclude the held-out station, so the
covariate stack (incl. IDW channel 0) AND the cross-attention tokens never see
the station being predicted -- identical to the U-Net eval.

ECHO DIAGNOSTIC (the Option-A test): because the diffusion target is the IDW
field, we also record the IDW value at each held-out cell and report the
correlation + RMSE between the diffusion posterior mean and IDW. If they are
near-identical, the member is echoing IDW (-> consider target Option B/C); if it
deviates (esp. toward truth), it has learned something IDW lacks.

REQUIRES the diffusion_cuda._denoise keyword fix (model called POSITIONALLY:
model(c_in*x, c_noise, condition, station_tokens, station_mask)), since sampling
goes through _denoise. See the banner printed at startup.

Launch (both GPUs, ensemble sharded across them):
    torchrun --standalone --nproc_per_node=2 scripts/predict_diffusion_loo.py \
        --variable air_temperature --use-hrrr --year 2025 --n-ensemble 16

Smoke (one GPU, a few hours, prints latency + sane-range check, no write):
    python scripts/predict_diffusion_loo.py --variable air_temperature --use-hrrr \
        --year 2025 --n-ensemble 8 --smoke
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import datetime as _dt
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig
from src.models.diffusion import (DiffusionUNet, DiffusionUNetConfig, EDMConfig,
                                   edm_sigmas, edm_preconditioning)
from src.models.diffusion_cuda import HeunSamplerCUDA

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
CKPT_DIR = ROOT / "checkpoints"
REPORT_DIR = ROOT / "outputs" / "reports"
IDW_CHANNEL = 0  # _build_x channel order: [0] idw (the diffusion target under Option A)


@torch.no_grad()
def heun_sample_batched(model, edm_cfg, device, cond_b, ctx_b, mask_b, dtype, chunk=24):
    """Batched EDM Heun sampler. cond_b (M,Ccond,H,W), ctx_b (M,N,D), mask_b (M,N)
    where M = n_stations * n_ensemble folded into one axis. Returns (M,out,H,W).

    Replicates HeunSamplerCUDA._denoise + the repo Heun loop EXACTLY (positional
    model call: model(c_in*x, c_noise, condition, station_tokens, station_mask)),
    but runs `chunk` fields per forward pass instead of one tile at a time.

    CHUNK SIZING: the cross-attention q@k^T at full resolution costs ~0.5 GiB/field
    (heads*H*W*N with q/k/v/softmax overhead), so chunk must stay modest even on a
    48 GB card -- chunk=24 -> ~13 GiB peak. Too-large chunks OOM in _CrossAttn."""
    sigmas = edm_sigmas(edm_cfg, device)          # (n_steps+1,)
    out_ch = getattr(model.cfg, "out_channels", 1)
    H, W = cond_b.shape[-2], cond_b.shape[-1]

    def _denoise(x, sigma, cond, ctx, ctx_mask):
        c_skip, c_out, c_in, c_noise = edm_preconditioning(sigma, edm_cfg.sigma_data)
        c_skip = c_skip.view(-1, 1, 1, 1).to(x.dtype)
        c_out = c_out.view(-1, 1, 1, 1).to(x.dtype)
        c_in = c_in.view(-1, 1, 1, 1).to(x.dtype)
        with torch.autocast(device_type="cuda", dtype=dtype):
            f = model((c_in * x), c_noise, cond, ctx, ctx_mask)
        return c_skip * x + c_out * f.to(x.dtype)

    outs = []
    M = cond_b.shape[0]
    for s in range(0, M, chunk):
        cond = cond_b[s:s+chunk]; ctx = ctx_b[s:s+chunk]
        msk = mask_b[s:s+chunk] if mask_b is not None else None
        b = cond.shape[0]
        x = torch.randn((b, out_ch, H, W), device=device, dtype=torch.float32) * sigmas[0]
        for i in range(len(sigmas) - 1):
            s_cur = sigmas[i].expand(b); s_nxt = sigmas[i + 1].expand(b)
            D_cur = _denoise(x, s_cur, cond, ctx, msk)
            d_cur = (x - D_cur) / s_cur.view(-1, 1, 1, 1)
            x_next = x + (s_nxt - s_cur).view(-1, 1, 1, 1) * d_cur
            if sigmas[i + 1] > 0:                       # Heun correction
                D_nxt = _denoise(x_next, s_nxt, cond, ctx, msk)
                d_nxt = (x_next - D_nxt) / s_nxt.view(-1, 1, 1, 1)
                x = x + (s_nxt - s_cur).view(-1, 1, 1, 1) * 0.5 * (d_cur + d_nxt)
            else:
                x = x_next
        outs.append(x.float())
    return torch.cat(outs, dim=0)


def ddp_setup():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        dist.init_process_group("nccl", rank=rank, world_size=world,
                                timeout=_dt.timedelta(hours=12))
        # 12 h: ranks only synchronize at the FINAL all_gather, and finish times
        # differ (uneven hour counts; resume can widen the gap arbitrarily). The
        # NCCL default of 10 minutes kills the first-arriving rank at the gather.
        torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def log_setup(rank):
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format=f"%(asctime)s [rank{rank}] %(levelname)s: %(message)s")
    return logging.getLogger("predict_diffusion_loo")


# --------------------------------------------------------------------- #
#  Per-hour LOO tile construction  (mirrors evaluate_leave_station_out.py)
# --------------------------------------------------------------------- #
def build_hour_tiles(ds, t, T):
    """For analysis hour t, build one tile per held-out station with that
    station EXCLUDED from held-in anchors and tokens (leakage guard).
    Returns (tiles, metas) where each tile is (x, s_xy, s_elev, s_val, s_time,
    s_mask) and meta is (sid, y_true, rr, cc, elev, idw_norm_at_cell)."""
    keep = ds._by_time.get(t)
    if not keep or len(keep) < 2:
        return [], []
    ny, nx = ds.grid.shape
    xs, ys = ds.grid.x_coords, ds.grid.y_coords
    tiles, metas = [], []

    for held_out_sid, held_out_val in keep:
        sx, sy = ds.sta_xy[held_out_sid]
        r, c = ds.grid.lonlat_to_indices(
            *ds.grid.xy_to_lonlat(np.array([sx]), np.array([sy])))
        r, c = int(r[0]), int(c[0])
        r0 = int(np.clip(r - T // 2, 0, max(0, ny - T)))
        c0 = int(np.clip(c - T // 2, 0, max(0, nx - T)))
        r1, c1 = min(r0 + T, ny), min(c0 + T, nx)

        x0m, x1m = xs[c0], xs[c1 - 1]
        y0m, y1m = ys[r0], ys[r1 - 1]
        held_in = []
        for sid, val in keep:
            if sid == held_out_sid:          # <-- LEAKAGE GUARD
                continue
            ssx, ssy = ds.sta_xy[sid]
            if x0m <= ssx <= x1m and y0m <= ssy <= y1m:
                held_in.append((sid, val, ssx, ssy))
        if not held_in:
            continue

        hod = int(t.astype("datetime64[h]").astype(int) % 24)
        hod_sin, hod_cos = np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24)
        x = ds._build_x(t, r0, r1, c0, c1, held_in, hod_sin, hod_cos)
        Hh, Ww = r1 - r0, c1 - c0
        C = x.shape[0]
        if (Hh, Ww) != (T, T):
            xp = np.zeros((C, T, T), np.float32); xp[:, :Hh, :Ww] = x; x = xp

        N = ds.cfg.max_station_tokens
        half_w = 0.5 * T * ds.grid.dx
        tile_cx, tile_cy = 0.5*(x0m+x1m), 0.5*(y0m+y1m)
        s_xy = np.zeros((N, 2), np.float32); s_elev = np.zeros((N,), np.float32)
        s_val = np.zeros((N,), np.float32); s_time = np.zeros((N, 2), np.float32)
        s_mask = np.zeros((N,), bool)
        for j, (sid, val, ssx, ssy) in enumerate(held_in[:N]):
            s_xy[j] = [(ssx-tile_cx)/half_w, (ssy-tile_cy)/half_w]
            s_elev[j] = (ds.sta_elev.get(sid, 0.0) - ds._elev_mean) / ds._elev_std
            lo, la = ds.sta_lonlat.get(sid, (None, None))
            s_val[j] = ds._normalize(np.array([val]), lon=lo, lat=la, when=t)[0]
            s_time[j] = [hod_sin, hod_cos]
            s_mask[j] = True

        cc = int(np.floor((sx - xs[c0]) / ds.grid.dx))
        rr = int(np.floor((sy - ys[r0]) / ds.grid.dx))
        if not (0 <= rr < T and 0 <= cc < T):
            continue

        idw_norm_at_cell = float(x[IDW_CHANNEL, rr, cc])   # for the echo diagnostic
        tiles.append((x, s_xy, s_elev, s_val, s_time, s_mask))
        metas.append((held_out_sid, held_out_val, rr, cc,
                      ds.sta_elev.get(held_out_sid, np.nan), idw_norm_at_cell))
    return tiles, metas



def dump_field_hour(args, ds, model, edm_cfg, fm_cfg, samp_dtype, device, log):
    """Fig. 2 producer: one hour, one tile, all stations, NE members, physical
    units. Residual samples are added to the tile's normalized IDW prior and
    the sum is denormalized tile-wide (z / log1pz families only)."""
    import json
    t = np.datetime64(args.dump_field_hour, "h").astype("datetime64[ns]")
    keep = ds._by_time.get(np.datetime64(t, "h"))
    assert keep, f"no valid observations at {args.dump_field_hour}"
    kind = ds.norm["kind"]
    assert kind in ("z", "log1pz"), \
        f"tile-wide denorm supports z/log1pz only, got '{kind}'"
    T = ds.cfg.tile
    ny, nx = ds.grid.shape
    xs, ys = ds.grid.x_coords, ds.grid.y_coords
    sx, sy = ds.sta_xy[args.dump_field_center]
    r, c = ds.grid.lonlat_to_indices(
        *ds.grid.xy_to_lonlat(np.array([sx]), np.array([sy])))
    r, c = int(r[0]), int(c[0])
    r0 = int(np.clip(r - T // 2, 0, max(0, ny - T)))
    c0 = int(np.clip(c - T // 2, 0, max(0, nx - T)))
    r1, c1 = min(r0 + T, ny), min(c0 + T, nx)
    x0m, x1m = xs[c0], xs[c1 - 1]; y0m, y1m = ys[r0], ys[r1 - 1]
    held_in = [(sid, val, *ds.sta_xy[sid]) for sid, val in keep
               if x0m <= ds.sta_xy[sid][0] <= x1m
               and y0m <= ds.sta_xy[sid][1] <= y1m]
    assert held_in, "no stations inside the tile"
    hod = int(t.astype("datetime64[h]").astype(int) % 24)
    hs, hc = np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24)
    x = ds._build_x(t, r0, r1, c0, c1, held_in, hs, hc)
    N = ds.cfg.max_station_tokens
    half_w = 0.5 * T * ds.grid.dx
    tcx, tcy = 0.5*(x0m+x1m), 0.5*(y0m+y1m)
    s_xy = np.zeros((N, 2), np.float32); s_elev = np.zeros((N,), np.float32)
    s_val = np.zeros((N,), np.float32); s_time = np.zeros((N, 2), np.float32)
    s_mask = np.zeros((N,), bool)
    for j, (sid, val, ssx, ssy) in enumerate(held_in[:N]):
        s_xy[j] = [(ssx-tcx)/half_w, (ssy-tcy)/half_w]
        s_elev[j] = (ds.sta_elev.get(sid, 0.0) - ds._elev_mean) / ds._elev_std
        lo, la = ds.sta_lonlat.get(sid, (None, None))
        s_val[j] = ds._normalize(np.array([val]), lon=lo, lat=la, when=t)[0]
        s_time[j] = [hs, hc]
        s_mask[j] = True
    NE = args.n_ensemble
    cond_b = torch.from_numpy(x).unsqueeze(0).repeat_interleave(NE, 0).to(device)
    ctx_b = torch.from_numpy(np.concatenate(
        [s_xy, s_elev[:, None], s_val[:, None], s_time], -1)).float() \
        .unsqueeze(0).repeat_interleave(NE, 0).to(device)
    mask_b = torch.from_numpy(s_mask).bool().unsqueeze(0) \
        .repeat_interleave(NE, 0).to(device)
    if args.sampler == "flow":
        from src.models.flow_matching import flow_sample_batched
        samp = flow_sample_batched(model, fm_cfg, device, cond_b, ctx_b, mask_b,
                                   samp_dtype, chunk=args.chunk)
    else:
        samp = heun_sample_batched(model, edm_cfg, device, cond_b, ctx_b, mask_b,
                                   samp_dtype, chunk=args.chunk)
    samp = samp[:, 0].float().cpu().numpy()                       # (NE, T, T)
    if args.clip_resid_apply:
        samp = np.clip(samp, -args.clip_resid, args.clip_resid)
    field_norm = samp + x[IDW_CHANNEL][None, :, :]                # residual + prior
    if kind == "log1pz":
        phys = np.expm1(field_norm * ds.norm["std"] + ds.norm["mean"])
    else:
        phys = field_norm * ds.norm["std"] + ds.norm["mean"]
    Hh, Ww = r1 - r0, c1 - c0
    phys = phys[:, :Hh, :Ww].astype(np.float32)
    out = Path(args.dump_field_out.format(var=args.variable,
                                          hour=args.dump_field_hour.replace(":", "")))
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"variable": args.variable, "time": args.dump_field_hour + "Z",
            "n_members": NE, "center": args.dump_field_center,
            "r0": r0, "c0": c0, "tile": T,
            "n_stations_in_tile": len(held_in), "sampler": args.sampler}
    np.savez_compressed(out, members=phys, meta=json.dumps(meta),
                        r0=r0, c0=c0)
    log.info("FIELD DUMP: %s members=%d tile=(%d:%d,%d:%d) stations=%d -> %s",
             args.dump_field_hour, NE, r0, r1, c0, c1, len(held_in), out)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", default="air_temperature")
    ap.add_argument("--year", type=int, default=2025, help="evaluation year (2024 or 2025)")
    ap.add_argument("--use-hrrr", action="store_true")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--n-ensemble", type=int, default=16,
                    help="diffusion ensemble size (sharded across GPUs); realtime dial")
    ap.add_argument("--clip-resid", type=float, default=4.0,
                    help="bound for instrumenting/clipping per-sample residuals (normalized units). "
                         "sigma_data~0.5, so |resid|>4 is a far-tail/blown sample. Always COUNTS "
                         "samples exceeding this; only CLIPS if --clip-resid-apply is set.")
    ap.add_argument("--clip-resid-apply", action="store_true",
                    help="actually clip per-sample residuals to +/-clip-resid before averaging "
                         "(off = instrument only, report raw vs clipped echo/RMSE for diagnosis).")
    ap.add_argument("--stride", type=int, default=1,
                    help="evaluate every Nth analysis hour (1=full dense). Strided runs give a "
                         "representative subset for reading the stacker weight far faster; the "
                         "stacker inner-joins, so a strided diffusion set just restricts the rows.")
    ap.add_argument("--chunk", type=int, default=24,
                    help="fields per forward pass in the batched sampler (VRAM dial). "
                         "Full-res cross-attn ~0.5 GiB/field; 24 -> ~13 GiB. Lower if OOM, "
                         "raise to go faster if memory allows.")
    ap.add_argument("--n-steps", type=int, default=0,
                    help="override EDMConfig.n_sampling_steps (0 = use checkpoint/default); "
                         "realtime dial, e.g. 18-24")
    ap.add_argument("--tag", default="final3yr")
    ap.add_argument("--sampler", default="edm", choices=["edm", "flow"],
                    help="generative member to sample: 'edm' (diffusion, Heun) or "
                         "'flow' (flow matching, ODE). Loads flow_{var}_{tag}.pt "
                         "and interprets --n-steps as ODE steps when 'flow'.")
    ap.add_argument("--ode-solver", default="", choices=["", "euler", "heun"],
                    help="flow-matching ODE solver override (default: checkpoint/euler)")
    ap.add_argument("--save-members", default="",
                    help="Part B: path template for per-member LOO samples, e.g. "
                         "'outputs/loo_members/{var}_{year}_members_rank{rank}.parquet'. "
                         "Each rank writes its OWN file (hours/stations are rank-"
                         "disjoint, so no merge is needed; eval_distributions.py "
                         "accepts globs). Empty (default) = off; the point path is "
                         "untouched. Members are written even under --smoke so the "
                         "smoke parquet can gate eval_distributions.py.")
    ap.add_argument("--dump-field-hour", default="",
                    help="Fig. 2 mode: sample this ISO hour (e.g. 2025-02-07T00) "
                         "on one tile with ALL stations conditioning, write the "
                         "member fields npz, and exit (no LOO evaluation)")
    ap.add_argument("--dump-field-center", default="HDGV",
                    help="station id at the tile center for --dump-field-hour")
    ap.add_argument("--dump-field-out",
                    default="outputs/reports/field_members_{var}_{hour}.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="evaluate only a few hours, print latency + range check, no parquet write")
    args = ap.parse_args()

    rank, world, local = ddp_setup()
    log = log_setup(rank)
    device = torch.device(f"cuda:{local}")

    if rank == 0:
        log.info("=" * 70)
        log.info("NOTE: sampling calls HeunSamplerCUDA._denoise, which must call the model")
        log.info("POSITIONALLY: model(c_in*x, c_noise, condition, station_tokens, station_mask).")
        log.info("If you hit `unexpected keyword argument 't'`, apply the diffusion_cuda fix.")
        log.info("=" * 70)

    # ---- load checkpoint (sampler-aware: EDM diffusion or flow matching) ----
    if args.sampler == "flow":
        ckpt_path = CKPT_DIR / f"flow_{args.variable}_{args.tag}.pt"
    else:
        ckpt_path = CKPT_DIR / f"diffusion_{args.variable}_{args.tag}.pt"
    if not ckpt_path.exists():
        log.error("missing checkpoint %s -- train the %s member first.",
                  ckpt_path, args.sampler)
        sys.exit(2)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    # The trainer saved vars(dcfg), which can carry an extra 'out_channels' key
    # (added via setattr for the sampler) that DiffusionUNetConfig.__init__ does
    # not accept. Keep only the real constructor fields.
    import dataclasses
    valid = {f.name for f in dataclasses.fields(DiffusionUNetConfig)}
    saved = ck["dcfg"]
    dcfg_kwargs = {k: v for k, v in saved.items() if k in valid}
    out_ch = saved.get("out_channels", saved.get("in_channels", 1))
    dcfg = DiffusionUNetConfig(**dcfg_kwargs)
    model = DiffusionUNet(dcfg).to(device)
    # the sampler reads model.cfg.out_channels
    if not hasattr(model.cfg, "out_channels"):
        setattr(model.cfg, "out_channels", ck.get("out_channels", out_ch))
    # load EMA weights (stable for sampling), falling back to raw
    state = ck.get("ema") or ck.get("model")
    model.load_state_dict(state, strict=False)
    model.eval()

    # target mode: 'idw' (Option A) samples the field directly; 'masked_residual'
    # samples the residual (truth - IDW), so we ADD IDW back at the held-out cell.
    target_mode = ck.get("target", "idw")

    if args.sampler == "flow":
        from src.models.flow_matching import FMConfig
        fm_cfg = FMConfig(**ck["fm"]) if "fm" in ck else FMConfig()
        if args.n_steps > 0:
            fm_cfg.n_ode_steps = args.n_steps
        if args.ode_solver:
            fm_cfg.solver = args.ode_solver
        edm_cfg = None
        samp_dtype = torch.bfloat16
        if rank == 0:
            log.info("loaded %s | target=%s sampler=flow n_ode_steps=%d solver=%s "
                     "n_ensemble=%d", ckpt_path.name, target_mode,
                     fm_cfg.n_ode_steps, fm_cfg.solver, args.n_ensemble)
    else:
        fm_cfg = None
        edm_cfg = EDMConfig(**ck["edm"]) if "edm" in ck else EDMConfig()
        if args.n_steps > 0:
            edm_cfg.n_sampling_steps = args.n_steps
        sampler = HeunSamplerCUDA(model, edm_cfg, device, precision="bf16")
        samp_dtype = sampler.dtype
        if rank == 0:
            log.info("loaded %s | target=%s sampler=edm n_sampling_steps=%d n_ensemble=%d",
                     ckpt_path.name, target_mode, edm_cfg.n_sampling_steps,
                     args.n_ensemble)

    # ---- dataset for the eval year (share train norm from the checkpoint) ----
    grid = GridSpec()
    y = args.year
    times = np.arange(f"{y}-01-01T00", f"{y+1}-01-01T00",
                      np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
    HRRR = HRRR_ZARR if args.use_hrrr else None
    cfg = TileDatasetConfig(variable=args.variable, use_hrrr=args.use_hrrr,
                            tile=args.tile, samples_per_epoch=1)
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times,
                     norm_stats=ck["norm"], split="test", hrrr_zarr=HRRR)

    if args.dump_field_hour:
        if rank == 0:
            dump_field_hour(args, ds, model, edm_cfg, fm_cfg, samp_dtype,
                            device, log)
        if world > 1:
            dist.barrier()
            dist.destroy_process_group()
        return

    all_times = [t for t in times if ds._by_time.get(np.datetime64(t, "h")) is not None]
    if args.stride > 1:
        all_times = all_times[::args.stride]
    # shard HOURS across ranks for the outer loop; each rank does a disjoint set.
    my_times = all_times[rank::world]
    if args.smoke:
        my_times = my_times[:4]
    if rank == 0:
        log.info("eval year %d: %d usable hours (stride=%d, this rank: %d)%s",
                 y, len(all_times), args.stride, len(my_times),
                 " [SMOKE]" if args.smoke else "")

    # ---- Part B: per-member sample retention (--save-members) ----
    member_rows = []           # (station_id, time_ns, member, value, obs, idw)
    member_path = None
    member_prev = None         # rows recovered from a previous checkpoint
    done_hours = set()         # int64 ns keys of hours already complete on this rank
    if args.save_members:
        member_path = Path(args.save_members.format(
            var=args.variable, year=args.year, rank=rank, sampler=args.sampler))
        member_path.parent.mkdir(parents=True, exist_ok=True)
        if member_path.exists() and member_path.stat().st_size > 0:
            # RESUME: checkpoints flush only at complete-hour boundaries, so
            # every hour present in the file is fully processed for this rank's
            # station shard. Skip those hours; keep their rows for the final file.
            member_prev = pl.read_parquet(str(member_path))
            prev_ns = member_prev["valid_time"].to_numpy().astype("datetime64[ns]")
            done_hours = set(np.unique(prev_ns).astype("int64").tolist())
            log.warning("members: RESUME from %s: %d rows / %d complete hours "
                        "will be skipped, not recomputed. NOTE: this run's point "
                        "metrics and preds parquet cover only the newly processed "
                        "hours.", member_path, member_prev.height, len(done_hours))
        if rank == 0:
            log.info("SAVE-MEMBERS on: per-member samples -> %s (per-rank files)",
                     args.save_members)

    def flush_members():
        """Atomic full rewrite of this rank's member parquet (tmp + os.replace).
        Called periodically and at the end; a killed run keeps the last flush.
        Buffer stays in memory (a dense year x 16 members is only ~6M rows)."""
        if member_path is None or not member_rows:
            return
        t_ns = np.array([r[1] for r in member_rows], dtype="datetime64[ns]")
        mdf = pl.DataFrame({
            "station":    [r[0] for r in member_rows],
            "valid_time": pl.Series("valid_time", t_ns).cast(pl.Datetime("ns"),
                                                             strict=False),
            "member":     pl.Series([r[2] for r in member_rows], dtype=pl.Int16),
            "value":      pl.Series([r[3] for r in member_rows], dtype=pl.Float32),
            "obs":        pl.Series([r[4] for r in member_rows], dtype=pl.Float32),
            "idw":        pl.Series([r[5] for r in member_rows], dtype=pl.Float32),
        })
        if member_prev is not None:
            mdf = pl.concat([member_prev.select(mdf.columns), mdf])
            mdf = mdf.unique(subset=["station", "valid_time", "member"],
                             keep="last", maintain_order=True)
        tmp = member_path.with_suffix(".parquet.tmp")
        mdf.write_parquet(str(tmp))
        os.replace(tmp, member_path)

    rows = []
    echo_pred, echo_idw = [], []   # normalized-space diffusion mean vs IDW, for the echo test
    echo_pred_raw = []             # echo using UNclipped mean (raw-vs-clipped diagnostic)
    resid_mag_norm = []            # |predicted residual| (normalized) -- is it ~0 everywhere?
    idw_pred_phys = []             # IDW's own physical prediction at each held-out cell
    n_outliers = [0]               # samples exceeding clip bound (list = mutable in inner scope)
    n_samples_seen = [0]
    t_sample = 0.0
    n_sampled = 0
    NE = args.n_ensemble
    n_hours_proc = 0
    t_loop0 = time.time()

    for hi, t in enumerate(my_times):
        if done_hours and int(np.datetime64(t, "ns").astype("int64")) in done_hours:
            continue   # RESUME: this hour is already complete in the checkpoint
        tnp = np.datetime64(t, "h")
        tiles, metas = build_hour_tiles(ds, tnp, args.tile)
        if not tiles:
            continue
        # Shard THIS HOUR's held-out stations across ranks (both GPUs work in
        # parallel on disjoint stations), then BATCH each rank's stations x
        # ensemble into ONE sampler pass (the dominant speedup vs 1 station/call).
        idxs = list(range(len(tiles)))
        my_idxs = idxs[rank::world] if world > 1 else idxs
        if not my_idxs:
            continue

        # build the folded batch: M = len(my_idxs) * NE
        cond_list, ctx_list, mask_list, rr_cc, sub_metas = [], [], [], [], []
        for j in my_idxs:
            x, s_xy, s_elev, s_val, s_time, s_mask = tiles[j]
            cond_list.append(torch.from_numpy(x))                              # (23,H,W)
            ctx_list.append(torch.from_numpy(np.concatenate(
                [s_xy, s_elev[:, None], s_val[:, None], s_time], axis=-1)).float())  # (N,6)
            mask_list.append(torch.from_numpy(s_mask).bool())                  # (N,)
            rr_cc.append((metas[j][2], metas[j][3]))                          # (rr,cc)
            sub_metas.append(metas[j])
        S = len(my_idxs)
        # repeat_interleave each station NE times -> (S*NE, ...)
        cond_b = torch.stack(cond_list).repeat_interleave(NE, dim=0).to(device)
        ctx_b = torch.stack(ctx_list).repeat_interleave(NE, dim=0).to(device)
        mask_b = torch.stack(mask_list).repeat_interleave(NE, dim=0).to(device)

        t0 = time.time()
        if args.sampler == "flow":
            from src.models.flow_matching import flow_sample_batched
            samp = flow_sample_batched(model, fm_cfg, device, cond_b, ctx_b, mask_b,
                                       samp_dtype, chunk=args.chunk)            # (S*NE,out,H,W)
        else:
            samp = heun_sample_batched(model, edm_cfg, device, cond_b, ctx_b, mask_b,
                                       samp_dtype, chunk=args.chunk)            # (S*NE,out,H,W)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_sample += time.time() - t0
        n_sampled += S

        samp = samp.view(S, NE, samp.shape[1], samp.shape[2], samp.shape[3])  # (S,NE,out,H,W)
        for k, meta in enumerate(sub_metas):
            sid, y_true, rr, cc, elev, idw_norm = meta
            cell = samp[k, :, 0, rr, cc].float().cpu().numpy()                # (NE,) raw samples
            # --- outlier instrumentation + optional per-sample clip ---
            # For masked_residual the sample IS the residual (truth-IDW, normalized);
            # diffusion occasionally emits extreme samples that blow up the mean and
            # the metrics. Count how many exceed the bound; optionally clip them so a
            # single bad ensemble member doesn't contaminate the posterior mean.
            n_out_local = int(np.sum(np.abs(cell) > args.clip_resid))
            n_outliers[0] += n_out_local
            n_samples_seen[0] += cell.size
            cell_raw = cell
            cell_clipped = np.clip(cell, -args.clip_resid, args.clip_resid)
            cell_use = cell_clipped if args.clip_resid_apply else cell_raw

            sample_mean = float(cell_use.mean()); spread_norm = float(cell_use.std())
            mean_raw = float(cell_raw.mean())   # for the raw-vs-clipped echo diagnostic
            field_norm = sample_mean + idw_norm if target_mode == "masked_residual" else sample_mean
            field_raw = mean_raw + idw_norm if target_mode == "masked_residual" else mean_raw
            lo, la = ds.sta_lonlat.get(sid, (None, None))
            y_pred = float(ds._denormalize(np.array([field_norm]), lon=lo, lat=la, when=tnp)[0])
            y_spread = float(ds._denormalize(np.array([field_norm + spread_norm]),
                                             lon=lo, lat=la, when=tnp)[0] - y_pred)
            # --- Part B: retain the full member set (--save-members) ---
            # Denormalize PER MEMBER (not mean-then-perturb); members use cell_use,
            # matching the point path (so mean(members) == y_pred for affine norms).
            if member_path is not None:
                members_norm = (cell_use + idw_norm) if target_mode == "masked_residual" \
                    else cell_use
                members_phys = ds._denormalize(
                    np.asarray(members_norm, dtype=np.float64),
                    lon=lo, lat=la, when=tnp)
                idw_phys_m = float(ds._denormalize(np.array([idw_norm]),
                                                   lon=lo, lat=la, when=tnp)[0])
                t_ns = tnp.astype("datetime64[ns]")
                for mk in range(cell_use.size):
                    member_rows.append((str(sid), t_ns, mk,
                                        float(members_phys[mk]),
                                        float(y_true), idw_phys_m))
            # --- contradiction diagnostic ---
            # (a) magnitude of the predicted residual (normalized). If ~0 everywhere,
            #     the model learned to output nothing and field == IDW exactly.
            # (b) IDW's OWN physical prediction at this held-out cell, so we can compare
            #     IDW-vs-truth RMSE against the diffusion-vs-truth RMSE. If they match,
            #     the member echoes IDW faithfully (smoke 0.41 was the anomaly); if
            #     diffusion is WORSE than IDW, something in the residual path adds error.
            resid_mag_norm.append(abs(sample_mean if target_mode == "masked_residual" else 0.0))
            idw_phys = float(ds._denormalize(np.array([idw_norm]), lon=lo, lat=la, when=tnp)[0])
            idw_pred_phys.append(idw_phys)
            rows.append((str(sid), float(y_true), y_pred, float(elev),
                         tnp.astype("datetime64[ns]"), abs(y_spread)))
            echo_pred.append(field_norm); echo_idw.append(idw_norm)
            echo_pred_raw.append(field_raw)   # echo using UNclipped mean

        n_hours_proc += 1
        if member_path is not None and n_hours_proc % 25 == 0:
            flush_members()   # checkpoint: a killed run keeps everything so far
        if n_hours_proc == 1 or n_hours_proc % 5 == 0 or n_hours_proc == len(my_times):
            el = time.time() - t_loop0
            rate = el / n_hours_proc
            eta_h = rate * (len(my_times) - n_hours_proc) / 3600.0
            log.warning("progress[rank%d]: %d/%d hours (%.1f%%) | %.0f s/hour | "
                        "elapsed %.1f h | ETA %.1f h%s",
                        rank, n_hours_proc, len(my_times),
                        100.0 * n_hours_proc / len(my_times), rate,
                        el / 3600.0, eta_h,
                        " | members buffered: %d" % len(member_rows)
                        if member_path is not None else "")

        if args.smoke and hi >= 3:
            break

    # ---- Part B: final member flush (EVERY rank, before the rank!=0 return) ----
    if member_path is not None:
        flush_members()
        log.warning("members: wrote %d rows -> %s%s", len(member_rows), member_path,
                    " [SMOKE]" if args.smoke else "")

    # ---- gather rows across ranks to rank 0 ----
    # MEMBERS MODE: skip the gather entirely. The member parquets are per-rank
    # files and need no communication; the gather only feeds point-metric
    # diagnostics already covered by the verdict runs. With no collectives there
    # is nothing to time out, so a fast rank simply exits while the slow rank
    # keeps working (observed on this host: GPU1 sustains ~280 s/hour vs GPU0
    # ~595 s/hour, so rank finish times can differ by many hours, far beyond
    # any sane collective timeout, especially under resume).
    if world > 1 and args.save_members:
        log.warning("members mode: skipping cross-rank gather (no collectives, "
                    "no timeout risk). Point metrics below cover THIS RANK's "
                    "hours only; combined preds parquet is not written.")
    elif world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows)
        ep = [None] * world; ei = [None] * world; epr = [None] * world
        dist.all_gather_object(ep, echo_pred); dist.all_gather_object(ei, echo_idw)
        dist.all_gather_object(epr, echo_pred_raw)
        rm = [None] * world; ip = [None] * world
        dist.all_gather_object(rm, resid_mag_norm); dist.all_gather_object(ip, idw_pred_phys)
        oc = [None] * world; sc = [None] * world
        dist.all_gather_object(oc, n_outliers[0]); dist.all_gather_object(sc, n_samples_seen[0])
        if rank == 0:
            rows = [r for part in gathered for r in part]
            echo_pred = [v for part in ep for v in part]
            echo_idw = [v for part in ei for v in part]
            echo_pred_raw = [v for part in epr for v in part]
            resid_mag_norm = [v for part in rm for v in part]
            idw_pred_phys = [v for part in ip for v in part]
            n_outliers[0] = sum(oc); n_samples_seen[0] = sum(sc)

    if rank != 0:
        if world > 1:
            dist.destroy_process_group()
        return

    # ---- latency report (the realtime gate) ----
    if n_sampled > 0:
        per_station = t_sample / n_sampled
        n_hours_done = len([1 for _ in my_times[:4]]) if args.smoke else max(1, len(my_times))
        per_hour = t_sample / n_hours_done   # this rank's wall-time per hour (both ranks parallel)
        n_steps_log = (fm_cfg.n_ode_steps if args.sampler == "flow"
                       else edm_cfg.n_sampling_steps)
        log.info("LATENCY: %.3f s/station amortized | %.1f s/analysis-hour wall "
                 "(sampler=%s, n_steps=%d, n_ensemble=%d, batched=True, "
                 "station-sharded across %d GPU(s)). "
                 "vs the old 1-station-at-a-time ~615 s/hour.",
                 per_station, per_hour, args.sampler, n_steps_log,
                 args.n_ensemble, world)

    # ---- outlier instrumentation (diagnose blown samples) ----
    if n_samples_seen[0] > 0:
        rate = 100.0 * n_outliers[0] / n_samples_seen[0]
        log.info("OUTLIERS: %d / %d samples (%.3f%%) had |residual| > %.1f (normalized). "
                 "%s",
                 n_outliers[0], n_samples_seen[0], rate, args.clip_resid,
                 "CLIPPED (applied to means)." if args.clip_resid_apply
                 else "NOT clipped (instrument only; re-run with --clip-resid-apply to clip).")

    # ---- echo diagnostic (the Option-A test), raw vs clipped ----
    if len(echo_pred) > 2:
        ep = np.array(echo_pred); ei = np.array(echo_idw); epr = np.array(echo_pred_raw)
        corr = float(np.corrcoef(ep, ei)[0, 1])
        rmse = float(np.sqrt(np.mean((ep - ei) ** 2)))
        corr_raw = float(np.corrcoef(epr, ei)[0, 1])
        rmse_raw = float(np.sqrt(np.mean((epr - ei) ** 2)))
        log.info("ECHO TEST (normalized): used corr=%.4f rmse=%.4f | RAW(unclipped) corr=%.4f rmse=%.4f",
                 corr, rmse, corr_raw, rmse_raw)
        log.info("ECHO reading: corr~1 => ECHOES IDW; meaningful deviation => learned structure IDW "
                 "lacks. If RAW corr~1 but USED (clipped) corr drops, the echo was an OUTLIER "
                 "artifact, not true behavior. Final word is the stacker weight.")

    # ---- sane-range check + write ----
    if rows:
        yp = np.array([r[2] for r in rows]); yt = np.array([r[1] for r in rows])
        rmse_pt = float(np.sqrt(np.mean((yp - yt) ** 2)))
        bias = float(np.mean(yp - yt))
        bf = float(np.sqrt(max(0.0, rmse_pt**2 - bias**2)))
        # robust view: median abs error + how many predictions are wild
        ae = np.abs(yp - yt)
        medae = float(np.median(ae))
        n_wild = int(np.sum(ae > 10.0))   # >10 deg error = implausible for air temp
        log.info("POINT METRIC (n=%d): RMSE=%.4f bias=%.4f bias-free=%.4f medAE=%.4f | "
                 "y_pred range [%.3f, %.3f] | wild(|err|>10): %d",
                 len(rows), rmse_pt, bias, bf, medae, float(yp.min()), float(yp.max()), n_wild)

        # ---- CONTRADICTION DIAGNOSTIC: resolve "echoes IDW yet worse than IDW" ----
        if resid_mag_norm and idw_pred_phys:
            rmag = np.array(resid_mag_norm)
            idwp = np.array(idw_pred_phys)
            # (a) is the predicted residual collapsing to ~0? (field == IDW)
            log.info("RESID MAG (normalized |mean residual|): mean=%.4f median=%.4f p90=%.4f max=%.4f "
                     "-- near 0 => model outputs ~nothing, field == IDW.",
                     float(rmag.mean()), float(np.median(rmag)),
                     float(np.percentile(rmag, 90)), float(rmag.max()))
            # (b) IDW's OWN error vs truth at these exact held-out cells
            idw_rmse = float(np.sqrt(np.mean((idwp - yt) ** 2)))
            idw_bias = float(np.mean(idwp - yt))
            idw_medae = float(np.median(np.abs(idwp - yt)))
            log.info("IDW-AT-CELL vs truth (same held-out cells): RMSE=%.4f bias=%.4f medAE=%.4f",
                     idw_rmse, idw_bias, idw_medae)
            # (c) the verdict on the contradiction
            log.info("DIFF-vs-IDW: diffusion RMSE=%.4f, IDW RMSE=%.4f, delta=%+.4f. "
                     "If ~equal => member faithfully echoes IDW (the 4-hr smoke 0.41 was the anomaly). "
                     "If diffusion >> IDW => the residual path ADDS error (eval bug to hunt). "
                     "If diffusion < IDW => member genuinely helps (smoke was right, this stride wrong).",
                     rmse_pt, idw_rmse, rmse_pt - idw_rmse)

    if args.smoke:
        log.info("SMOKE: %d predictions, finite=%s. No parquet written.",
                 len(rows), bool(np.all(np.isfinite([r[2] for r in rows]))) if rows else False)
    else:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        out = REPORT_DIR / f"preds_{args.variable}_{y}-01-01_{y+1}-01-01_diffusion.parquet"
        if args.save_members:
            if world > 1:
                # No gather in members mode, so rows here are rank 0's hours
                # only; a combined preds parquet would be misleading. Skip it.
                log.warning("members mode (world=%d): preds parquet not written "
                            "(rank-local rows only). Member parquets are the "
                            "product of this run.", world)
                out = None
            else:
                # CLOBBER GUARD: member runs (different stride/sampling) must never
                # overwrite the original verdict parquet that Stage 0 and the
                # stacker depend on.
                out = REPORT_DIR / (f"preds_{args.variable}_{y}-01-01_{y+1}-01-01"
                                    f"_{args.sampler}_membersrun.parquet")
        # Build the time column as an explicit ns-typed Series. The rows hold
        # numpy datetime64[ns]; constructing the Series with an explicit dtype
        # (instead of cast(Datetime('ns')) after the fact) avoids the us<->ns
        # mislabel overflow (the year-55969 crash) seen when polars infers us.
        if out is not None:
            times_ns = np.array([r[4] for r in rows], dtype="datetime64[ns]")
            time_col = pl.Series("time", times_ns).cast(pl.Datetime("ns"), strict=False)
            df = pl.DataFrame({
                "station_id": [r[0] for r in rows],
                "y_true":     [r[1] for r in rows],
                "y_pred":     [r[2] for r in rows],
                "elev_m":     [r[3] for r in rows],
                "time":       time_col,
                "y_spread":   [r[5] for r in rows],
            })
            df.write_parquet(str(out))
            log.info("wrote %s (%d rows)", out.name, df.height)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
