#!/usr/bin/env python3
"""
patch_predict_fieldump.py - Part B Fig. 2: add a --dump-field-hour mode to
scripts/predict_diffusion_loo.py that samples ONE analysis hour on the tile
centered at a chosen station, conditioning on ALL stations in the tile (the
operational product view, no leave-one-out holdout), and writes the member
fields in physical units to an npz that make_fig2.py plots.

Only z / log1pz normalized variables are supported for the whole-tile
denormalization (air_temperature and station_pressure qualify).

Run from the repo root (idempotent-guarded, writes a .bak first):
    python scripts/patch_predict_fieldump.py
Then:
    python scripts/predict_diffusion_loo.py --variable air_temperature \
        --use-hrrr --dump-field-hour 2025-02-07T00 --dump-field-center HDGV
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

TARGET = Path("scripts/predict_diffusion_loo.py")


def sub(src: str, old: str, new: str, tag: str) -> str:
    n = src.count(old)
    assert n == 1, f"[{tag}] anchor found {n} times (expected 1); server file " \
                   f"differs -- do not force."
    return src.replace(old, new)


ARGS = '''    ap.add_argument("--dump-field-hour", default="",
                    help="Fig. 2 mode: sample this ISO hour (e.g. 2025-02-07T00) "
                         "on one tile with ALL stations conditioning, write the "
                         "member fields npz, and exit (no LOO evaluation)")
    ap.add_argument("--dump-field-center", default="HDGV",
                    help="station id at the tile center for --dump-field-hour")
    ap.add_argument("--dump-field-out",
                    default="outputs/reports/field_members_{var}_{hour}.npz")
'''

FUNC = '''

def dump_field_hour(args, ds, model, edm_cfg, fm_cfg, samp_dtype, device, log):
    """Fig. 2 producer: one hour, one tile, all stations, NE members, physical
    units. Residual samples are added to the tile's normalized IDW prior and
    the sum is denormalized tile-wide (z / log1pz families only)."""
    import json
    t = np.datetime64(args.dump_field_hour, "h").astype("datetime64[ns]")
    keep = ds._by_time.get(np.datetime64(t, "h"))
    assert keep, f"no valid observations at {args.dump_field_hour}"
    kind = ds.norm["kind"]
    assert kind in ("z", "log1pz"), \\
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
        [s_xy, s_elev[:, None], s_val[:, None], s_time], -1)).float() \\
        .unsqueeze(0).repeat_interleave(NE, 0).to(device)
    mask_b = torch.from_numpy(s_mask).bool().unsqueeze(0) \\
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


'''

HOOK = '''    all_times = [t for t in times if ds._by_time.get(np.datetime64(t, "h")) is not None]
'''

HOOK_NEW = '''    if args.dump_field_hour:
        if rank == 0:
            dump_field_hour(args, ds, model, edm_cfg, fm_cfg, samp_dtype,
                            device, log)
        if world > 1:
            dist.barrier()
            dist.destroy_process_group()
        return

    all_times = [t for t in times if ds._by_time.get(np.datetime64(t, "h")) is not None]
'''


def main() -> int:
    src = TARGET.read_text()
    if "dump_field_hour" in src:
        print("already patched; nothing to do")
        return 0
    shutil.copy2(TARGET, TARGET.with_suffix(".py.bak"))
    src = sub(src, '    ap.add_argument("--seed", type=int, default=0)\n',
              ARGS + '    ap.add_argument("--seed", type=int, default=0)\n', "args")
    src = sub(src, "\ndef main():\n", FUNC + "\ndef main():\n", "func")
    src = sub(src, HOOK, HOOK_NEW, "hook")
    TARGET.write_text(src)
    import py_compile
    py_compile.compile(str(TARGET), doraise=True)
    print(f"patched {TARGET} (backup at {TARGET}.bak)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
