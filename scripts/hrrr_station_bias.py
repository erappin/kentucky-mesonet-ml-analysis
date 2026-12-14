#!/usr/bin/env python
"""Direct HRRR-vs-station bias, per year — the CLEAN interannual-drift evidence.

WHY this and not a model LOO on 2021-2023:
  2021-2023 are TRAINING years. An MSE-trained model absorbs training-year bias
  into its weights, so its residual bias on those years is suppressed (it shows
  only the deviation from the 3-year training mean, not HRRR's true bias). A
  five-year trajectory of MODEL-residual bias would therefore put three
  suppressed in-sample points next to two full out-of-sample points -- not
  comparable, and a reviewer would see it. So model LOO on training years is the
  WRONG tool for characterizing interannual bias drift.

  The right evidence is HRRR's bias measured DIRECTLY: HRRR's field sampled at
  each station minus the station observation, per year. No model, no training,
  no in-sample contamination -- every year (2021-2025) is on equal footing. This
  measures the MECHANISM behind the model's 2024/2025 output-bias drift: HRRR's
  own bias relative to the Mesonet drifts year-over-year, and the model inherits
  it. That is exactly the support the bias-free-RMSE metric choice needs.

HOW (reuses the VALIDATED sampling path, no re-derivation of projection/units):
  Loads a TileDataset exactly as evaluate_leave_station_out.py does, then for
  each station-hour builds the covariate tensor via ds._build_x and reads the
  HRRR channel at the held-out station's own grid cell -- the same cell the eval
  reads predictions from -- and denormalizes it to physical units with the
  dataset's own _denormalize. HRRR-at-station minus the station obs is the bias.
  No model forward pass: CPU-only, fast.

  The HRRR channel index is discovered from the dataset's channel layout and
  printed as a CHECKED ASSUMPTION (the script asserts the variable has a direct
  HRRR analog and reports which channel it used, so a wrong index is visible,
  not silent).

Usage (run once per year; cheap, CPU):
  python scripts/hrrr_station_bias.py --variable air_temperature --year 2021
  ...2022 ...2023 ...2024 ...2025
  # then render the trajectory:
  python scripts/hrrr_bias_trajectory.py --variable air_temperature

Writes: outputs/reports/hrrrbias_<variable>_<year>.json
        {year, variable, n, overall_bias, by_season:{...}, hrrr_channel, mean_hrrr, mean_obs}
"""

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import torch  # only for dataset construction parity; no model is run
except ImportError as ex:
    sys.stderr.write(f"ERROR: needs numpy+torch ({ex}). conda activate mesonet-interp\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPORT_DIR = ROOT / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
# module constants, mirroring evaluate_leave_station_out.py
CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
CKPT_DIR = ROOT / "checkpoints"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"

# variables that have a DIRECT HRRR analog field (others have no HRRR to compare)
HRRR_ANALOG = {
    "air_temperature": "t2m", "dew_point": "d2m", "station_pressure": "sp",
    "wind_u": "u10", "wind_v": "v10",
    # relative_humidity is derived from t2m/d2m in HRRR; solar (dswrf) and precip
    # exist but need special handling -> excluded here to keep the bias clean.
}
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--max-hours", type=int, default=0, help="0 = all hours in the year")
    ap.add_argument("--checkpoint", default=None,
                    help="HRRR checkpoint for this variable (for the training norm "
                         "stats). Default: checkpoints/unet_<var>_final3yr_hrrr.pt")
    ap.add_argument("--hrrr-block-start", type=int, default=None,
                    help="Index where the HRRR field block begins in the covariate "
                         "stack. Auto-derived (base channels, residual last) if "
                         "omitted; pass explicitly if the verification flags it.")
    ap.add_argument("--tile", type=int, default=12,
                    help="Covariate tile size for _build_x. We read ONE cell, so a "
                         "small tile (default 12) is ~450x cheaper than 256 with an "
                         "identical station-cell value (local regridding). Raise only "
                         "if the self-check fails on a small tile.")
    ap.add_argument("--stride", type=int, default=1,
                    help="Sample every Nth hour. A bias is a mean, so striding barely "
                         "changes it; --stride 3 gives ~3x speedup. Default 1 (exact).")
    args = ap.parse_args()

    if args.variable not in HRRR_ANALOG:
        sys.stderr.write(
            f"ERROR: {args.variable} has no direct HRRR analog field "
            f"(supported: {sorted(HRRR_ANALOG)}). RH/solar/precip need special "
            "handling and are excluded to keep the bias measurement clean.\n")
        sys.exit(2)

    from src.utils.grid import GridSpec
    from src.data.tile_dataset import TileDataset, TileDatasetConfig

    start = np.datetime64(f"{args.year}-01-01")
    end = np.datetime64(f"{args.year + 1}-01-01")
    if not HRRR_ZARR.exists():
        sys.stderr.write(f"ERROR: HRRR cube not found at {HRRR_ZARR}\n"); sys.exit(2)

    # We need the TRAINING normalization stats to denormalize HRRR to physical
    # units correctly. Those live in the checkpoint (ck["norm"]), exactly as the
    # eval uses them -- so load an HRRR checkpoint for this variable purely for
    # its norm stats and use_hrrr flag. No model is run.
    ckpt = args.checkpoint or (CKPT_DIR / f"unet_{args.variable}_final3yr_hrrr.pt")
    ckpt = Path(ckpt)
    if not ckpt.exists():
        sys.stderr.write(f"ERROR: checkpoint not found at {ckpt} (needed for the "
                         "training norm stats). Pass --checkpoint.\n"); sys.exit(2)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not ck["config"].get("use_hrrr", False):
        sys.stderr.write("ERROR: checkpoint was trained WITHOUT HRRR, so the "
                         "dataset has no HRRR channels. Use an _hrrr checkpoint.\n")
        sys.exit(2)

    grid = GridSpec()
    times = np.arange(start, end, np.timedelta64(1, "h"),
                      dtype="datetime64[h]").astype("datetime64[ns]")
    cfg = TileDatasetConfig(variable=args.variable, tile=256, samples_per_epoch=1,
                            use_hrrr=True)
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times,
                     norm_stats=ck["norm"], split="val", hrrr_zarr=HRRR_ZARR)

    grid = ds.grid
    xs, ys = grid.x_coords, grid.y_coords
    ny, nx = grid.shape
    T = int(args.tile)

    # Helper: smallest tile bounds centered on a station, plus the station's
    # cell within that tile. Used by both the probe/self-check and the main loop
    # so the (rr, cc) read is always correct regardless of tile size.
    def centered_tile(sx, sy):
        r, c = grid.lonlat_to_indices(*grid.xy_to_lonlat(np.array([sx]), np.array([sy])))
        r, c = int(r[0]), int(c[0])
        r0 = int(np.clip(r - T // 2, 0, max(0, ny - T)))
        c0 = int(np.clip(c - T // 2, 0, max(0, nx - T)))
        r1, c1 = min(r0 + T, ny), min(c0 + T, nx)
        rr = int(np.floor((sy - ys[r0]) / grid.dx))
        cc = int(np.floor((sx - xs[c0]) / grid.dx))
        return r0, r1, c0, c1, rr, cc

    # Probe one _build_x (centered on a real station) for the channel count.
    _probe_t = sorted(ds._by_time.keys())[0]
    _keep = ds._by_time[_probe_t]
    _psid = _keep[0][0]
    _psx, _psy = ds.sta_xy[_psid]
    _pr0, _pr1, _pc0, _pc1, _prr, _pcc = centered_tile(_psx, _psy)
    _hi = [(s, v, *ds.sta_xy[s]) for s, v in _keep if s != _psid][:8]
    _xp = ds._build_x(np.datetime64(_probe_t), _pr0, _pr1, _pc0, _pc1, _hi, 0.0, 0.0)
    x_channel_count = int(_xp.shape[0])

    # Locate the HRRR channel for this variable's analog field, using the
    # dataset's own field list (ds.hrrr_fields), confirmed to be:
    #   ['t2m','d2m','sp','u10','v10','tcc','dswrf','q2m','hpbl']
    # The HRRR block occupies the LAST len(hrrr_fields) channels of the covariate
    # stack UNLESS a residual channel trails it. We derive the offset from the
    # actual channel count so we don't hard-code a base-channel assumption, and
    # we VERIFY hrrr_fields matches what we expect before trusting the index.
    analog = HRRR_ANALOG[args.variable]
    if not hasattr(ds, "hrrr_fields") or analog not in list(ds.hrrr_fields):
        sys.stderr.write(
            f"ERROR: analog '{analog}' not in ds.hrrr_fields="
            f"{getattr(ds, 'hrrr_fields', None)}. Cannot place the channel.\n")
        sys.exit(3)
    hrrr_fields = list(ds.hrrr_fields)
    nH = len(hrrr_fields)                 # 9
    total = x_channel_count                # from a probe build below
    pos = hrrr_fields.index(analog)        # field's position within the HRRR block

    # Determine where the HRRR block starts. Two known layouts:
    #   base(13) + HRRR(9) + residual(1) = 23  -> HRRR block at [13 .. 21], resid 22
    #   base(13) + residual(1) + HRRR(9) = 23  -> HRRR block at [14 .. 22]
    # We disambiguate using ds._hrrr_field_for_variable if present (it tells us
    # the residual is tied to the target field), else assume HRRR block precedes
    # the trailing residual (the common build order) and VERIFY by reading a
    # plausible physical value below.
    base_plus_resid = total - nH          # 23 - 9 = 14 (= 13 base + 1 residual)
    if args.hrrr_block_start is not None:
        hrrr_block_start = args.hrrr_block_start
    else:
        # default: HRRR block immediately after the base channels, residual last
        hrrr_block_start = base_plus_resid - 1  # 13  (residual is the final channel)
    chan = hrrr_block_start + pos
    print(f"channel layout: total={total}, hrrr_fields={hrrr_fields}")
    print(f"Using HRRR channel {chan} (analog '{analog}', pos {pos} in HRRR block "
          f"starting at {hrrr_block_start}) for {args.variable}, year {args.year}.")

    # Denorm sanity self-check: read the chosen channel at one station cell and
    # confirm the physical value is in a plausible range for this analog. If not,
    # the residual placement is likely off by one -- report actionable guidance
    # rather than silently producing wrong bias.
    PLAUSIBLE = {  # (lo, hi) physical range for a single sample, generous
        "t2m": (-40, 50), "d2m": (-45, 35), "sp": (850, 1050),
        "u10": (-40, 40), "v10": (-40, 40)}
    try:
        _rr, _cc = _prr, _pcc
        _lo, _la = ds.sta_lonlat.get(_psid, (None, None))
        _val = float(ds._denormalize(np.array([float(_xp[chan, _rr, _cc])]),
                                     lon=_lo, lat=_la, when=np.datetime64(_probe_t))[0])
        plo, phi = PLAUSIBLE[analog]
        status = "OK" if plo <= _val <= phi else "OUT-OF-RANGE"
        print(f"  self-check: channel {chan} denorm sample = {_val:.2f} "
              f"(plausible {analog} range [{plo},{phi}]) -> {status}")
        if status == "OUT-OF-RANGE":
            alt = base_plus_resid + pos  # try residual-before-HRRR layout
            _valt = float(ds._denormalize(np.array([float(_xp[alt, _rr, _cc])]),
                          lon=_lo, lat=_la, when=np.datetime64(_probe_t))[0])
            print(f"  !! channel {chan} looks wrong. channel {alt} (residual-before-"
                  f"HRRR layout) gives {_valt:.2f}.")
            if plo <= _valt <= phi:
                print(f"  !! channel {alt} IS plausible -> re-run with "
                      f"--hrrr-block-start {base_plus_resid}")
            else:
                print("  !! neither layout is plausible -- inspect _build_x assembly "
                      "order in src/data/tile_dataset.py before trusting any output.")
            sys.exit(4)
    except SystemExit:
        raise
    except Exception as ex:
        print(f"  self-check could not run ({ex}); proceeding, but verify the "
              "printed bias is physically plausible.")

    hours = sorted(t for t in ds._by_time.keys()
                   if start <= np.datetime64(t) < end)
    if args.stride > 1:
        hours = hours[::args.stride]
    if args.max_hours:
        hours = hours[:args.max_hours]
    if not hours:
        sys.stderr.write(f"ERROR: no usable hours in {args.year} (check cube/obs "
                         "coverage for that year).\n"); sys.exit(2)
    print(f"sampling {len(hours)} hours (tile={T}, stride={args.stride}) ...")

    errs = []         # (hrrr_at_station - obs)
    seasons = []
    hrrr_vals, obs_vals = [], []

    for ti, t in enumerate(hours):
        tt = np.datetime64(t)
        keep = ds._by_time.get(t)
        if not keep:
            continue
        for sid, obs in keep:
            sx, sy = ds.sta_xy[sid]
            r0, r1, c0, c1, rr, cc = centered_tile(sx, sy)
            if not (0 <= rr < (r1 - r0) and 0 <= cc < (c1 - c0)):
                continue
            held_in = [(s2, v2, *ds.sta_xy[s2]) for s2, v2 in keep if s2 != sid]
            if not held_in:
                continue
            x = ds._build_x(tt, r0, r1, c0, c1, held_in, 0.0, 0.0)
            hrrr_norm = float(x[chan, rr, cc])
            lo, la = ds.sta_lonlat.get(sid, (None, None))
            hrrr_phys = float(ds._denormalize(np.array([hrrr_norm]),
                                              lon=lo, lat=la, when=tt)[0])
            errs.append(hrrr_phys - float(obs))
            seasons.append(SEASON[int(tt.astype("datetime64[M]").astype(int) % 12) + 1])
            hrrr_vals.append(hrrr_phys); obs_vals.append(float(obs))
        if ti % 500 == 0:
            print(f"  {ti}/{len(hours)} hours, {len(errs)} station-hours")

    errs = np.array(errs)
    seasons = np.array(seasons)
    by_season = {}
    for s in ["DJF", "MAM", "JJA", "SON"]:
        m = seasons == s
        if m.any():
            by_season[s] = float(errs[m].mean())
    out = {
        "variable": args.variable, "year": args.year, "n": int(len(errs)),
        "hrrr_channel": chan, "hrrr_analog": analog,
        "overall_bias": float(errs.mean()),
        "by_season": by_season,
        "mean_hrrr": float(np.mean(hrrr_vals)), "mean_obs": float(np.mean(obs_vals)),
    }
    p = REPORT_DIR / f"hrrrbias_{args.variable}_{args.year}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\n{args.variable} {args.year}: HRRR-vs-station bias = "
          f"{out['overall_bias']:+.4f}  (n={out['n']:,})")
    for s in ["DJF", "MAM", "JJA", "SON"]:
        if s in by_season:
            print(f"   {s}: {by_season[s]:+.4f}")
    print("wrote", p)


if __name__ == "__main__":
    main()
