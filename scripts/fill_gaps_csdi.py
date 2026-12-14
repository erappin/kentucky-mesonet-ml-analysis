#!/usr/bin/env python3
"""fill_gaps_csdi.py -- run the gap-filling pipeline with the trained
CSDI model, the shared per-station covariate sampler, and the fitted
conformal calibrator.

What it assembles (all verified against this repo's actual layout):
  * Station metadata via MesonetLoader + KYMN_Fall2025_Sites.csv
    (same source as training -> identical station->cell mapping).
  * NeighborIndex(cadence_minutes=60) -- the hourly cache cadence.
  * StationCovariateSampler on covariate_hrrr.zarr + static.zarr; its
    sample_station is passed as the 2-arg covariate_lookup the patched
    runner expects.
  * CSDINet rebuilt from norm-stats/channel counts and loaded from the
    protected checkpoint.
  * ConformalCalibrator loaded from a NAME-KEYED, UNIT-SCALED copy of
    conformal.json: training calibrated in normalized units with
    integer variable keys, but the runner applies adjustments to
    physical value+/-sigma bands keyed by variable NAME, so each Q-hat
    is multiplied by that variable's training std and re-keyed.
  * The runner class discovered by introspection (the class in
    src.imputation.runner that defines fill), constructed by dataclass
    field introspection, with norm_stats attached for the patched
    normalize/denormalize wrap.

Usage:
    python scripts/fill_gaps_csdi.py --inspect
    python scripts/fill_gaps_csdi.py --smoke
    python scripts/fill_gaps_csdi.py            # full fill
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("fill_gaps")

DEF_CACHE = REPO / "data" / "cache" / "stations.parquet"
DEF_OUT = REPO / "data" / "processed" / "stations_gapfilled.parquet"
DEF_CKPT = REPO / "checkpoints" / "csdi_86stn_3yr_s72_e60.pt"
DEF_CONFORMAL = REPO / "checkpoints" / "conformal.json"
DEF_NORM = REPO / "data" / "processed" / "csdi_tensors" / "csdi_norm_stats.npz"
DEF_CUBE = REPO / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
DEF_STATIC = REPO / "data" / "static" / "static.zarr"
SITES_CSV = REPO / "KYmesDATA_2021_2025" / "KYMN_Fall2025_Sites.csv"
CSV_DIR = REPO / "KYmesDATA_2020_2025"


def load_meta(ids_in_cache: list[str]) -> pd.DataFrame:
    from src.data.mesonet_loader import MesonetLoader
    loader = MesonetLoader(data_dir=CSV_DIR, qc_cfg=None,
                           metadata_csv=SITES_CSV)
    md = loader.load_metadata()
    if md.empty:
        raise FileNotFoundError("load_metadata() returned empty")
    md = md[md["station_id"].isin(ids_in_cache)]
    log.info("Metadata: %d of %d cache stations", len(md), len(ids_in_cache))
    return md[["station_id", "latitude", "longitude"]].reset_index(drop=True)


def build_named_conformal(conformal_path: Path, norm_path: Path) -> Path:
    """Rewrite conformal.json: integer keys -> variable names, and scale
    each additive adjustment from normalized to physical units by that
    variable's training std. Writes conformal_named.json alongside."""
    raw = json.loads(conformal_path.read_text())
    z = np.load(norm_path, allow_pickle=True)
    variables = [str(v) for v in z["variables"]]
    stds = z["stds"].astype(float)
    if raw.get("_named"):
        log.info("conformal file already name-keyed")
        return conformal_path
    adj = {}
    edges = {}
    for k, v in raw["adjustments"].items():
        name = variables[int(k)]
        adj[name] = [float(a) * stds[int(k)] for a in v]
        edges[name] = raw.get("strata_edges", {}).get(k, [])
        log.info("  %-8s Q^ %+.4f (norm) -> %+.4f (%s units)",
                 name, raw["adjustments"][k][0], adj[name][0], name)
    out = {"alpha": raw["alpha"], "n_strata": raw.get("n_strata", 1),
           "adjustments": adj, "strata_edges": edges, "_named": True}
    dest = conformal_path.with_name("conformal_named.json")
    dest.write_text(json.dumps(out, indent=2))
    log.info("Wrote %s", dest)
    return dest


def load_net(ckpt_path: Path, n_vars: int, seq_len: int, n_side: int,
             device):
    import torch
    from src.imputation.csdi import CSDIConfig, CSDINet
    cfg = CSDIConfig(n_vars=n_vars, seq_len=seq_len, n_side=n_side)
    net = CSDINet(cfg).to(device)
    ck = torch.load(ckpt_path, map_location=device)
    sd = ck
    if isinstance(ck, dict) and not any(k.endswith(".weight") for k in ck):
        for key in ("model", "state_dict", "net", "ema"):
            if key in ck:
                sd = ck[key]
                break
    try:
        net.load_state_dict(sd)
    except RuntimeError:
        stripped = {k.split(".", 1)[1] if k.startswith(("net.", "module."))
                    else k: v for k, v in sd.items()}
        net.load_state_dict(stripped)
    net.eval()
    log.info("Loaded CSDINet from %s (n_vars=%d seq_len=%d n_side=%d)",
             ckpt_path.name, n_vars, seq_len, n_side)
    return net, cfg


def find_runner_class():
    import src.imputation.runner as R
    cands = [obj for _, obj in vars(R).items()
             if inspect.isclass(obj) and obj.__module__ == R.__name__
             and hasattr(obj, "run")]
    if len(cands) != 1:
        raise RuntimeError(f"expected 1 runner class with .fill, found "
                           f"{[c.__name__ for c in cands]}")
    log.info("Runner class: %s", cands[0].__name__)
    return cands[0]


def default_detector_cfg():
    """Find and instantiate the gap-detection config dataclass with its
    defaults."""
    import src.imputation.gap_detection as G
    cands = [obj for name, obj in vars(G).items()
             if dataclasses.is_dataclass(obj) and inspect.isclass(obj)
             and "config" in name.lower()]
    if not cands:
        cands = [obj for _, obj in vars(G).items()
                 if dataclasses.is_dataclass(obj) and inspect.isclass(obj)]
    if len(cands) != 1:
        raise RuntimeError(f"gap_detection config ambiguous: "
                           f"{[c.__name__ for c in cands]} -- pin it in "
                           "default_detector_cfg()")
    req = [f.name for f in dataclasses.fields(cands[0])
           if f.default is dataclasses.MISSING
           and f.default_factory is dataclasses.MISSING]
    if req:
        raise RuntimeError(f"{cands[0].__name__} has required fields {req}; "
                           "supply them in default_detector_cfg()")
    log.info("Detector config: %s (defaults)", cands[0].__name__)
    return cands[0]()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-cache", type=Path, default=DEF_CACHE)
    ap.add_argument("--out-cache", type=Path, default=DEF_OUT)
    ap.add_argument("--ckpt", type=Path, default=DEF_CKPT)
    ap.add_argument("--conformal", type=Path, default=DEF_CONFORMAL)
    ap.add_argument("--norm-stats", type=Path, default=DEF_NORM)
    ap.add_argument("--cube", type=Path, default=DEF_CUBE)
    ap.add_argument("--static", type=Path, default=DEF_STATIC)
    ap.add_argument("--seq-len", type=int, default=72)
    ap.add_argument("--k-neighbors", type=int, default=8)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--n-steps", type=int, default=40)
    ap.add_argument("--smoke", action="store_true",
                    help="3 stations, Jan-Feb 2021, temp in/out caches")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    import torch
    from src.features.station_covariates import (
        StationCovariateSampler, N_CHANNELS)
    from src.features.feature_engineering import NeighborIndex
    from src.imputation.conformal import ConformalCalibrator

    RunnerCls = find_runner_class()
    if args.inspect:
        print(f"\n{RunnerCls.__name__} fields:")
        for f in dataclasses.fields(RunnerCls):
            d = ("<required>" if f.default is dataclasses.MISSING
                 and f.default_factory is dataclasses.MISSING else f.default)
            print(f"  {f.name}: {f.type} = {d!r}")
        print(f"\nfill{inspect.signature(RunnerCls.run)}")
        return 0

    # ---------------- Norm stats (defines the variable order) ----------
    z = np.load(args.norm_stats, allow_pickle=True)
    variables = [str(v) for v in z["variables"]]
    means = z["means"].astype(np.float32)
    stds = z["stds"].astype(np.float32)
    log.info("Norm stats: %s", dict(zip(variables, np.round(stds, 3))))

    # ---------------- Smoke subset --------------------------------------
    in_cache = args.in_cache
    out_cache = args.out_cache
    if args.smoke:
        win = (pl.scan_parquet(args.in_cache)
               .filter(pl.col("time") < pd.Timestamp("2021-03-01", tz="UTC"))
               .collect())
        ids3 = sorted(win.filter(pl.col("is_valid"))
                      ["station_id"].value_counts()
                      .sort("count", descending=True)
                      ["station_id"].to_list())[:3]
        ids3 = sorted(win.filter(pl.col("is_valid"))["station_id"]
                      .value_counts().sort("count", descending=True)
                      .head(3)["station_id"].to_list())
        sm = win.filter(pl.col("station_id").is_in(ids3))
        in_cache = args.out_cache.parent / "smoke_cache.parquet"
        out_cache = args.out_cache.parent / "smoke_gapfilled.parquet"
        # Inject a synthetic 48-h outage (type C) so the smoke
        # exercises the diffusion path; these stations are ~100% observed.
        gap_sid = ids3[0]
        g0 = pd.Timestamp("2021-02-10 00:00", tz="UTC")
        g1 = pd.Timestamp("2021-02-12 00:00", tz="UTC")
        # ALL variables out -> a whole-station outage, which classifies as
        # type C (a single-variable outage with the rest valid is type D).
        hit = (pl.col("station_id") == gap_sid) \
              & (pl.col("time") >= g0) & (pl.col("time") < g1)
        n_hit = sm.filter(hit).height
        sm = sm.with_columns(
            pl.when(hit).then(False).otherwise(pl.col("is_valid"))
              .alias("is_valid"),
            pl.when(hit).then(None).otherwise(pl.col("value"))
              .alias("value"))
        log.info("SMOKE: injected 48-h WHOLE-STATION outage: %s (%d rows)",
                 gap_sid, n_hit)
        in_cache.parent.mkdir(parents=True, exist_ok=True)
        sm.write_parquet(in_cache)
        log.info("SMOKE: %d rows / %s -> %s", len(sm), ids3, in_cache)

    ids = (pl.scan_parquet(in_cache).select("station_id").unique()
           .collect()["station_id"].to_list())
    meta = load_meta(ids)

    # ---------------- Components ----------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    neighbor_index = NeighborIndex(cache_path=in_cache,
                                   metadata=meta,
                                   k=args.k_neighbors,
                                   cadence_minutes=60)
    sampler = StationCovariateSampler(cube_path=args.cube,
                                      static_path=args.static,
                                      metadata=meta)

    net, csdi_cfg = load_net(args.ckpt, n_vars=len(variables),
                             seq_len=args.seq_len, n_side=N_CHANNELS,
                             device=device)
    named = build_named_conformal(args.conformal, args.norm_stats)
    calibrator = ConformalCalibrator.load(named)

    # ---------------- Runner by field introspection ----------------------
    fld = {f.name: f for f in dataclasses.fields(RunnerCls)}
    cand = {"detector_cfg": None, "csdi_cfg": csdi_cfg, "csdi_net": net,
            "calibrator": calibrator, "device": device,
            "n_csdi_samples": args.n_samples, "n_csdi_steps": args.n_steps,
            "n_workers": 8}
    if "detector_cfg" in fld:
        cand["detector_cfg"] = default_detector_cfg()
    kw = {k: v for k, v in cand.items() if k in fld and v is not None}
    req = [n for n, f in fld.items()
           if f.default is dataclasses.MISSING
           and f.default_factory is dataclasses.MISSING and n not in kw]
    log.info("Runner fields: %s | filling %s", sorted(fld), sorted(kw))
    if req:
        log.error("Runner requires fields with no mapping: %s -- add to "
                  "`cand` in scripts/fill_gaps_csdi.py", req)
        return 2
    runner = RunnerCls(**kw)
    runner.norm_stats = (means, stds, variables)   # patched runner reads this
    runner.cadence_minutes = 60                    # hourly cache

    # ---------------- Fill ----------------------------------------------
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    def _cov_lookup(station_id, times):
        # Match training preprocessing exactly: side NaNs (missing cube
        # hours) -> 0. One NaN otherwise poisons the whole forward pass.
        return np.nan_to_num(sampler.sample_station(station_id, times))

    result = runner.run(in_cache, out_cache,
                         covariate_lookup=_cov_lookup,
                         neighbor_index=neighbor_index)
    log.info("run() -> %s", result)

    # ---------------- Post-checks ----------------------------------------
    out = pl.read_parquet(out_cache)
    log.info("Output: %d rows, columns %s", len(out), out.columns)
    if {"imp_flag", "value_filled"}.issubset(out.columns):
        for flag in sorted(out["imp_flag"].unique().to_list()):
            sub = out.filter(pl.col("imp_flag") == flag)
            finite = sub["value_filled"].is_finite().mean()
            log.info("  imp_flag=%s  n=%d  finite value_filled=%.3f",
                     flag, len(sub), finite)
    if args.smoke and {"imp_flag", "value_filled"}.issubset(out.columns):
        c = out.filter(pl.col("imp_flag") == 3)
        c_fin = float(c["value_filled"].is_finite().mean()) if len(c) else 0.0
        log.info("SMOKE GATE: type-C rows=%d finite=%.3f", len(c), c_fin)
        if len(c) == 0 or c_fin < 0.9:
            log.error("SMOKE GATE FAILED: diffusion (type C) path did not "
                      "produce fills -- do not proceed to full run.")
            return 1
    sampler.close()
    log.info("FILL COMPLETE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
