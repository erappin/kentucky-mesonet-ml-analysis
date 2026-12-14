#!/usr/bin/env python3
"""check_mn_run.py: read-only checks on the rule MN solar run (1 Dec 2026). Run from the repo root:

    python scripts/check_mn_run.py 2>&1 | tee outputs/logs/check_mn_run_$(date -u +%Y%m%dT%H%M%SZ).log

1. shift      The GOES-16-era satellite score moved (bias-free RMSE 31.93 -> 31.97) although the fix
              left every GOES-16 hour of the cube byte-identical. Compares the two satellite-arm dumps
              (bug run, rule MN run) station-hour by station-hour on the GOES-16 era, and prints the
              evaluator lines that touch GOES normalization, so the cause can be named.
2. cube       What a valid optical depth means on each side of the handoff: by month, the share of
              cells retrieved as clear (COD 0), retrieved as cloudy (COD > 0), cloudy in the cloud
              mask but not retrieved; plus the night pile-up near COD 16.
3. bias       Where the satellite arm's added positive bias sits: by month and UTC band, both arms.

Writes CSVs under results_partb/mn_check/. Changes nothing else.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

NS_PER_YEAR = 365.25 * 86400e9
HANDOFF = pd.Timestamp("2025-04-04T15:00", tz="UTC")
OUT = Path("results_partb/mn_check")


def die(msg):
    print(f"STOP: {msg}")
    sys.exit(1)


def to_ns(series, name):
    """Stored integers of a datetime column, rescaled to ns by magnitude (us/ns label trap)."""
    raw = series.to_physical().cast(pl.Int64).to_numpy()
    mag = float(np.median(np.abs(raw)))
    for thresh, scale in ((1e17, 1), (1e14, 1_000), (1e11, 1_000_000), (1e8, 1_000_000_000)):
        if mag > thresh:
            out = raw.astype(np.int64) * scale
            break
    else:
        die(f"{name}: cannot infer the time unit")
    yrs = 1970.0 + out / NS_PER_YEAR
    if yrs.min() < 2000 or yrs.max() > 2100:
        die(f"{name}: times fall outside 2000-2100")
    return out


def load(path, tag):
    d = pl.read_parquet(path, columns=["station_id", "time", "y_true", "y_pred"])
    return (pl.DataFrame({"station_id": d["station_id"].cast(pl.Utf8), "t_ns": to_ns(d["time"], path.name),
                          "y_true": d["y_true"].cast(pl.Float64), tag: d["y_pred"].cast(pl.Float64)})
            .unique(subset=["station_id", "t_ns"], keep="last"))


def bf_rmse(df, col):
    """Per-station bias-free RMSE (Table 5 convention)."""
    e = df.with_columns((pl.col(col) - pl.col("y_true")).alias("e"))
    e = e.with_columns((pl.col("e") - pl.col("e").mean().over("station_id")).alias("e0"))
    return float(np.sqrt(e["e0"].pow(2).mean()))


def cmd_shift(a):
    rep = Path(a.reports)
    f_old = rep / "preds_solar_radiation_2025-01-01_2026-01-01_goes_dqfbug.parquet"
    f_new = rep / "preds_solar_radiation_2025-01-01_2026-01-01_goes.parquet"
    f_base = rep / "preds_solar_radiation_2025-01-01_2026-01-01_goesbase.parquet"
    for f in (f_old, f_new, f_base):
        if not f.exists():
            die(f"missing {f}")
    j = (load(f_old, "old").join(load(f_new, "new").drop("y_true"), on=["station_id", "t_ns"], how="inner")
         .join(load(f_base, "base").drop("y_true"), on=["station_id", "t_ns"], how="inner"))
    h = int(HANDOFF.value)
    j = j.with_columns([(pl.col("new") - pl.col("old")).alias("d"),
                        pl.from_epoch(pl.col("t_ns"), time_unit="ns").dt.strftime("%Y-%m").alias("month"),
                        (pl.from_epoch(pl.col("t_ns"), time_unit="ns").dt.hour()).alias("hour"),
                        (pl.col("t_ns") < h).alias("g16")])
    j = j.filter(pl.all_horizontal(pl.col(["y_true", "old", "new", "base"]).is_finite()))
    print(f"joined station-hours: {j.height:,} (GOES-16 era {j['g16'].sum():,})")
    rows = []
    for name, sub in (("GOES-16 era", j.filter(pl.col("g16"))), ("GOES-19 era", j.filter(~pl.col("g16")))):
        d = sub["d"].to_numpy()
        same = float(np.mean(np.abs(d) < 1e-6))
        day = sub.filter(pl.col("y_true") > 1)["d"].to_numpy()
        night = sub.filter(pl.col("y_true") <= 1)["d"].to_numpy()
        r = {"era": name, "n": sub.height, "share_identical": same, "mean_diff": float(d.mean()),
             "sd_diff": float(d.std()), "p99_absdiff": float(np.percentile(np.abs(d), 99)),
             "max_absdiff": float(np.abs(d).max()),
             "mean_diff_day": float(day.mean()) if day.size else np.nan,
             "mean_diff_night": float(night.mean()) if night.size else np.nan,
             "bf_old": bf_rmse(sub, "old"), "bf_new": bf_rmse(sub, "new"), "bf_base": bf_rmse(sub, "base")}
        rows.append(r)
        print(f"\n{name}: n {r['n']:,}  identical {100 * same:.2f}%  mean diff {r['mean_diff']:+.3f}  "
              f"sd {r['sd_diff']:.3f}  p99 |diff| {r['p99_absdiff']:.3f}  max {r['max_absdiff']:.2f} W m-2")
        print(f"  daytime mean diff {r['mean_diff_day']:+.3f}, night {r['mean_diff_night']:+.3f}; "
              f"bias-free RMSE bug run {r['bf_old']:.4f}, MN run {r['bf_new']:.4f}, base {r['bf_base']:.4f}")
    g16 = j.filter(pl.col("g16"))
    bym = (g16.group_by("month").agg([pl.len().alias("n"), pl.col("d").mean().alias("mean_diff"),
                                      (pl.col("d").abs() < 1e-6).mean().alias("share_identical"),
                                      pl.col("d").abs().quantile(0.99).alias("p99_absdiff")])
           .sort("month"))
    print("\nGOES-16 era by month:")
    print(bym.to_pandas().to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    byh = (g16.group_by("hour").agg([pl.col("d").mean().alias("mean_diff"),
                                     pl.col("d").abs().mean().alias("mean_absdiff")]).sort("hour"))
    print("\nGOES-16 era by UTC hour (mean diff, mean |diff|):")
    print("  " + "  ".join(f"{int(r[0]):02d}:{r[1]:+.2f}/{r[2]:.2f}" for r in byh.iter_rows()))
    r16 = rows[0]
    if r16["share_identical"] > 0.999:
        verdict = ("identical predictions: the Table 5 change comes from the stratum, not the model "
                   "(compare the n of the two bootstrap CSVs below)")
    elif abs(r16["mean_diff"]) < 0.1 * r16["sd_diff"] and r16["p99_absdiff"] < 2.0:
        verdict = ("small zero-mean scatter: consistent with run-to-run GPU nondeterminism; the GOES-16 "
                   "inputs did not change")
    else:
        verdict = ("systematic change: the GOES-16-era predictions depend on something the fix changed, "
                   "most likely normalization statistics computed over the whole cube (see the "
                   "evaluator lines below)")
    print(f"\nREAD: {verdict}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "g16_era_shift.csv", index=False)
    bym.write_csv(OUT / "g16_era_shift_by_month.csv")

    for tag in ("_dqfbug", ""):
        p = Path(f"results_partb/open_items/table5_fullprec_bootstrap{tag}.csv")
        if p.exists():
            t = pd.read_csv(p)
            row = t[t["stratum"] == "GOES-16 era"]
            if len(row):
                r = row.iloc[0]
                print(f"bootstrap csv{tag or ' (MN)'}: GOES-16 era n {int(r['n'])}, sat {r['bf_goes']:.4f}, "
                      f"delta {r['delta_pct']:.3f}%")

    print("\n== evaluator lines touching GOES inputs and their scaling ==")
    pat = re.compile(r"(goes|cod|swdn|proxy|valid)", re.I)
    scal = re.compile(r"(mean|std|norm|scale|clip|fill|nan|stat|mu\b|sigma|/ ?\d)", re.I)
    for f in ("scripts/evaluate_leave_station_out.py", "scripts/patch_eval_loo_goes.py"):
        p = Path(f)
        if not p.exists():
            print(f"  ({f} not found)")
            continue
        hits = [(i, s.rstrip()) for i, s in enumerate(p.read_text().splitlines(), 1)
                if pat.search(s) and scal.search(s)]
        print(f"  {f}: {len(hits)} lines")
        for i, s in hits[:40]:
            print(f"    {i:5d}: {s[:150]}")


def cmd_cube(a):
    import zarr
    root = zarr.open(a.zarr, mode="r")
    times = pd.to_datetime(np.asarray(root["time"]), utc=True)
    if times.year.min() < 2000 or times.year.max() > 2100:
        die("zarr time axis does not decode to 2000-2100")
    for n in ("cod", "cod_valid", "cloud_mask", "cloud_mask_valid"):
        if n not in root:
            die(f"array {n} missing from the cube")
    day_idx = np.where((times.hour >= 15) & (times.hour <= 21) & ((times.dayofyear - 1) % 3 == 0))[0]
    night_idx = np.where((times.hour >= 3) & (times.hour <= 9) & ((times.dayofyear - 1) % 3 == 0))[0]
    rows = []
    for kind, idx in (("day 15-21 UTC", day_idx), ("night 03-09 UTC", night_idx)):
        acc = {}
        for i in idx:
            m = times[i].strftime("%Y-%m")
            cod = np.asarray(root["cod"][i], dtype=np.float64)
            cv = np.asarray(root["cod_valid"][i]) > 0
            cm = np.asarray(root["cloud_mask"][i], dtype=np.float64)
            cmv = np.asarray(root["cloud_mask_valid"][i]) > 0
            ok = cv & np.isfinite(cod)
            cloudy = cmv & (cm >= 0.5)
            clear = cmv & (cm < 0.5)
            s = acc.setdefault(m, np.zeros(8))
            s += [cod.size, ok.sum(), (ok & (cod == 0)).sum(), (ok & (cod > 0)).sum(),
                  cloudy.sum(), (cloudy & ~ok).sum(), (clear & ok).sum(),
                  (ok & (cod >= 15.9) & (cod <= 16.1)).sum()]
        for m, s in sorted(acc.items()):
            rows.append({"window": kind, "month": m, "pct_valid": 100 * s[1] / s[0],
                         "pct_valid_cod0": 100 * s[2] / s[0], "pct_valid_codpos": 100 * s[3] / s[0],
                         "pct_cloudy": 100 * s[4] / s[0],
                         "pct_cloudy_not_retrieved": 100 * s[5] / max(s[4], 1),
                         "pct_clear_with_valid_cod": 100 * s[6] / s[0],
                         "pct_valid_at_16": 100 * s[7] / max(s[1], 1)})
    t = pd.DataFrame(rows)
    for kind in t["window"].unique():
        print(f"\n== {kind}, every 3rd day: % of all cells (last three: % of cloudy cells, % of all, % of valid) ==")
        print(t[t["window"] == kind].drop(columns="window").to_string(index=False, float_format=lambda v: f"{v:7.2f}"))
    print("\nREAD: pct_clear_with_valid_cod near 0 before the handoff and large after it means GOES-19 reports clear "
          "pixels as valid COD 0 where GOES-16 left them unretrieved, so the satellite arm sees a validity "
          "channel it never saw in training. pct_valid_at_16 at night shows the night retrieval's ceiling.")
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "cube_validity_by_month.csv", index=False)


def cmd_bias(a):
    rep = Path(a.reports)
    j = (load(rep / "preds_solar_radiation_2025-01-01_2026-01-01_goesbase.parquet", "base")
         .join(load(rep / "preds_solar_radiation_2025-01-01_2026-01-01_goes.parquet", "sat").drop("y_true"),
               on=["station_id", "t_ns"], how="inner"))
    j = j.filter(pl.all_horizontal(pl.col(["y_true", "base", "sat"]).is_finite()))
    hr = pl.from_epoch(pl.col("t_ns"), time_unit="ns").dt.hour()
    j = j.with_columns([pl.from_epoch(pl.col("t_ns"), time_unit="ns").dt.strftime("%Y-%m").alias("month"),
                        pl.when(hr < 12).then(pl.lit("00-12"))
                          .when(hr < 15).then(pl.lit("12-15"))
                          .when(hr < 18).then(pl.lit("15-18"))
                          .when(hr < 21).then(pl.lit("18-21")).otherwise(pl.lit("21-24")).alias("utc")])
    t = (j.group_by(["month", "utc"])
          .agg([pl.len().alias("n"), (pl.col("base") - pl.col("y_true")).mean().alias("bias_base"),
                (pl.col("sat") - pl.col("y_true")).mean().alias("bias_sat")])
          .with_columns((pl.col("bias_sat") - pl.col("bias_base")).alias("added")).sort(["month", "utc"]))
    wide = t.to_pandas().pivot(index="month", columns="utc", values="added")
    print("\n== bias the satellite channels add (satellite minus baseline mean bias, W m-2), by month and UTC band ==")
    print(wide.to_string(float_format=lambda v: f"{v:6.2f}"))
    OUT.mkdir(parents=True, exist_ok=True)
    t.write_csv(OUT / "added_bias_by_month_utc.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="*", default=["shift", "cube", "bias"])
    ap.add_argument("--reports", default="outputs/reports")
    ap.add_argument("--zarr", default="data/cache/covariate_goes.zarr")
    a = ap.parse_args()
    print(f"ARGV: {' '.join(sys.argv)}")
    for s in a.steps:
        print(f"\n{'=' * 20} {s} {'=' * 20}")
        {"shift": cmd_shift, "cube": cmd_cube, "bias": cmd_bias}[s](a)
    print(f"\ndone: CSVs in {OUT}/")


if __name__ == "__main__":
    main()
