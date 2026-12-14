#!/usr/bin/env python3
"""
recenter_compare.py  (Paper B review item 1, v2, 2026-11-30)

Every interval here is centered on the Paper A stacked analysis. The question
is which spread should scale it, judged on strata that are the same for every
method, so no method grades itself with its own spread.

Methods (90% unless noted; Q is the split-conformal quantile of calibration
scores, calibration before --calib-end, test after):
  own_scaled_diff        manuscript reference: CQR / diffusion spread, own center
  own_scaled_flow        manuscript reference: CQR / flow Euler-2 spread, own center
  stack_additive         |e| ; stack +/- Q                       (no sampler)
  stack_scaled_diff      |e| / s_diff ; stack +/- Q s_diff
  stack_partial_diff     |e| / (s_diff + m) ; m = median calibration s_diff
  stack_scaled_flow      |e| / s_flow
  stack_partial_flow     |e| / (s_flow + m)
  stack_partial_disagree |e| / (d + m) ; d = |LightGBM - U-Net|, the two Paper A
                         members' disagreement. A control that needs no
                         generative model at all.
  e = y - stack. The partial-scaling offset m is a fixed rule set before any
  test data are seen, so the conformal guarantee is unchanged.

Common strata (test period): station elevation band (Paper A bins), two-month
season, day (12-23 UTC) or night (00-11 UTC), and terciles of each of the three
difficulty signals (s_diff, s_flow, d), so every method is also judged on the
other methods' notion of a hard case.

Summary scores per method: coverage at 50/80/90/95, mean 90% width, mean 90%
interval score (Gneiting and Raftery 2007: width + (2/alpha) x miss distance;
lower is better, proper for central intervals), and the worst-stratum 90%
coverage.

Reuses the loaders and gates of recenter_intervals.py, which must sit beside it.
CPU only, under a minute per variable.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

from recenter_intervals import (EXPECT_STACK_RMSE, conformal_q, die, fit_stack,
                                load_members, md5, paper_a_table, point_scores,
                                spearman)

LEVELS = [0.5, 0.8, 0.9, 0.95]
ELEV_BANDS = [(0, 200, "elev 0-200 m"), (200, 350, "elev 200-350 m"),
              (350, 5000, "elev >=350 m")]
SEASONS = [((5, 6), "May-Jun"), ((7, 8), "Jul-Aug"), ((9, 10), "Sep-Oct"),
           ((11, 12), "Nov-Dec")]
# Table 2 sampling cost per analysis hour (s); 0 = nothing beyond the stack
COST = {"own_scaled_diff": 290, "own_scaled_flow": 18, "stack_additive": 0,
        "stack_scaled_diff": 290, "stack_partial_diff": 290,
        "stack_scaled_flow": 18, "stack_partial_flow": 18,
        "stack_partial_disagree": 0}
METHODS = list(COST)


def ens_table(pattern, inputs, tag):
    station, t_ns, X, obs, ne, nf = load_members(pattern, inputs)
    print(f"  {tag}: {X.shape[0]:,} station-hours x {ne} members from {nf} files")
    return pl.DataFrame({"station": station, "t_ns": t_ns, f"obs_{tag}": obs,
                         f"row_{tag}": np.arange(station.size)}), X


def interval_score(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variable", required=True,
                    choices=["air_temperature", "station_pressure"])
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--fit-year", type=int, default=2024)
    ap.add_argument("--member-dir", default="outputs/loo_members")
    ap.add_argument("--flow-prefix", default="flow_euler2_")
    ap.add_argument("--reports-dir", default="outputs/reports")
    ap.add_argument("--calib-end", default="2025-05-01")
    ap.add_argument("--outdir", default="results_partb/recenter_compare")
    ap.add_argument("--expect-rmse", type=float, default=None)
    ap.add_argument("--rmse-tol", type=float, default=0.003)
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()

    print("ARGV:", " ".join(sys.argv))
    here = Path(__file__).resolve().parent
    print("script md5:", md5(__file__), "| recenter_intervals.py md5:",
          md5(here / "recenter_intervals.py"))
    var = args.variable
    outdir = Path(args.outdir) / var
    outdir.mkdir(parents=True, exist_ok=True)
    calib_end_ns = int(np.datetime64(args.calib_end, "ns").astype(np.int64))
    inputs = []

    # ------------------------------------------------------------ stack + gate
    print(f"\n== Paper A stack for {var} (fit {args.fit_year}, apply {args.year}) ==")
    fit = paper_a_table(args.reports_dir, var, args.fit_year, inputs)
    tst = paper_a_table(args.reports_dir, var, args.year, inputs)
    model, alpha = fit_stack(fit)
    Xs = tst.select(["pred_lgbm", "pred_hrrr"]).to_numpy()
    stack = model.predict(Xs)
    rmse, _, _ = point_scores(stack, tst["y_true"].to_numpy())
    expect = args.expect_rmse if args.expect_rmse is not None else EXPECT_STACK_RMSE[var]
    if abs(rmse - expect) > args.rmse_tol:
        die(f"rebuilt stack RMSE {rmse:.4f} differs from reference {expect:.3f}")
    print(f"  GATE OK: stack RMSE {rmse:.4f} (reference {expect:.3f}), alpha {alpha:g}")
    st = pl.DataFrame({"station": tst["station_id"], "t_ns": tst["t_ns"],
                       "y_true": tst["y_true"], "stack": stack,
                       "disagree": np.abs(Xs[:, 0] - Xs[:, 1])})

    lp = Path(args.reports_dir) / f"preds_{var}_{args.year}-01-01_{args.year + 1}-01-01_lgbm.parquet"
    try:
        el = pl.read_parquet(lp, columns=["station_id", "elev_m"])
    except Exception as ex:
        die(f"cannot read elev_m from {lp.name}: {ex}")
    el = el.group_by("station_id").agg(pl.col("elev_m").first()).rename({"station_id": "station"})
    el = el.with_columns(pl.col("station").cast(pl.Utf8), pl.col("elev_m").cast(pl.Float64))

    # ---------------------------------------------------------- both ensembles
    print("\n== Ensembles ==")
    dk, Xd = ens_table(str(Path(args.member_dir) / f"{var}_{args.year}_members_rank*.parquet"),
                       inputs, "diff")
    fk, Xf = ens_table(str(Path(args.member_dir) / f"{args.flow_prefix}{var}_{args.year}_members_rank*.parquet"),
                       inputs, "flow")
    j = (dk.join(fk, on=["station", "t_ns"], how="inner")
           .join(st, on=["station", "t_ns"], how="inner")
           .join(el, on="station", how="left")
           .sort(["t_ns", "station"]))
    n = j.height
    print(f"  shared station-hours: {n:,} (diffusion {dk.height:,}, flow {fk.height:,})")
    if n < 0.9 * min(dk.height, fk.height):
        die("diffusion, flow, and stack records share too few station-hours")
    if j["elev_m"].null_count():
        die(f"{j['elev_m'].null_count()} rows without station elevation")
    y = j["obs_diff"].to_numpy()
    for col in ("obs_flow", "y_true"):
        dd = np.abs(j[col].to_numpy() - y)
        if (dd > 0.05).mean() > 0.01:
            die(f"{col} disagrees with the diffusion obs (time or cache mismatch)")
    Xd = Xd[j["row_diff"].to_numpy()]
    Xf = Xf[j["row_flow"].to_numpy()]
    sd, sf = Xd.std(axis=1, ddof=1), Xf.std(axis=1, ddof=1)
    c = j["stack"].to_numpy()
    d = j["disagree"].to_numpy()
    t_ns = j["t_ns"].to_numpy()
    cal = t_ns < calib_end_ns
    test = ~cal
    print(f"  calibration {int(cal.sum()):,}, test {int(test.sum()):,} (split at {args.calib_end})")

    e = np.abs(y - c)
    print(f"\n  which signal ranks the stack's error?  Spearman with |y - stack|:")
    print(f"    diffusion spread {spearman(sd, e):.3f} | flow spread {spearman(sf, e):.3f} "
          f"| member disagreement {spearman(d, e):.3f}")

    # ------------------------------------------------------------- intervals
    def bounds(m, L):
        a = 1.0 - L
        if m.startswith("own"):
            X, s = (Xd, sd) if m.endswith("diff") else (Xf, sf)
            lo = np.quantile(X, a / 2, axis=1)
            hi = np.quantile(X, 1 - a / 2, axis=1)
            sc = np.maximum(lo - y, y - hi) / s
            q = conformal_q(sc[cal], a)
            return lo - q * s, hi + q * s
        if m == "stack_additive":
            u = np.ones_like(c)
        else:
            raw = {"diff": sd, "flow": sf, "disagree": d}[m.split("_")[-1]]
            u = raw + (np.median(raw[cal]) if "_partial_" in m else 0.0)
            if (u <= 0).any():
                die(f"{m}: non-positive scale on {int((u <= 0).sum())} rows")
        q = conformal_q(e[cal] / u[cal], a)
        return c - q * u, c + q * u

    # ---------------------------------------------------------------- strata
    elev = j["elev_m"].to_numpy()
    month = (t_ns.astype("datetime64[ns]").astype("datetime64[M]").astype(int) % 12) + 1
    hour = (t_ns // 3_600_000_000_000) % 24
    strata = []
    for lo_e, hi_e, name in ELEV_BANDS:
        strata.append(("elevation", name, (elev >= lo_e) & (elev < hi_e)))
    for months, name in SEASONS:
        strata.append(("season", name, np.isin(month, months)))
    strata.append(("time of day", "day 12-23 UTC", hour >= 12))
    strata.append(("time of day", "night 00-11 UTC", hour < 12))
    for sig, arr in (("diffusion spread", sd), ("flow spread", sf), ("disagreement", d)):
        q1, q2 = np.quantile(arr[test], [1 / 3, 2 / 3])
        b = np.digitize(arr, [q1, q2])
        for k, nm in enumerate(["low", "mid", "high"]):
            strata.append((sig, f"{sig} {nm}", b == k))

    over, cells = [], []
    for m in METHODS:
        row = {"method": m, "sampler_s_per_hour": COST[m]}
        for L in LEVELS:
            lo, hi = bounds(m, L)
            cov = (y >= lo) & (y <= hi)
            row[f"cov{int(L * 100)}"] = float(cov[test].mean())
            if L == 0.9:
                w = (hi - lo)[test]
                row["width90"] = float(w.mean())
                row["width90_cv"] = float(w.std() / w.mean())
                row["interval_score90"] = float(interval_score(lo, hi, y, 0.1)[test].mean())
                worst = (None, 2.0)
                for fam, nm, msk in strata:
                    k = test & msk
                    cv = float(cov[k].mean()) if k.any() else float("nan")
                    cells.append({"method": m, "stratifier": fam, "stratum": nm,
                                  "n": int(k.sum()), "coverage90": cv,
                                  "width90": float((hi - lo)[k].mean()) if k.any() else float("nan")})
                    if k.sum() >= 200 and cv < worst[1]:
                        worst = (nm, cv)
                row["worst_stratum"], row["worst_cov90"] = worst
        over.append(row)
    ov = pl.DataFrame(over)
    cl = pl.DataFrame(cells)
    ov.write_csv(outdir / "methods.csv")
    cl.write_csv(outdir / "strata.csv")

    # ------------------------------------------------------------------ print
    print(f"\n== {var}: all intervals centered on the stack except own_* (test period) ==")
    print(f"  {'method':<24}{'s/hr':>6}{'cov50':>7}{'cov80':>7}{'cov90':>7}{'cov95':>7}"
          f"{'width90':>9}{'IS90':>8}{'worst cov90 (stratum)':>30}")
    for r in over:
        print(f"  {r['method']:<24}{r['sampler_s_per_hour']:>6}{r['cov50']:>7.3f}{r['cov80']:>7.3f}"
              f"{r['cov90']:>7.3f}{r['cov95']:>7.3f}{r['width90']:>9.3f}{r['interval_score90']:>8.3f}"
              f"   {r['worst_cov90']:.3f} ({r['worst_stratum']})")

    short = {"own_scaled_diff": "ownD", "own_scaled_flow": "ownF", "stack_additive": "add",
             "stack_scaled_diff": "sclD", "stack_partial_diff": "parD", "stack_scaled_flow": "sclF",
             "stack_partial_flow": "parF", "stack_partial_disagree": "parX"}
    print(f"\n  90% coverage by stratum   (ownD/ownF = manuscript, add = stack +/- constant,"
          f" scl = full scaling, par = partial; D diffusion, F flow, X member disagreement)")
    print(f"  {'stratum':<26}{'n':>6}" + "".join(f"{short[m]:>7}" for m in METHODS))
    for fam, nm, msk in strata:
        k = test & msk
        vals = cl.filter(pl.col("stratum") == nm).sort(
            pl.col("method").replace_strict({m: i for i, m in enumerate(METHODS)}))
        print(f"  {nm:<26}{int(k.sum()):>6}" + "".join(f"{v:>7.3f}" for v in vals["coverage90"]))

    eligible = [r for r in over if r["cov90"] >= 0.885 and r["method"].startswith("stack")]
    eligible.sort(key=lambda r: r["interval_score90"])
    print(f"\nSUMMARY {var}: stack-centered methods with overall cov90 >= 0.885, best interval score first")
    for r in eligible:
        print(f"  {r['method']:<24} IS90 {r['interval_score90']:.3f}  width {r['width90']:.3f}  "
              f"cov90 {r['cov90']:.3f}  worst stratum {r['worst_cov90']:.3f} ({r['worst_stratum']})  "
              f"sampler {r['sampler_s_per_hour']} s/hr")

    with open(outdir / "provenance.txt", "w") as f:
        f.write(f"argv {' '.join(sys.argv)}\nscript_md5 {md5(__file__)}\n")
        f.write(f"recenter_intervals_md5 {md5(here / 'recenter_intervals.py')}\n")
        f.write(f"stack_rmse {rmse:.6f} alpha {alpha} shared_rows {n}\n")
        for p in inputs:
            f.write(f"input {p} bytes {p.stat().st_size} md5 {md5(p)}\n")

    if args.figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        M = np.array([[cl.filter((pl.col("method") == m) & (pl.col("stratum") == nm))["coverage90"][0]
                       for m in METHODS] for _, nm, _ in strata])
        fig, ax = plt.subplots(figsize=(9, 7.5))
        im = ax.imshow(M - 0.9, cmap="RdBu", vmin=-0.12, vmax=0.12, aspect="auto")
        ax.set_xticks(range(len(METHODS)), [short[m] for m in METHODS])
        ax.set_yticks(range(len(strata)), [nm for _, nm, _ in strata])
        for i in range(M.shape[0]):
            for k in range(M.shape[1]):
                ax.text(k, i, f"{M[i, k]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, label="coverage minus nominal 0.90")
        ax.set_title(f"{var}: 90% coverage by stratum, test period")
        fig.tight_layout()
        fp = outdir / f"fig_strata_{var}.png"
        fig.savefig(fp, dpi=200)
        print(f"\n  figure: {fp}")
    print(f"\nDONE: results in {outdir}")


if __name__ == "__main__":
    main()
