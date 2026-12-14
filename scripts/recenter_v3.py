#!/usr/bin/env python3
"""
recenter_v3.py  (Paper B review item 1, v3 short list, 2026-11-30)

All intervals are centered on the Paper A stacked analysis. Three scales:
  stack_additive          |e| ; stack +/- Q                      (no sampler)
  stack_partial_diff      |e| / (s_diff + m) ; stack +/- Q (s_diff + m)
  stack_partial_disagree  |e| / (d + m) ; d = |LightGBM - U-Net| (no sampler)
  e = y - stack; m = median of the scale over the January-April calibration
  cases (a fixed rule set before any test data are seen).

Four calibration schemes for Q (90% and the other levels):
  global          all cases before --calib-end (as in v1 and v2)
  band            the same, separately within each Paper A elevation band
  trailing        for each test hour h, all cases in [h - window, h)
  band_trailing   trailing, separately within each elevation band
  The trailing schemes use only earlier hours, as an operational system would.
  A window with fewer than --min-window cases falls back to the global Q for
  that case; fallbacks are counted and printed.

Judged on the test period (from --calib-end) by coverage at 50/80/90/95, mean
90% width, mean 90% interval score (Gneiting and Raftery 2007), and 90% coverage
in common strata: elevation band, two-month season, day or night, terciles of
the diffusion spread and of the member disagreement. Interval-score confidence
intervals come from a block bootstrap over --block-days blocks of test days.

PRE-STATED DECISION RULE (fixed before the run; the script applies it):
  1. Eligible: overall cov90 in [0.88, 0.93] and worst-stratum cov90 >= 0.85.
  2. Pick the eligible combination with the lowest IS90.
  3. If that pick needs the diffusion sampler, keep it only if its IS90 beats
     the best eligible sampler-free combination with a bootstrap 95% CI that
     excludes zero; otherwise take the sampler-free one.
  4. If nothing is eligible, report the combination with the highest
     worst-stratum coverage among those within 5% of the best IS90, and say
     that no combination met the rule.

Reuses recenter_intervals.py (must sit beside this file). CPU only.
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
ELEV_EDGES = [200.0, 350.0]
BAND_NAMES = ["elev 0-200 m", "elev 200-350 m", "elev >=350 m"]
SEASONS = [((5, 6), "May-Jun"), ((7, 8), "Jul-Aug"), ((9, 10), "Sep-Oct"),
           ((11, 12), "Nov-Dec")]
METHODS = ["stack_additive", "stack_partial_diff", "stack_partial_disagree"]
SCHEMES = ["global", "band", "trailing", "band_trailing"]
NEEDS_SAMPLER = {"stack_additive": False, "stack_partial_diff": True,
                 "stack_partial_disagree": False}
SHORT = {"stack_additive": "add", "stack_partial_diff": "parD",
         "stack_partial_disagree": "parX"}
NS_HOUR = 3_600_000_000_000
NS_DAY = 24 * NS_HOUR


def interval_score(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def q_array(score, t, band, cal, test, alpha, scheme, window_ns, min_window, q_global):
    """Q for every test row under one calibration scheme (NaN elsewhere)."""
    Q = np.full(score.size, np.nan)
    fallbacks = 0
    if scheme == "global":
        Q[test] = q_global
        return Q, 0
    if scheme == "band":
        for b in range(len(BAND_NAMES)):
            kc, kt = cal & (band == b), test & (band == b)
            if not kt.any():
                continue
            if kc.sum() < min_window:
                Q[kt] = q_global
                fallbacks += int(kt.sum())
            else:
                Q[kt] = conformal_q(score[kc], alpha)
        return Q, fallbacks
    groups = [np.ones(score.size, bool)] if scheme == "trailing" else \
             [band == b for b in range(len(BAND_NAMES))]
    for g in groups:
        idx = np.where(g)[0]
        if idx.size == 0:
            continue
        tg, sg = t[idx], score[idx]          # t is sorted, so tg is sorted
        tst_idx = idx[test[idx]]
        for h in np.unique(t[tst_idx]):
            lo = np.searchsorted(tg, h - window_ns, side="left")
            hi = np.searchsorted(tg, h, side="left")
            rows = tst_idx[t[tst_idx] == h]
            if hi - lo < min_window:
                Q[rows] = q_global
                fallbacks += rows.size
            else:
                Q[rows] = conformal_q(sg[lo:hi], alpha)
    return Q, fallbacks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variable", required=True,
                    choices=["air_temperature", "station_pressure"])
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--fit-year", type=int, default=2024)
    ap.add_argument("--member-dir", default="outputs/loo_members")
    ap.add_argument("--reports-dir", default="outputs/reports")
    ap.add_argument("--calib-end", default="2025-05-01")
    ap.add_argument("--window-days", type=int, default=90)
    ap.add_argument("--min-window", type=int, default=100)
    ap.add_argument("--block-days", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--outdir", default="results_partb/recenter_v3")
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
    model, alpha_r = fit_stack(fit)
    Xs = tst.select(["pred_lgbm", "pred_hrrr"]).to_numpy()
    stack = model.predict(Xs)
    rmse, _, _ = point_scores(stack, tst["y_true"].to_numpy())
    expect = args.expect_rmse if args.expect_rmse is not None else EXPECT_STACK_RMSE[var]
    if abs(rmse - expect) > args.rmse_tol:
        die(f"rebuilt stack RMSE {rmse:.4f} differs from reference {expect:.3f}")
    print(f"  GATE OK: stack RMSE {rmse:.4f} (reference {expect:.3f}), alpha {alpha_r:g}")
    st = pl.DataFrame({"station": tst["station_id"], "t_ns": tst["t_ns"],
                       "y_true": tst["y_true"], "stack": stack,
                       "disagree": np.abs(Xs[:, 0] - Xs[:, 1])})
    lp = Path(args.reports_dir) / f"preds_{var}_{args.year}-01-01_{args.year + 1}-01-01_lgbm.parquet"
    el = (pl.read_parquet(lp, columns=["station_id", "elev_m"])
            .group_by("station_id").agg(pl.col("elev_m").first())
            .rename({"station_id": "station"})
            .with_columns(pl.col("station").cast(pl.Utf8), pl.col("elev_m").cast(pl.Float64)))

    # ---------------------------------------------------------- diffusion members
    print("\n== Diffusion ensemble ==")
    station, t_ns, X, obs, ne, nf = load_members(
        str(Path(args.member_dir) / f"{var}_{args.year}_members_rank*.parquet"), inputs)
    k = pl.DataFrame({"station": station, "t_ns": t_ns, "obs": obs, "row": np.arange(station.size)})
    j = (k.join(st, on=["station", "t_ns"], how="inner")
          .join(el, on="station", how="left")
          .sort(["t_ns", "station"]))
    if j.height < 0.9 * station.size:
        die(f"only {j.height:,} of {station.size:,} member station-hours join the stack")
    if j["elev_m"].null_count():
        die("rows without station elevation")
    y = j["obs"].to_numpy()
    if (np.abs(j["y_true"].to_numpy() - y) > 0.05).mean() > 0.01:
        die("member obs and Paper A y_true disagree (time or cache mismatch)")
    sd = X[j["row"].to_numpy()].std(axis=1, ddof=1)
    c = j["stack"].to_numpy()
    d = j["disagree"].to_numpy()
    t = j["t_ns"].to_numpy()
    elev = j["elev_m"].to_numpy()
    band = np.digitize(elev, ELEV_EDGES)
    cal = t < calib_end_ns
    test = ~cal
    n = y.size
    print(f"  {n:,} station-hours, calibration {int(cal.sum()):,}, test {int(test.sum()):,}; "
          f"test cases by band: " + ", ".join(f"{BAND_NAMES[b]} {int((test & (band == b)).sum()):,}"
                                               for b in range(3)))
    e = np.abs(y - c)
    print(f"  Spearman with |y - stack|: diffusion spread {spearman(sd, e):.3f}, "
          f"member disagreement {spearman(d, e):.3f}")

    scale = {"stack_additive": np.ones(n),
             "stack_partial_diff": sd + np.median(sd[cal]),
             "stack_partial_disagree": d + np.median(d[cal])}
    for m, u in scale.items():
        if (u <= 0).any():
            die(f"{m}: non-positive scale")

    # ---------------------------------------------------------------- strata
    month = (t.astype("datetime64[ns]").astype("datetime64[M]").astype(int) % 12) + 1
    hour = (t // NS_HOUR) % 24
    strata = [("elevation", BAND_NAMES[b], band == b) for b in range(3)]
    strata += [("season", nm, np.isin(month, mo)) for mo, nm in SEASONS]
    strata += [("time of day", "day 12-23 UTC", hour >= 12),
               ("time of day", "night 00-11 UTC", hour < 12)]
    for sig, arr in (("diffusion spread", sd), ("disagreement", d)):
        q1, q2 = np.quantile(arr[test], [1 / 3, 2 / 3])
        b3 = np.digitize(arr, [q1, q2])
        strata += [(sig, f"{sig} {nm}", b3 == i) for i, nm in enumerate(["low", "mid", "high"])]

    # ------------------------------------------------------------ evaluation
    window_ns = args.window_days * NS_DAY
    combos, cells, is_case = [], [], {}
    for m in METHODS:
        u = scale[m]
        score = e / u
        for sch in SCHEMES:
            row = {"method": m, "scheme": sch, "sampler": NEEDS_SAMPLER[m]}
            fb_total = 0
            for L in LEVELS:
                a = 1.0 - L
                qg = conformal_q(score[cal], a)
                Q, fb = q_array(score, t, band, cal, test, a, sch, window_ns, args.min_window, qg)
                fb_total += fb
                lo, hi = c - Q * u, c + Q * u
                cov = (y >= lo) & (y <= hi)
                row[f"cov{int(L * 100)}"] = float(cov[test].mean())
                if L == 0.9:
                    w = (hi - lo)[test]
                    row["width90"] = float(w.mean())
                    row["width90_cv"] = float(w.std() / w.mean())
                    isc = interval_score(lo, hi, y, 0.1)
                    is_case[(m, sch)] = isc[test]
                    row["is90"] = float(isc[test].mean())
                    worst = (None, 2.0)
                    for fam, nm, msk in strata:
                        kk = test & msk
                        cv = float(cov[kk].mean()) if kk.any() else float("nan")
                        cells.append({"method": m, "scheme": sch, "stratifier": fam, "stratum": nm,
                                      "n": int(kk.sum()), "coverage90": cv,
                                      "width90": float((hi - lo)[kk].mean()) if kk.any() else float("nan")})
                        if kk.sum() >= 200 and cv < worst[1]:
                            worst = (nm, cv)
                    row["worst_stratum"], row["worst_cov90"] = worst
            row["fallback_rows"] = fb_total
            combos.append(row)

    # ----------------------------------------------------- block bootstrap
    tt = t[test]
    blocks = ((tt - tt.min()) // (args.block_days * NS_DAY)).astype(int)
    nb = blocks.max() + 1
    cnt = np.bincount(blocks, minlength=nb).astype(float)
    rng = np.random.default_rng(args.seed)
    W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=args.n_boot).astype(float)
    den = W @ cnt
    bsum = {key: np.bincount(blocks, weights=v, minlength=nb) for key, v in is_case.items()}

    def ci_mean(key):
        b = (W @ bsum[key]) / den
        return np.percentile(b, [2.5, 97.5])

    def ci_diff(ka, kb):
        b = (W @ (bsum[ka] - bsum[kb])) / den
        return np.percentile(b, [2.5, 97.5])

    for r in combos:
        key = (r["method"], r["scheme"])
        r["is90_lo"], r["is90_hi"] = ci_mean(key)
        if r["method"] != "stack_additive":
            r["d_vs_add_lo"], r["d_vs_add_hi"] = ci_diff(key, ("stack_additive", r["scheme"]))
        else:
            r["d_vs_add_lo"] = r["d_vs_add_hi"] = float("nan")
        if r["scheme"] != "global":
            r["d_vs_global_lo"], r["d_vs_global_hi"] = ci_diff(key, (r["method"], "global"))
        else:
            r["d_vs_global_lo"] = r["d_vs_global_hi"] = float("nan")

    ov = pl.DataFrame(combos)
    cl = pl.DataFrame(cells)
    ov.write_csv(outdir / "combos.csv")
    cl.write_csv(outdir / "strata.csv")

    # ------------------------------------------------------------------ print
    print(f"\n== {var}: test period, all intervals centered on the stack ==")
    print(f"  {'method':<24}{'scheme':<15}{'cov50':>7}{'cov80':>7}{'cov90':>7}{'cov95':>7}"
          f"{'width90':>9}{'IS90':>8}{'IS90 95% CI':>18}{'worst cov90 (stratum)':>34}")
    for r in combos:
        print(f"  {r['method']:<24}{r['scheme']:<15}{r['cov50']:>7.3f}{r['cov80']:>7.3f}{r['cov90']:>7.3f}"
              f"{r['cov95']:>7.3f}{r['width90']:>9.3f}{r['is90']:>8.3f}"
              f"   [{r['is90_lo']:.3f}, {r['is90_hi']:.3f}]   {r['worst_cov90']:.3f} ({r['worst_stratum']})"
              + (f"  fallback rows {r['fallback_rows']}" if r["fallback_rows"] else ""))

    print(f"\n  IS90 differences, {args.block_days}-day block bootstrap 95% CI (negative = first is better)")
    for r in combos:
        parts = []
        if r["method"] != "stack_additive":
            parts.append(f"vs additive same scheme [{r['d_vs_add_lo']:+.3f}, {r['d_vs_add_hi']:+.3f}]")
        if r["scheme"] != "global":
            parts.append(f"vs same method global [{r['d_vs_global_lo']:+.3f}, {r['d_vs_global_hi']:+.3f}]")
        if parts:
            print(f"  {SHORT[r['method']]:<5}{r['scheme']:<15}" + "   ".join(parts))

    cols = [(m, s) for m in METHODS for s in SCHEMES]
    lab = {s: {"global": "G", "band": "B", "trailing": "T", "band_trailing": "BT"}[s] for s in SCHEMES}
    print(f"\n  90% coverage by stratum (add/parD/parX x G global, B band, T trailing, BT band+trailing)")
    print(f"  {'stratum':<26}{'n':>6}" + "".join(f"{SHORT[m] + '-' + lab[s]:>9}" for m, s in cols))
    for fam, nm, msk in strata:
        kk = test & msk
        sub = cl.filter(pl.col("stratum") == nm)
        vals = [sub.filter((pl.col("method") == m) & (pl.col("scheme") == s))["coverage90"][0] for m, s in cols]
        print(f"  {nm:<26}{int(kk.sum()):>6}" + "".join(f"{v:>9.3f}" for v in vals))

    # -------------------------------------------------------- decision rule
    print(f"\nPRE-STATED RULE ({var})")
    elig = [r for r in combos if 0.88 <= r["cov90"] <= 0.93 and r["worst_cov90"] >= 0.85]
    if elig:
        elig.sort(key=lambda r: r["is90"])
        best = elig[0]
        print(f"  eligible: " + ", ".join(f"{SHORT[r['method']]}-{r['scheme']} ({r['is90']:.3f})" for r in elig))
        pick = best
        if best["sampler"]:
            free = [r for r in elig if not r["sampler"]]
            if free:
                lo_, hi_ = ci_diff((best["method"], best["scheme"]), (free[0]["method"], free[0]["scheme"]))
                print(f"  {SHORT[best['method']]}-{best['scheme']} minus best sampler-free "
                      f"{SHORT[free[0]['method']]}-{free[0]['scheme']}: 95% CI [{lo_:+.3f}, {hi_:+.3f}]")
                if hi_ >= 0:
                    pick = free[0]
                    print("  sampler advantage not resolved by the bootstrap; rule takes the sampler-free option")
                else:
                    print("  sampler advantage resolved; rule keeps the diffusion spread")
        print(f"  PICK: {pick['method']} with {pick['scheme']} calibration | IS90 {pick['is90']:.3f} "
              f"[{pick['is90_lo']:.3f}, {pick['is90_hi']:.3f}] | width {pick['width90']:.3f} | "
              f"cov90 {pick['cov90']:.3f} | worst {pick['worst_cov90']:.3f} ({pick['worst_stratum']})")
    else:
        bmin = min(r["is90"] for r in combos)
        near = [r for r in combos if r["is90"] <= 1.05 * bmin]
        pick = max(near, key=lambda r: r["worst_cov90"])
        print("  NO COMBINATION MET THE RULE (cov90 in [0.88, 0.93] and worst stratum >= 0.85).")
        print(f"  Highest worst-stratum coverage within 5% of the best IS90: {pick['method']} with "
              f"{pick['scheme']} | IS90 {pick['is90']:.3f} | cov90 {pick['cov90']:.3f} | "
              f"worst {pick['worst_cov90']:.3f} ({pick['worst_stratum']})")

    with open(outdir / "provenance.txt", "w") as f:
        f.write(f"argv {' '.join(sys.argv)}\nscript_md5 {md5(__file__)}\n")
        f.write(f"recenter_intervals_md5 {md5(here / 'recenter_intervals.py')}\n")
        f.write(f"stack_rmse {rmse:.6f} alpha {alpha_r} rows {n} blocks {nb} n_boot {args.n_boot} "
                f"seed {args.seed}\n")
        for p in inputs:
            f.write(f"input {p} bytes {p.stat().st_size} md5 {md5(p)}\n")

    if args.figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        M = np.array([[cl.filter((pl.col("method") == m) & (pl.col("scheme") == s)
                                 & (pl.col("stratum") == nm))["coverage90"][0] for m, s in cols]
                      for _, nm, _ in strata])
        fig, ax = plt.subplots(figsize=(11, 6.5))
        im = ax.imshow(M - 0.9, cmap="RdBu", vmin=-0.12, vmax=0.12, aspect="auto")
        ax.set_xticks(range(len(cols)), [f"{SHORT[m]}\n{lab[s]}" for m, s in cols])
        ax.set_yticks(range(len(strata)), [nm for _, nm, _ in strata])
        for i in range(M.shape[0]):
            for kx in range(M.shape[1]):
                ax.text(kx, i, f"{M[i, kx]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, label="coverage minus nominal 0.90")
        ax.set_title(f"{var}: 90% coverage by stratum and calibration scheme, test period")
        fig.tight_layout()
        fp = outdir / f"fig_v3_strata_{var}.png"
        fig.savefig(fp, dpi=200)
        print(f"\n  figure: {fp}")
    print(f"\nDONE: results in {outdir}")


if __name__ == "__main__":
    main()
