#!/usr/bin/env python3
"""
recenter_intervals.py  (Paper B review item 1, 2026-11-30)

Question
--------
The calibrated intervals in Paper B sit around the generative member's own
ensemble mean (inverse-distance prior + sampled residual). Users receive the
Paper A stacked analysis, which is more accurate. Does the ensemble spread
still rank the error of the stacked analysis, so that a spread-scaled conformal
interval can be centered on the product itself?

Nothing is resampled. Every input already exists on typhoon-prod01:

  members  outputs/loo_members/<prefix><var>_<year>_members_rank*.parquet
           long format: station, valid_time, member, value, obs (idw unused)
           prefix ""             -> diffusion (Heun-16)
           prefix "flow_euler2_" -> flow matching, two Euler steps
  Paper A  outputs/reports/preds_<var>_<Y>-01-01_<Y+1>-01-01_<tag>.parquet
           tag lgbm (LightGBM) and hrrr (HRRR-covariate U-Net)
           columns: station_id, time, y_true, y_pred
           The U-Net time column has held ns-magnitude integers under a us
           label, so every time column is unit-sniffed from its magnitude and
           gated to 2000-2100.

Stack: the two-member ridge is refit exactly as ridge_stacker.py does it (fit
on the fit-year leave-station-out predictions, alpha chosen by leave-station-out
GroupKFold, refit on all fit-year rows, applied to the test year). HARD GATE:
the rebuilt test-year raw RMSE must match the Paper A value.

Stage R  reproduces the manuscript's Table 1/2 numbers from the full member
         record (warn only). A mismatch means this script and
         eval_distributions.py disagree on a definition, which is worth
         knowing before any new number goes into the paper.
Stage C  compares interval methods on the station-hours both sources share:
  own_raw        ensemble quantile interval, no calibration
  own_additive   CQR: score max(qlo - y, y - qhi); interval widened by Q
  own_scaled     score max(qlo - y, y - qhi) / s; interval widened by Q*s
                 (the manuscript's "scaled" variant)
  stack_additive score |y - stack|; interval stack +/- Q (constant width)
  stack_scaled   score |y - stack| / s; interval stack +/- Q*s
  s = ensemble standard deviation (ddof=1), per station-hour.
  Calibration: valid_time < --calib-end. Test: valid_time >= --calib-end.
  Q is the split-conformal quantile ceil((n+1)(1-alpha))/n of the calibration
  scores.

Outputs (results_partb/recenter/<var>_<label>/):
  stageR_reproduction.csv, stageC_points.csv, stageC_intervals.csv,
  stageC_terciles.csv, stageC_deciles.csv, DEFINITIONS.txt, provenance.txt,
  fig_recenter_<var>_<label>.png (with --figures)

CPU only, reads a few parquets, finishes in well under a minute.
"""

import argparse
import glob
import hashlib
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

try:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
except ImportError as ex:
    sys.exit(f"FATAL: scikit-learn missing ({ex}). Activate mesonet-interp.")

ALPHAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]  # same grid as ridge_stacker.py
NS_PER_YEAR = 365.2425 * 86400 * 1e9
METHODS = ["own_raw", "own_additive", "own_scaled", "stack_additive", "stack_scaled"]

# Paper A two-member stack, 2025 test-year raw RMSE (HANDOFF v21 table; the
# 2026-11-17 rerun matched every raw value).
EXPECT_STACK_RMSE = {"air_temperature": 0.753, "station_pressure": 0.780}
# Paper A fitted ridge weights (lgbm, U-Net) from VARCONF. Soft check only.
EXPECT_WEIGHTS = {"air_temperature": (0.631, 0.355),
                  "station_pressure": (0.254, 0.749)}

# Manuscript values for the Stage R reproduction check (Tables 1 and 2).
MANUSCRIPT = {
    ("air_temperature", "diffusion"): dict(
        cases=15341, crps=0.471, bf_rmse=0.909, spread_skill=0.61,
        cov90_own_raw=0.656, cov90_own_additive=0.888, cov90_own_scaled=0.881,
        cv90_own_additive=0.26, cv90_own_scaled=0.45),
    ("station_pressure", "diffusion"): dict(
        cases=15123, crps=0.948, bf_rmse=1.291, spread_skill=0.18,
        cov90_own_raw=0.208, cov90_own_additive=0.923, cov90_own_scaled=0.899,
        cv90_own_additive=0.10, cv90_own_scaled=0.61),
    ("air_temperature", "flow_euler2"): dict(
        crps=0.547, bf_rmse=0.909, spread_skill=0.46,
        cov90_own_raw=0.531, cov90_own_scaled=0.897, cv90_own_scaled=0.27),
    ("station_pressure", "flow_euler2"): dict(
        crps=0.526, bf_rmse=1.104, spread_skill=0.52,
        cov90_own_raw=0.695, cov90_own_scaled=0.891, cv90_own_scaled=0.35),
}
REPRO_TOL = {"cases": 0, "crps": 0.005, "bf_rmse": 0.003, "spread_skill": 0.02,
             "cov90": 0.005, "cv90": 0.02}


def die(msg):
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_ns(series, name):
    """Stored integers of a datetime column, rescaled to ns by magnitude.
    The unit label is ignored on purpose (us/ns trap)."""
    if series.null_count():
        die(f"{name}: {series.null_count()} null timestamps")
    raw = series.to_physical().cast(pl.Int64).to_numpy()
    mag = float(np.median(np.abs(raw)))
    for thresh, scale, unit in ((1e17, 1, "ns"), (1e14, 1_000, "us"),
                                (1e11, 1_000_000, "ms"), (1e8, 1_000_000_000, "s")):
        if mag > thresh:
            out = raw.astype(np.int64) * scale
            break
    else:
        die(f"{name}: cannot infer time unit (median magnitude {mag:.3g})")
    yrs = 1970.0 + out / NS_PER_YEAR
    if yrs.min() < 2000 or yrs.max() > 2100:
        die(f"{name}: times fall outside 2000-2100 after inferring '{unit}' "
            f"({yrs.min():.1f} to {yrs.max():.1f})")
    return out, unit


def load_preds(reports, var, year, tag, inputs):
    p = Path(reports) / f"preds_{var}_{year}-01-01_{year + 1}-01-01_{tag}.parquet"
    if not p.exists():
        die(f"missing {p}")
    inputs.append(p)
    d = pl.read_parquet(p, columns=["station_id", "time", "y_true", "y_pred"])
    t, unit = to_ns(d["time"], p.name)
    d = pl.DataFrame({
        "station_id": d["station_id"].cast(pl.Utf8),
        "t_ns": t,
        "y_true": d["y_true"].cast(pl.Float64),
        f"pred_{tag}": d["y_pred"].cast(pl.Float64),
    })
    n0 = d.height
    d = d.unique(subset=["station_id", "t_ns"], keep="last")
    print(f"  {p.name}: {n0:,} rows, time unit '{unit}'"
          + (f", {n0 - d.height} duplicate rows dropped" if d.height != n0 else ""))
    return d


def paper_a_table(reports, var, year, inputs):
    """LightGBM and U-Net leave-station-out predictions joined on station-hour."""
    a = load_preds(reports, var, year, "lgbm", inputs)
    b = load_preds(reports, var, year, "hrrr", inputs)
    j = a.join(b.rename({"y_true": "y_true_b"}), on=["station_id", "t_ns"], how="inner")
    dy = np.abs(j["y_true"].to_numpy() - j["y_true_b"].to_numpy())
    dy = dy[np.isfinite(dy)]
    if dy.size and dy.max() > 1e-3:
        die(f"{var} {year}: y_true disagrees between lgbm and hrrr parquets "
            f"(max |diff| {dy.max():.4g})")
    j = j.drop("y_true_b")
    ok = np.isfinite(j.select(["y_true", "pred_lgbm", "pred_hrrr"]).to_numpy()).all(axis=1)
    j = j.filter(pl.Series(ok))
    print(f"  {var} {year}: {j.height:,} joined station-hours, "
          f"{j['station_id'].n_unique()} stations")
    return j


def fit_stack(fit):
    """Ridge on [pred_lgbm, pred_hrrr], alpha by leave-station-out GroupKFold."""
    X = fit.select(["pred_lgbm", "pred_hrrr"]).to_numpy()
    y = fit["y_true"].to_numpy()
    g = fit["station_id"].to_numpy()
    n_splits = min(5, len(np.unique(g)))
    best_a, best_mse = None, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a in ALPHAS:
            se = []
            for tr, va in GroupKFold(n_splits=n_splits).split(X, y, g):
                m = Ridge(alpha=a).fit(X[tr], y[tr])
                se.append((m.predict(X[va]) - y[va]) ** 2)
            mse = float(np.mean(np.concatenate(se)))
            if mse < best_mse - 1e-12:
                best_a, best_mse = a, mse
        model = Ridge(alpha=best_a).fit(X, y)
    return model, best_a


def load_members(pattern, inputs):
    files = sorted(glob.glob(pattern))
    if not files:
        die(f"no member parquets match {pattern}")
    parts = []
    for f in files:
        inputs.append(Path(f))
        d = pl.read_parquet(f, columns=["station", "valid_time", "member", "value", "obs"])
        t, unit = to_ns(d["valid_time"], Path(f).name)
        print(f"  {Path(f).name}: {d.height:,} rows, time unit '{unit}'")
        parts.append(pl.DataFrame({
            "station": d["station"].cast(pl.Utf8),
            "t_ns": t,
            "member": d["member"].cast(pl.Int32),
            "value": d["value"].cast(pl.Float64),
            "obs": d["obs"].cast(pl.Float64),
        }))
    df = pl.concat(parts)
    n0 = df.height
    df = df.unique(subset=["station", "t_ns", "member"], keep="last")
    if df.height != n0:
        print(f"  WARN: dropped {n0 - df.height} duplicate member rows")
    df = df.sort(["station", "t_ns", "member"])
    counts = df.group_by(["station", "t_ns"]).agg(pl.len().alias("n"))["n"].unique().to_list()
    if len(counts) != 1:
        die(f"member count varies across station-hours: {sorted(counts)}")
    ne = int(counts[0])
    if ne < 4:
        die(f"only {ne} members per station-hour")
    X = df["value"].to_numpy().reshape(-1, ne)
    O = df["obs"].to_numpy().reshape(-1, ne)
    if not np.isfinite(X).all():
        die("non-finite member values")
    if np.nanmax(O.max(axis=1) - O.min(axis=1)) > 1e-4:
        die("obs differs across members of one station-hour")
    station = df["station"].to_numpy()[::ne]
    t_ns = df["t_ns"].to_numpy()[::ne]
    obs = O[:, 0]
    keep = np.isfinite(obs)
    if (~keep).any():
        print(f"  WARN: {int((~keep).sum())} station-hours with missing obs dropped")
    return station[keep], t_ns[keep], X[keep], obs[keep], ne, len(files)


def point_scores(center, y):
    e = center - y
    rmse = float(np.sqrt(np.mean(e * e)))
    bias = float(np.mean(e))
    return rmse, bias, math.sqrt(max(rmse * rmse - bias * bias, 0.0))


def crps_ens(X, y):
    """Ensemble CRPS from the empirical CDF: mean|x - y| - 0.5 mean|x - x'|."""
    t1 = np.abs(X - y[:, None]).mean(axis=1)
    t2 = np.abs(X[:, :, None] - X[:, None, :]).mean(axis=(1, 2))
    return t1 - 0.5 * t2


def conformal_q(scores, alpha):
    n = scores.size
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return np.inf
    return float(np.partition(scores, k - 1)[k - 1])


def interval(method, level, X, y, s, c, cal):
    """Lower and upper bounds for every case; Q is fit on the cal rows only."""
    a = 1.0 - level
    if method.startswith("own"):
        lo = np.quantile(X, a / 2, axis=1)
        hi = np.quantile(X, 1 - a / 2, axis=1)
        if method == "own_raw":
            return lo, hi
        e = np.maximum(lo - y, y - hi)
        if method == "own_additive":
            q = conformal_q(e[cal], a)
            return lo - q, hi + q
        q = conformal_q(e[cal] / s[cal], a)
        return lo - q * s, hi + q * s
    e = np.abs(y - c)
    if method == "stack_additive":
        q = conformal_q(e[cal], a)
        return c - q, c + q
    q = conformal_q(e[cal] / s[cal], a)
    return c - q * s, c + q * s


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def spread_skill(s, ne, center, y):
    """Ensemble-size-corrected spread over the RMSE of the center (raw and bias-free)."""
    spread = math.sqrt(float(np.mean(s * s)) * (ne + 1) / ne)
    rmse, _, bf = point_scores(center, y)
    return spread / rmse, spread / bf


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variable", required=True,
                    choices=["air_temperature", "station_pressure"])
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--fit-year", type=int, default=2024)
    ap.add_argument("--member-prefix", default="",
                    help='"" for diffusion, "flow_euler2_" for two-step flow matching')
    ap.add_argument("--label", default="",
                    help="defaults to 'diffusion' or the prefix without its trailing _")
    ap.add_argument("--member-dir", default="outputs/loo_members")
    ap.add_argument("--reports-dir", default="outputs/reports")
    ap.add_argument("--calib-end", default="2025-05-01")
    ap.add_argument("--levels", default="50,80,90,95")
    ap.add_argument("--outdir", default="results_partb/recenter")
    ap.add_argument("--expect-rmse", type=float, default=None,
                    help="override the Paper A test-year stack RMSE used by the gate")
    ap.add_argument("--rmse-tol", type=float, default=0.003)
    ap.add_argument("--min-match", type=float, default=0.90,
                    help="minimum fraction of member station-hours that must find a stack value")
    ap.add_argument("--obs-tol", type=float, default=0.05)
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()

    print("ARGV:", " ".join(sys.argv))
    print("script md5:", md5(__file__))
    var = args.variable
    label = args.label or (args.member_prefix.rstrip("_") or "diffusion")
    levels = [int(v) / 100.0 for v in args.levels.split(",")]
    if 0.9 not in levels:
        die("--levels must include 90 (the manuscript's headline level)")
    outdir = Path(args.outdir) / f"{var}_{label}"
    outdir.mkdir(parents=True, exist_ok=True)
    calib_end_ns = int(np.datetime64(args.calib_end, "ns").astype(np.int64))
    inputs = []

    # ------------------------------------------------------------------ stack
    print(f"\n== Rebuilding the Paper A stack for {var} "
          f"(fit {args.fit_year}, apply {args.year}) ==")
    fit = paper_a_table(args.reports_dir, var, args.fit_year, inputs)
    tst = paper_a_table(args.reports_dir, var, args.year, inputs)
    model, alpha = fit_stack(fit)
    w = model.coef_
    stack_pred = model.predict(tst.select(["pred_lgbm", "pred_hrrr"]).to_numpy())
    s_rmse, s_bias, s_bf = point_scores(stack_pred, tst["y_true"].to_numpy())
    print(f"  ridge alpha {alpha:g}  intercept {model.intercept_:.4f}  "
          f"w_lgbm {w[0]:.4f}  w_unet {w[1]:.4f}")
    print(f"  {args.year} stack (all station-hours): RMSE {s_rmse:.4f}  "
          f"bias {s_bias:+.4f}  bias-free {s_bf:.4f}")
    expect = args.expect_rmse if args.expect_rmse is not None else EXPECT_STACK_RMSE.get(var)
    if expect is None:
        print("  WARN: no Paper A reference RMSE for this variable; gate skipped")
    elif abs(s_rmse - expect) > args.rmse_tol:
        die(f"rebuilt stack RMSE {s_rmse:.4f} differs from Paper A {expect:.3f} by more "
            f"than {args.rmse_tol}. The rebuild does not reproduce the operational "
            f"stack; stop and compare against ridge_stacker.py output.")
    else:
        print(f"  GATE OK: matches the reference {expect:.3f} within {args.rmse_tol}")
    ew = EXPECT_WEIGHTS.get(var)
    if ew and max(abs(w[0] - ew[0]), abs(w[1] - ew[1])) > 0.005:
        print(f"  WARN: weights differ from VARCONF {ew} by more than 0.005")
    stack = pl.DataFrame({"station": tst["station_id"], "t_ns": tst["t_ns"],
                          "y_true": tst["y_true"], "stack": stack_pred})

    # ---------------------------------------------------------------- members
    pattern = str(Path(args.member_dir) / f"{args.member_prefix}{var}_{args.year}_members_rank*.parquet")
    print(f"\n== Loading members: {pattern} ==")
    station, t_ns, X, obs, ne, nfiles = load_members(pattern, inputs)
    s = X.std(axis=1, ddof=1)
    if (s <= 0).any():
        die(f"{int((s <= 0).sum())} station-hours with zero ensemble spread")
    cal = t_ns < calib_end_ns
    print(f"  {X.shape[0]:,} station-hours x {ne} members from {nfiles} files, "
          f"{len(np.unique(station))} stations; calibration {int(cal.sum()):,}, "
          f"test {int((~cal).sum()):,} (split at {args.calib_end})")
    if cal.sum() < 200 or (~cal).sum() < 200:
        die("calibration or test period too small")
    mean = X.mean(axis=1)

    # ---------------------------------------------- Stage R: reproduction
    print("\n== Stage R: reproduce the manuscript from the full member record ==")
    crps_all = crps_ens(X, obs)
    _, _, bf_all = point_scores(mean, obs)
    ss_raw, ss_bf = spread_skill(s, ne, mean, obs)
    rep = {"cases": X.shape[0], "crps": float(crps_all.mean()), "bf_rmse": bf_all,
           "spread_skill": ss_raw}
    for m in ["own_raw", "own_additive", "own_scaled"]:
        lo, hi = interval(m, 0.9, X, obs, s, None, cal)
        cov = (obs >= lo) & (obs <= hi)
        wid = (hi - lo)[~cal]
        rep[f"cov90_{m}"] = float(cov[~cal].mean())
        if m != "own_raw":
            rep[f"cv90_{m}"] = float(wid.std() / wid.mean())
    ref = MANUSCRIPT.get((var, label), {})
    rows = []
    print(f"  {'metric':<22}{'this run':>10}{'manuscript':>12}{'delta':>9}")
    for k, v in rep.items():
        mv = ref.get(k)
        tol = REPRO_TOL.get(k.split("_")[0], REPRO_TOL.get(k, 0.005))
        flag = ""
        if mv is not None and abs(v - mv) > tol:
            flag = "  <-- check"
        fmt = ".0f" if k == "cases" else ".3f"
        mtxt = f"{mv:>12{fmt}}" if mv is not None else f"{'-':>12}"
        dtxt = f"{v - mv:>+9{fmt}}" if mv is not None else f"{'':>9}"
        vtxt = f"{v:>10{fmt}}"
        print(f"  {k:<22}{vtxt}{mtxt}{dtxt}{flag}")
        rows.append({"metric": k, "this_run": v, "manuscript": mv})
    print(f"  (spread-skill against bias-free RMSE instead of raw: {ss_bf:.3f})")
    print(f"  (CRPS over the test period only: {float(crps_all[~cal].mean()):.3f})")
    pl.DataFrame(rows).write_csv(outdir / "stageR_reproduction.csv")

    # ------------------------------------------------ join to the stack
    keys = pl.DataFrame({"station": station, "t_ns": t_ns, "row": np.arange(station.size)})
    j = keys.join(stack, on=["station", "t_ns"], how="left").sort("row")
    matched = j["stack"].is_not_null().to_numpy()
    frac = float(matched.mean())
    print(f"\n== Join: {int(matched.sum()):,} of {matched.size:,} member station-hours "
          f"find a stack value ({100 * frac:.2f}%) ==")
    lost = sorted(set(station[~matched]) - set(station[matched]))
    if lost:
        print(f"  stations with no stack value at all ({len(lost)}): {', '.join(lost)}")
    if frac < args.min_match:
        print("  sample member keys:", list(zip(station[:3], t_ns[:3])))
        print("  sample stack keys: ", stack.select(["station", "t_ns"]).head(3).rows())
        die(f"join coverage {frac:.3f} below --min-match {args.min_match}")
    idx = np.where(matched)[0]
    y_true_j = j["y_true"].to_numpy()[idx]
    dob = np.abs(y_true_j - obs[idx])
    bad = float((dob > args.obs_tol).mean())
    print(f"  obs vs Paper A y_true: max |diff| {dob.max():.4g}, "
          f"{100 * bad:.3f}% beyond {args.obs_tol}")
    if bad > 0.01:
        die("member obs and Paper A y_true disagree on more than 1% of matched rows "
            "(time alignment or cache mismatch)")

    Xm, y, sm = X[idx], obs[idx], s[idx]
    c = j["stack"].to_numpy()[idx]
    mm = mean[idx]
    calm = cal[idx]
    test = ~calm
    print(f"  Stage C uses these {idx.size:,} station-hours: "
          f"calibration {int(calm.sum()):,}, test {int(test.sum()):,}")

    # ------------------------------------------- Stage C: point skill
    print("\n== Stage C: centers on identical station-hours ==")
    prow = []
    for name, cen, ens in (("ens_mean", mm, Xm), ("stack", c, Xm - mm[:, None] + c[:, None])):
        for per, msk in (("full_year", np.ones_like(test)), ("test", test)):
            r, b, bf = point_scores(cen[msk], y[msk])
            cr = float(crps_ens(ens[msk], y[msk]).mean())
            prow.append({"center": name, "period": per, "n": int(msk.sum()),
                         "rmse": r, "bias": b, "bias_free_rmse": bf, "crps": cr})
            print(f"  {name:<9}{per:<10} n {int(msk.sum()):>6,}  RMSE {r:.3f}  "
                  f"bias {b:+.3f}  bias-free {bf:.3f}  "
                  f"CRPS{' (members shifted onto stack)' if name == 'stack' else ''} {cr:.3f}")
    pl.DataFrame(prow).write_csv(outdir / "stageC_points.csv")
    ss_m = spread_skill(sm, ne, mm, y)[0]
    ss_c = spread_skill(sm, ne, c, y)[0]
    print(f"  spread-skill (corrected spread / raw RMSE): ens_mean {ss_m:.3f}, stack {ss_c:.3f}")

    # ------------------------------------------- Stage C: ranking
    e_m, e_c = np.abs(mm - y), np.abs(c - y)
    rho_m, rho_c = spearman(sm, e_m), spearman(sm, e_c)
    edges = np.quantile(sm, np.linspace(0, 1, 11))
    dbin = np.clip(np.searchsorted(edges, sm, side="right") - 1, 0, 9)
    drows = []
    for d in range(10):
        k = dbin == d
        drows.append({"decile": d + 1, "n": int(k.sum()), "mean_spread": float(sm[k].mean()),
                      "rmse_ens_mean": float(np.sqrt(np.mean(e_m[k] ** 2))),
                      "rmse_stack": float(np.sqrt(np.mean(e_c[k] ** 2)))})
    dec = pl.DataFrame(drows)
    dec.write_csv(outdir / "stageC_deciles.csv")
    print(f"\n  does the spread rank the error?  Spearman(s, |error|): "
          f"ens_mean {rho_m:.3f}, stack {rho_c:.3f}")
    print(f"  {'decile':>6}{'n':>7}{'spread':>9}{'RMSE ens_mean':>15}{'RMSE stack':>12}")
    for r in drows:
        print(f"  {r['decile']:>6}{r['n']:>7}{r['mean_spread']:>9.3f}"
              f"{r['rmse_ens_mean']:>15.3f}{r['rmse_stack']:>12.3f}")

    # ------------------------------------------- Stage C: intervals
    terc = np.quantile(sm[test], [1 / 3, 2 / 3])
    tbin = np.digitize(sm, terc)  # 0 low, 1 mid, 2 high spread
    irows, trows = [], []
    for m in METHODS:
        for L in levels:
            lo, hi = interval(m, L, Xm, y, sm, c, calm)
            cov = (y >= lo) & (y <= hi)
            wid = hi - lo
            wt = wid[test]
            irows.append({"method": m, "level": L, "n_test": int(test.sum()),
                          "coverage": float(cov[test].mean()),
                          "mean_width": float(wt.mean()), "median_width": float(np.median(wt)),
                          "width_cv": float(wt.std() / wt.mean())})
            for tb, tname in enumerate(["low", "mid", "high"]):
                k = test & (tbin == tb)
                trows.append({"method": m, "level": L, "spread_tercile": tname,
                              "n": int(k.sum()), "coverage": float(cov[k].mean()),
                              "mean_width": float(wid[k].mean())})
    iv = pl.DataFrame(irows)
    tv = pl.DataFrame(trows)
    iv.write_csv(outdir / "stageC_intervals.csv")
    tv.write_csv(outdir / "stageC_terciles.csv")

    print(f"\n  test-period intervals ({int(test.sum()):,} station-hours)")
    print(f"  {'method':<16}" + "".join(f"{'cov' + str(int(L * 100)):>8}" for L in levels)
          + f"{'width90':>10}{'CV90':>7}   cov90 by spread tercile (low/mid/high)")
    for m in METHODS:
        sub = iv.filter(pl.col("method") == m)
        covs = "".join(f"{v:>8.3f}" for v in sub["coverage"].to_list())
        r90 = sub.filter(pl.col("level") == 0.9).row(0, named=True)
        t90 = tv.filter((pl.col("method") == m) & (pl.col("level") == 0.9))["coverage"].to_list()
        print(f"  {m:<16}{covs}{r90['mean_width']:>10.3f}{r90['width_cv']:>7.2f}   "
              + " / ".join(f"{v:.3f}" for v in t90))

    # ------------------------------------------------------------ summary
    g = lambda m: iv.filter((pl.col("method") == m) & (pl.col("level") == 0.9)).row(0, named=True)
    own, stk, add = g("own_scaled"), g("stack_scaled"), g("stack_additive")
    _, _, bf_m = point_scores(mm, y)
    _, _, bf_c = point_scores(c, y)
    print(f"\nSUMMARY {var} | {label} | {args.year} | {idx.size:,} matched station-hours")
    print(f"  bias-free RMSE of the center: ens_mean {bf_m:.3f}, stack {bf_c:.3f} "
          f"({100 * (bf_c / bf_m - 1):+.1f}%)")
    print(f"  90% scaled interval around ens_mean: coverage {own['coverage']:.3f}, "
          f"mean width {own['mean_width']:.3f}, CV {own['width_cv']:.2f}")
    print(f"  90% scaled interval around stack:    coverage {stk['coverage']:.3f}, "
          f"mean width {stk['mean_width']:.3f}, CV {stk['width_cv']:.2f} "
          f"({100 * (stk['mean_width'] / own['mean_width'] - 1):+.1f}% width)")
    print(f"  90% additive interval around stack:  coverage {add['coverage']:.3f}, "
          f"mean width {add['mean_width']:.3f}, CV {add['width_cv']:.2f}")
    print(f"  spread ranks stack error: Spearman {rho_c:.3f} "
          f"(ens_mean {rho_m:.3f}); stack RMSE top/bottom decile "
          f"{drows[-1]['rmse_stack'] / drows[0]['rmse_stack']:.2f}x")

    # ------------------------------------------------------- definitions
    (outdir / "DEFINITIONS.txt").write_text(
        "recenter_intervals.py definitions\n"
        "s: ensemble standard deviation per station-hour (ddof=1).\n"
        "ens_mean: mean of the generative members (inverse-distance prior + sampled residual).\n"
        "stack: Paper A two-member ridge (LightGBM + HRRR-covariate U-Net), leave-station-out, "
        "refit on the fit year and applied to the test year.\n"
        "own_raw: member quantile interval, no calibration.\n"
        "own_additive: CQR, score max(qlo-y, y-qhi), interval [qlo-Q, qhi+Q].\n"
        "own_scaled: score max(qlo-y, y-qhi)/s, interval [qlo-Q*s, qhi+Q*s].\n"
        "stack_additive: score |y-stack|, interval stack +/- Q.\n"
        "stack_scaled: score |y-stack|/s, interval stack +/- Q*s.\n"
        "Q: split-conformal quantile, rank ceil((n+1)(1-alpha)) of n calibration scores.\n"
        f"Calibration: valid_time < {args.calib_end}; test: valid_time >= {args.calib_end}.\n"
        "Coverage, widths, width CV: test period only.\n"
        "Spread tercile edges: test-period quantiles of s.\n"
        "Bias-free RMSE: sqrt(RMSE^2 - bias^2), one pooled bias.\n"
        "CRPS: empirical-CDF ensemble CRPS, mean|x-y| - 0.5 mean|x-x'|. For the stack row the "
        "members are shifted so their mean equals the stack value.\n"
        "Spread-skill: sqrt(mean(s^2)*(M+1)/M) / RMSE of the center.\n")
    with open(outdir / "provenance.txt", "w") as f:
        f.write(f"run_utc {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"argv {' '.join(sys.argv)}\n")
        f.write(f"script_md5 {md5(__file__)}\n")
        f.write(f"ridge_alpha {alpha} intercept {model.intercept_:.6f} "
                f"w_lgbm {w[0]:.6f} w_unet {w[1]:.6f}\n")
        f.write(f"stack_test_rmse {s_rmse:.6f} bias {s_bias:.6f} bias_free {s_bf:.6f}\n")
        f.write(f"join_fraction {frac:.6f} matched {idx.size}\n")
        for p in inputs:
            f.write(f"input {p} bytes {p.stat().st_size} md5 {md5(p)}\n")

    # ------------------------------------------------------------ figure
    if args.figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        unit = "°C" if var == "air_temperature" else "hPa"
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(dec["decile"], dec["rmse_ens_mean"], "o-", label="ensemble mean")
        ax[0].plot(dec["decile"], dec["rmse_stack"], "s-", label="stacked analysis")
        ax[0].set_xlabel("ensemble spread decile")
        ax[0].set_ylabel(f"RMSE ({unit})")
        ax[0].set_title("(a) error by spread decile")
        ax[0].legend(frameon=False)
        xs = np.arange(3)
        show = ["own_additive", "own_scaled", "stack_additive", "stack_scaled"]
        for i, m in enumerate(show):
            v = tv.filter((pl.col("method") == m) & (pl.col("level") == 0.9))["coverage"].to_list()
            ax[1].bar(xs + (i - 1.5) * 0.2, v, width=0.2, label=m.replace("_", " "))
        ax[1].axhline(0.9, color="k", lw=0.8, ls="--")
        ax[1].set_xticks(xs, ["low", "mid", "high"])
        ax[1].set_xlabel("ensemble spread tercile (test period)")
        ax[1].set_ylabel("coverage at nominal 90%")
        ax[1].set_ylim(0.5, 1.0)
        ax[1].set_title("(b) conditional coverage")
        ax[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
                     bbox_to_anchor=(0.5, -0.2))
        fig.suptitle(f"{var}, {label}, {args.year}")
        fig.tight_layout()
        fp = outdir / f"fig_recenter_{var}_{label}.png"
        fig.savefig(fp, dpi=200)
        print(f"\n  figure: {fp}")

    print(f"\nDONE: results in {outdir}")


if __name__ == "__main__":
    main()
