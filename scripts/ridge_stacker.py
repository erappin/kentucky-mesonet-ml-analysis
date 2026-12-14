#!/usr/bin/env python
"""Ridge meta-learner (level-1 stacker) -- Phase B3.

Blends the level-0 member predictions into a single analysis. Fits a ridge
regression on the fit year (2024) with the regularization chosen by
leave-STATION-out cross-validation (so the meta-learner itself is validated on
held-out stations, not just the members), then applies the fit to the test year
(2025). Reports the ensemble RMSE / bias / bias-free RMSE next to each member
alone, so the value of the blend is explicit.

Generalizes to any number of members: pass --members lgbm hrrr (two-member
preview now) or --members lgbm hrrr diffusion (full ensemble once B2 exists).
The code path is identical; more members just add columns to the design matrix.

PROTOCOL (keeps the blend honest):
  * Member predictions on the fit year are ALREADY leave-station-out (each member
    predicted each station with itself held out). The ridge is fit on those.
  * Regularization alpha is chosen by GroupKFold over STATIONS -- the meta-learner
    is scored on stations it never saw in the fit, so a ridge that merely overfits
    the fit year is penalized. This is the "meta-learner validated, not just the
    members" requirement.
  * The final weights are refit on all fit-year stations at the chosen alpha and
    applied to the disjoint test year.

Usage:
  python scripts/ridge_stacker.py --variable air_temperature
  python scripts/ridge_stacker.py --variable air_temperature --members lgbm hrrr --context
  python scripts/ridge_stacker.py --variable dew_point --write   # also dump ensemble parquet
"""

import argparse
import sys
from pathlib import Path

try:
    import numpy as np
    import polars as pl
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
except ImportError as ex:
    sys.stderr.write(f"ERROR: needs numpy+polars+scikit-learn ({ex}). "
                     "conda activate mesonet-interp\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "reports"
ALPHAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]

# physical bounds for the feasibility projection (None = unbounded)
BOUNDS = {
    "relative_humidity": (0.0, 100.0),
    "solar_radiation": (0.0, None), "precip": (0.0, None),
    "wind_gust_5min": (0.0, None), "station_pressure": (0.0, None),
}


def member_path(var, year, tag):
    s, e = f"{year}-01-01", f"{year + 1}-01-01"
    return REPORT_DIR / f"preds_{var}_{s}_{e}_{tag}.parquet"


def _normalize_time_ns(df):
    """Coerce `time` to a true nanosecond instant regardless of the column's
    declared unit. Some parquets store ns-magnitude integers under a us label
    (a strict us->ns cast then overflows to year ~56000); others are honest us
    or ns. Infer the real unit from the integer magnitude of a post-2000 instant
    (ns~1.7e18, us~1.7e15, ms~1.7e12, s~1.7e9) and rescale to ns."""
    epoch = df.select(pl.col("time").cast(pl.Int64).alias("e"))["e"].drop_nulls()
    mx = abs(int(epoch.max())) if len(epoch) else 0
    scale = (1 if mx > 1e17 else 1_000 if mx > 1e14
             else 1_000_000 if mx > 1e11 else 1_000_000_000)
    return df.with_columns(
        (pl.col("time").cast(pl.Int64) * scale).cast(pl.Datetime("ns")).alias("time"))


def load_joined(var, year, members):
    """Inner-join all members on (station_id, time); one y_true, one pred col each.
    Member parquets can differ in time resolution AND can mislabel the unit (the
    U-Net wrote ns-magnitude integers under a us label), and station_id dtype can
    differ, so both join keys are normalized before the join."""
    base = None
    for tag in members:
        p = member_path(var, year, tag)
        if not p.exists():
            sys.stderr.write(f"ERROR: missing {p.name}. Train/predict that member first.\n")
            sys.exit(2)
        df = pl.read_parquet(str(p), columns=["station_id", "time", "y_true", "y_pred", "elev_m"])
        df = _normalize_time_ns(df).with_columns(pl.col("station_id").cast(pl.Utf8))
        df = df.rename({"y_pred": f"pred_{tag}"})
        if base is None:
            base = df
        else:
            base = base.join(df.select(["station_id", "time", f"pred_{tag}"]),
                             on=["station_id", "time"], how="inner")
    if base is None or base.height == 0:
        sys.stderr.write("ERROR: joined frame is empty -- members share no "
                         "(station_id, time) rows. Check that the same year/variable "
                         "parquets were produced by each member.\n")
        sys.exit(3)
    return base


def context_features(df):
    """[hod_sin, hod_cos, doy_sin, doy_cos, elev_z] from time + elev_m."""
    t = df["time"].to_numpy().astype("datetime64[ns]")
    hod = ((t - t.astype("datetime64[D]")) / np.timedelta64(1, "h")).astype(float)
    doy = ((t.astype("datetime64[D]") - t.astype("datetime64[Y]")) / np.timedelta64(1, "D")).astype(float)
    elev = df["elev_m"].to_numpy().astype(float)
    ez = (elev - np.nanmean(elev)) / (np.nanstd(elev) + 1e-9)
    return np.column_stack([np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24),
                            np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25), ez])


def design(df, members, use_context):
    X = np.column_stack([df[f"pred_{t}"].to_numpy() for t in members])
    if use_context:
        X = np.column_stack([X, context_features(df)])
    return X


def stats(pred, true):
    e = pred - true
    rmse = float(np.sqrt(np.mean(e**2))); bias = float(np.mean(e))
    return rmse, bias, float(np.sqrt(max(rmse**2 - bias**2, 0.0)))


def pick_alpha(X, y, groups):
    """Leave-station-out CV RMSE per alpha; return (best_alpha, cv_rmse_by_alpha)."""
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    cv = {}
    for a in ALPHAS:
        errs = []
        for tr, te in gkf.split(X, y, groups):
            m = Ridge(alpha=a, fit_intercept=True).fit(X[tr], y[tr])
            errs.append(np.sqrt(np.mean((m.predict(X[te]) - y[te])**2)))
        cv[a] = float(np.mean(errs))
    best = min(cv, key=cv.get)
    return best, cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", required=True)
    ap.add_argument("--members", nargs="+", default=["lgbm", "hrrr"])
    ap.add_argument("--year-fit", type=int, default=2024)
    ap.add_argument("--year-apply", type=int, default=2025)
    ap.add_argument("--context", action="store_true",
                    help="add hod/doy/elev context features to the blend")
    ap.add_argument("--write", action="store_true", help="dump ensemble parquet for the apply year")
    args = ap.parse_args()

    print(f"\nRIDGE STACKER  --  {args.variable}   members={args.members}"
          f"{'  +context' if args.context else ''}")
    print("=" * 78)

    # ---- fit year ----
    dff = load_joined(args.variable, args.year_fit, args.members)
    y = dff["y_true"].to_numpy()
    groups = dff["station_id"].to_numpy()
    Xf = design(dff, args.members, args.context)
    best_a, cv = pick_alpha(Xf, y, groups)
    print(f"fit year {args.year_fit}: {len(y):,} rows, {dff['station_id'].n_unique()} stations")
    print(f"  leave-station-out CV RMSE by alpha: "
          + ", ".join(f"{a:g}:{cv[a]:.3f}" for a in ALPHAS))
    print(f"  chosen alpha = {best_a:g}")

    model = Ridge(alpha=best_a, fit_intercept=True).fit(Xf, y)
    w = model.coef_; b0 = model.intercept_
    wnames = list(args.members) + (["hod_s", "hod_c", "doy_s", "doy_c", "elev"] if args.context else [])
    print("  fitted weights:  intercept={:+.3f}  ".format(b0)
          + "  ".join(f"{n}={wv:+.3f}" for n, wv in zip(wnames, w)))

    # honest fit-year ensemble skill = the CV value at the chosen alpha
    print(f"\n  {args.year_fit} ensemble (leave-station-out CV): RMSE={cv[best_a]:.4f}")
    for t in args.members:
        r, bi, bf = stats(dff[f"pred_{t}"].to_numpy(), y)
        print(f"    member {t:10s}: RMSE={r:.4f}  bias={bi:+.4f}  bf={bf:.4f}")

    # ---- apply year ----
    dfa = load_joined(args.variable, args.year_apply, args.members)
    ya = dfa["y_true"].to_numpy()
    Xa = design(dfa, args.members, args.context)
    ens = model.predict(Xa)
    bnd = BOUNDS.get(args.variable)
    if bnd:
        ens = np.clip(ens, bnd[0] if bnd[0] is not None else -np.inf,
                      bnd[1] if bnd[1] is not None else np.inf)
    er, eb, ebf = stats(ens, ya)
    print(f"\n  {args.year_apply} TEST (apply fit to held-out year): {len(ya):,} rows")
    print(f"    ENSEMBLE        : RMSE={er:.4f}  bias={eb:+.4f}  bf={ebf:.4f}")
    best_member = None
    for t in args.members:
        r, bi, bf = stats(dfa[f"pred_{t}"].to_numpy(), ya)
        tag = ""
        if best_member is None or r < best_member[1]:
            best_member = (t, r)
        print(f"    member {t:10s}: RMSE={r:.4f}  bias={bi:+.4f}  bf={bf:.4f}")
    gain = 100 * (best_member[1] - er) / best_member[1]
    verdict = (f"ENSEMBLE beats best member ({best_member[0]}) by {gain:.1f}%" if er < best_member[1]
               else f"ensemble does NOT beat best member ({best_member[0]}); blend adds nothing here")
    print(f"  -> {verdict}")

    if args.write:
        s, e = f"{args.year_apply}-01-01", f"{args.year_apply + 1}-01-01"
        out = REPORT_DIR / f"preds_{args.variable}_{s}_{e}_ensemble.parquet"
        pl.DataFrame({"station_id": dfa["station_id"], "y_true": ya.astype("float64"),
                      "y_pred": ens.astype("float64"), "elev_m": dfa["elev_m"],
                      "time": dfa["time"]}).write_parquet(str(out))
        print(f"  wrote {out.name}")


if __name__ == "__main__":
    main()
