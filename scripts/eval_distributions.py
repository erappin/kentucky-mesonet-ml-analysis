#!/usr/bin/env python3
"""
eval_distributions.py - Part B deliverable (i): score the EDM diffusion member AS a
predictive distribution on the shared leave-one-station-out protocol.

Consumes per-member LOO sample parquets (see PARTB_PREDICT_MEMBER_PATCH.md for the
predict_diffusion_loo.py modification that writes them) and produces, per variable:

  metrics_summary_<var>.csv      one row: CRPS (fair + standard), ensemble-mean RMSE,
                                 bias, bias-free RMSE, spread-skill ratio, coverage and
                                 mean width at each level (raw and CQR), CQR qhat per level
  metrics_by_station_<var>.csv   per-station CRPS / RMSE / coverage90
  rank_histogram_<var>.csv       rank counts + normalized frequencies
  spread_skill_bins_<var>.csv    quantile-binned mean spread vs binned RMSE
  figures (optional, --figures)  rank histogram, spread-skill, coverage reliability

Accepted input schemas (auto-detected):
  LONG:  columns  station, valid_time, member, value, obs        (one row per member)
  WIDE:  columns  station, valid_time, obs, member_000..member_NNN
         (member column prefix may be member_/sample_/ens_, any zero padding)

All CSV writes are atomic (tmp + os.replace), per the Part A lesson: partial re-runs
must never truncate previously written variables.

Example:
  python eval_distributions.py \
      --parquet "loo_members/air_temperature_*.parquet" \
      --variable air_temperature \
      --outdir results_partb/dist_eval \
      --levels 50,80,90,95 --calib-frac 0.3 --figures
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd

MEMBER_COL_RE = re.compile(r"^(member|sample|ens)_?(\d+)$")


# ----------------------------------------------------------------------------- io

def atomic_to_csv(df: pd.DataFrame, path: str) -> None:
    """Write CSV atomically: tmp file in the same directory, then os.replace."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            df.to_csv(f, index=False)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_members(paths: list[str]) -> pd.DataFrame:
    """Load one or more parquets; return LONG format with columns
    station, valid_time, member, value, obs."""
    frames = []
    for p in paths:
        df = pd.read_parquet(p)
        df.columns = [str(c) for c in df.columns]

        # normalize likely column-name variants
        ren = {}
        for cand, target in (("stid", "station"), ("site", "station"),
                             ("time", "valid_time"), ("datetime", "valid_time"),
                             ("truth", "obs"), ("y", "obs"), ("observed", "obs"),
                             ("yhat", "value"), ("pred", "value"), ("sample", "value")):
            if cand in df.columns and target not in df.columns:
                ren[cand] = target
        df = df.rename(columns=ren)

        member_cols = [c for c in df.columns if MEMBER_COL_RE.match(c)]
        if "member" in df.columns and "value" in df.columns:
            long_df = df[["station", "valid_time", "member", "value", "obs"]].copy()
        elif member_cols:
            id_cols = [c for c in ("station", "valid_time", "obs") if c in df.columns]
            long_df = df.melt(id_vars=id_cols, value_vars=member_cols,
                              var_name="member", value_name="value")
            long_df["member"] = long_df["member"].map(
                lambda s: int(MEMBER_COL_RE.match(s).group(2)))
        else:
            raise ValueError(
                f"{p}: could not find a member layout. Need either a 'member' column "
                f"(long) or member_NNN / sample_NNN / ens_NNN columns (wide). "
                f"Columns present: {list(df.columns)}")

        missing = [c for c in ("station", "valid_time", "obs") if c not in long_df.columns]
        if missing:
            raise ValueError(f"{p}: missing required columns {missing}")
        frames.append(long_df)

    out = pd.concat(frames, ignore_index=True)
    out["valid_time"] = pd.to_datetime(out["valid_time"], utc=True, errors="coerce")
    out = out.dropna(subset=["valid_time", "obs", "value"])
    return out


def to_matrix(long_df: pd.DataFrame):
    """Pivot LONG -> (X, y, meta): X (n_cases, m) sorted member samples,
    y (n_cases,) obs, meta DataFrame with station/valid_time.
    Cases missing any member are dropped (ragged ensembles are reported)."""
    counts = long_df.groupby(["station", "valid_time"])["member"].nunique()
    m = int(counts.mode().iloc[0])
    full = counts[counts == m].index
    n_dropped = len(counts) - len(full)
    if n_dropped:
        print(f"  note: dropping {n_dropped} cases with != {m} members", file=sys.stderr)

    sub = long_df.set_index(["station", "valid_time"]).loc[full].reset_index()
    wide = sub.pivot_table(index=["station", "valid_time"], columns="member",
                           values="value", aggfunc="first")
    obs = sub.groupby(["station", "valid_time"])["obs"].first()
    obs = obs.reindex(wide.index)

    X = np.sort(wide.to_numpy(dtype=np.float64), axis=1)
    y = obs.to_numpy(dtype=np.float64)
    meta = wide.index.to_frame(index=False)
    return X, y, meta, m


# ------------------------------------------------------------------------ metrics

def crps_ensemble(X_sorted: np.ndarray, y: np.ndarray, fair: bool = True) -> np.ndarray:
    """Per-case ensemble CRPS. X_sorted: (n, m) sorted ascending. y: (n,).
    CRPS = E|X - y| - 0.5 * E|X - X'|.
    E|X - X'| = 2 * S / (m*(m-1)) if fair else 2 * S / m**2,
    where S = sum_i (2i - m - 1) * x_(i), 1-indexed over sorted members."""
    n, m = X_sorted.shape
    term1 = np.mean(np.abs(X_sorted - y[:, None]), axis=1)
    i = np.arange(1, m + 1, dtype=np.float64)
    S = np.sum((2.0 * i - m - 1.0)[None, :] * X_sorted, axis=1)
    denom = m * (m - 1) if fair else m * m
    term2 = S / denom  # equals 0.5 * E|X - X'|
    return term1 - term2


def interval_bounds(X_sorted: np.ndarray, level: float):
    """Central interval at 'level' (e.g. 0.90) via empirical member quantiles."""
    alpha = 1.0 - level
    lo = np.quantile(X_sorted, alpha / 2.0, axis=1)
    hi = np.quantile(X_sorted, 1.0 - alpha / 2.0, axis=1)
    return lo, hi


def cqr_qhat(lo_c, hi_c, y_c, level: float) -> float:
    """Conformity scores E = max(lo - y, y - hi); qhat at ceil((n+1)(1-alpha))/n."""
    E = np.maximum(lo_c - y_c, y_c - hi_c)
    n = len(E)
    if n == 0:
        return float("nan")
    alpha = 1.0 - level
    q = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(E, q))


def rank_of_obs(X_sorted: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rank in 0..m (ties randomized) for the rank histogram."""
    below = np.sum(X_sorted < y[:, None], axis=1)
    equal = np.sum(X_sorted == y[:, None], axis=1)
    rng = np.random.default_rng(0)
    return below + rng.integers(0, equal + 1)


# ------------------------------------------------------------------ gaussian mode

def load_gaussian(paths: list[str]) -> pd.DataFrame:
    """Load point parquets with schema station_id, y_true, y_pred, y_spread, time
    (the existing predict_diffusion_loo.py output). Returns mu/sigma/obs/meta."""
    frames = []
    for p in paths:
        df = pd.read_parquet(p)
        df.columns = [str(c) for c in df.columns]
        ren = {"station_id": "station", "time": "valid_time",
               "y_true": "obs", "y_pred": "mu", "y_spread": "sigma"}
        df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
        need = ["station", "valid_time", "obs", "mu", "sigma"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(f"{p}: gaussian mode needs {need}; missing {missing}. "
                             f"Columns present: {list(df.columns)}")
        frames.append(df[need])
    out = pd.concat(frames, ignore_index=True)
    out["valid_time"] = pd.to_datetime(out["valid_time"], utc=True, errors="coerce")
    out = out.dropna(subset=["valid_time", "obs", "mu", "sigma"])
    n0 = len(out)
    out = out[out["sigma"] > 0]
    if len(out) < n0:
        print(f"  note: dropped {n0 - len(out)} rows with sigma <= 0", file=sys.stderr)
    return out.reset_index(drop=True)


def _norm_cdf(z):
    from math import sqrt
    from scipy.special import erf  # scipy is in the mesonet-interp env
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def _norm_pdf(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def _norm_ppf(q: float) -> float:
    from scipy.special import erfinv
    return float(np.sqrt(2.0) * erfinv(2.0 * q - 1.0))


def evaluate_gaussian(variable, df, levels, calib_mask, outdir, make_figs):
    mu = df["mu"].to_numpy(np.float64)
    sg = df["sigma"].to_numpy(np.float64)
    y = df["obs"].to_numpy(np.float64)
    n = len(y)
    z = (y - mu) / sg

    # closed-form Gaussian CRPS: sigma * (z*(2*Phi(z)-1) + 2*phi(z) - 1/sqrt(pi))
    crps = sg * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z)
                 - 1.0 / np.sqrt(np.pi))

    err = mu - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    rmse_bf = float(np.sqrt(np.mean((err - bias) ** 2)))
    ss_ratio = float(np.mean(sg) / rmse) if rmse > 0 else float("nan")

    # spread-skill bins
    nb = 10
    order = np.argsort(sg)
    ss_rows = []
    for b, idx in enumerate(np.array_split(order, nb)):
        if len(idx) == 0:
            continue
        ss_rows.append({"bin": b, "n": len(idx),
                        "mean_spread": float(np.mean(sg[idx])),
                        "rmse": float(np.sqrt(np.mean(err[idx] ** 2)))})
    atomic_to_csv(pd.DataFrame(ss_rows),
                  os.path.join(outdir, f"spread_skill_bins_{variable}.csv"))

    # PIT histogram (Gaussian analogue of the rank histogram)
    pit = _norm_cdf(z)
    counts, edges = np.histogram(pit, bins=20, range=(0, 1))
    atomic_to_csv(pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:],
                                "count": counts, "freq": counts / counts.sum()}),
                  os.path.join(outdir, f"pit_histogram_{variable}.csv"))

    test_mask = ~calib_mask
    summary = {"variable": variable, "mode": "gaussian", "n_cases": n,
               "n_calib": int(calib_mask.sum()), "n_test": int(test_mask.sum()),
               "crps_gaussian": float(np.mean(crps)),
               "rmse_ens_mean": rmse, "bias_ens_mean": bias,
               "rmse_bias_free": rmse_bf, "mean_spread": float(np.mean(sg)),
               "spread_skill_ratio": ss_ratio}
    cov_rows = []
    for lv in levels:
        zq = _norm_ppf(0.5 + lv / 2.0)
        lo, hi = mu - zq * sg, mu + zq * sg
        tag = f"{int(round(lv * 100)):02d}"
        summary[f"cov{tag}_raw_all"] = float(np.mean((y >= lo) & (y <= hi)))
        summary[f"width{tag}_raw_all"] = float(np.mean(hi - lo))
        if calib_mask.sum() > 0 and test_mask.sum() > 0:
            qhat = cqr_qhat(lo[calib_mask], hi[calib_mask], y[calib_mask], lv)
            lo_t, hi_t = lo[test_mask] - qhat, hi[test_mask] + qhat
            raw_t = float(np.mean((y[test_mask] >= lo[test_mask]) &
                                  (y[test_mask] <= hi[test_mask])))
            cqr_t = float(np.mean((y[test_mask] >= lo_t) & (y[test_mask] <= hi_t)))
            summary[f"cqr_qhat{tag}"] = qhat
            summary[f"cov{tag}_raw_test"] = raw_t
            summary[f"cov{tag}_cqr_test"] = cqr_t
            summary[f"width{tag}_cqr_test"] = float(np.mean(hi_t - lo_t))
            cov_rows.append((lv, raw_t, cqr_t))
    atomic_to_csv(pd.DataFrame([summary]),
                  os.path.join(outdir, f"metrics_summary_{variable}.csv"))

    zq90 = _norm_ppf(0.95)
    per = df[["station"]].copy()
    per["crps"] = crps
    per["sq_err"] = err ** 2
    per["in90"] = ((y >= mu - zq90 * sg) & (y <= mu + zq90 * sg)).astype(float)
    g = per.groupby("station").agg(n=("crps", "size"), crps=("crps", "mean"),
                                   rmse=("sq_err", lambda s: float(np.sqrt(s.mean()))),
                                   cov90_raw=("in90", "mean")).reset_index()
    atomic_to_csv(g, os.path.join(outdir, f"metrics_by_station_{variable}.csv"))

    if make_figs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(0.5 * (edges[:-1] + edges[1:]), counts / counts.sum(),
               width=0.05, color="#33658A")
        ax.axhline(1.0 / 20, color="k", ls="--", lw=1)
        ax.set_xlabel("PIT"); ax.set_ylabel("frequency")
        ax.set_title(f"PIT histogram (Gaussian): {variable}")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"fig_pit_histogram_{variable}.png"), dpi=200)
        plt.close(fig)

        ss = pd.DataFrame(ss_rows)
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot(ss["mean_spread"], ss["rmse"], "o-", color="#33658A")
        lim = [0, max(ss["mean_spread"].max(), ss["rmse"].max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("binned mean sigma"); ax.set_ylabel("binned RMSE")
        ax.set_title(f"Spread-skill (Gaussian): {variable}")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"fig_spread_skill_{variable}.png"), dpi=200)
        plt.close(fig)

        if cov_rows:
            fig, ax = plt.subplots(figsize=(4.5, 4.5))
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.plot([c[0] for c in cov_rows], [c[1] for c in cov_rows], "o-",
                    label="raw", color="#F26419")
            ax.plot([c[0] for c in cov_rows], [c[2] for c in cov_rows], "s-",
                    label="CQR", color="#33658A")
            ax.set_xlabel("nominal coverage")
            ax.set_ylabel("empirical coverage (test)")
            ax.set_title(f"Interval coverage (Gaussian): {variable}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, f"fig_coverage_{variable}.png"), dpi=200)
            plt.close(fig)
    return summary


# --------------------------------------------------------------------------- main

def evaluate(variable: str, X, y, meta, m, levels, calib_mask, outdir, make_figs):
    n = len(y)
    ens_mean = X.mean(axis=1)
    spread = X.std(axis=1, ddof=1)

    err = ens_mean - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    rmse_bf = float(np.sqrt(np.mean((err - bias) ** 2)))  # bias-free RMSE, Part A convention

    crps_f = crps_ensemble(X, y, fair=True)
    crps_s = crps_ensemble(X, y, fair=False)

    # Gaussian fit ON THE SAME CASES: closed-form CRPS of N(ens_mean, spread^2).
    # The delta (crps_gaussian_fit - crps_fair) isolates how much the ensemble's
    # non-Gaussian shape matters, free of any sampling-design confound (unlike
    # comparing against the verdict-run Gaussian mode, which uses a different
    # stride and different station-hours). INTERPRETATION CAVEAT: the fit is a
    # plug-in of noisy (mu, sigma) from m members, so even perfectly normal
    # members show a positive delta of order a few percent at m=16 (validated:
    # +9% on i.i.d. normal synthetic members). Only deltas well beyond that
    # indicate genuine non-Gaussian shape.
    sg_safe = np.where(spread > 0, spread, np.nan)
    zg = (y - ens_mean) / sg_safe
    crps_gfit = sg_safe * (zg * (2.0 * _norm_cdf(zg) - 1.0)
                           + 2.0 * _norm_pdf(zg) - 1.0 / np.sqrt(np.pi))
    crps_gfit_mean = float(np.nanmean(crps_gfit))

    # spread-skill: overall ratio with finite-ensemble correction, plus quantile bins
    ss_ratio = float(np.mean(spread) * math.sqrt((m + 1) / m) / rmse) if rmse > 0 else float("nan")
    nb = 10
    order = np.argsort(spread)
    bins = np.array_split(order, nb)
    ss_rows = []
    for b, idx in enumerate(bins):
        if len(idx) == 0:
            continue
        ss_rows.append({
            "bin": b,
            "n": len(idx),
            "mean_spread": float(np.mean(spread[idx]) * math.sqrt((m + 1) / m)),
            "rmse": float(np.sqrt(np.mean(err[idx] ** 2))),
        })
    atomic_to_csv(pd.DataFrame(ss_rows),
                  os.path.join(outdir, f"spread_skill_bins_{variable}.csv"))

    # rank histogram
    ranks = rank_of_obs(X, y)
    counts = np.bincount(ranks, minlength=m + 1)
    atomic_to_csv(pd.DataFrame({"rank": np.arange(m + 1), "count": counts,
                                "freq": counts / counts.sum()}),
                  os.path.join(outdir, f"rank_histogram_{variable}.csv"))

    # coverage: raw + CQR (calibrate on calib_mask, report on ~calib_mask)
    test_mask = ~calib_mask
    summary = {
        "variable": variable, "n_cases": n, "n_members": m,
        "n_calib": int(calib_mask.sum()), "n_test": int(test_mask.sum()),
        "crps_fair": float(np.mean(crps_f)),
        "crps_standard": float(np.mean(crps_s)),
        "crps_gaussian_fit": crps_gfit_mean,
        "rmse_ens_mean": rmse, "bias_ens_mean": bias, "rmse_bias_free": rmse_bf,
        "mean_spread_corrected": float(np.mean(spread) * math.sqrt((m + 1) / m)),
        "spread_skill_ratio": ss_ratio,
    }
    for lv in levels:
        lo, hi = interval_bounds(X, lv)
        cov_raw_all = float(np.mean((y >= lo) & (y <= hi)))
        w_raw_all = float(np.mean(hi - lo))
        tag = f"{int(round(lv * 100)):02d}"
        summary[f"cov{tag}_raw_all"] = cov_raw_all
        summary[f"width{tag}_raw_all"] = w_raw_all
        if calib_mask.sum() > 0 and test_mask.sum() > 0:
            # additive CQR (constant inflation; coverage guarantee, but the
            # constant can dominate width when raw spread is small)
            qhat = cqr_qhat(lo[calib_mask], hi[calib_mask], y[calib_mask], lv)
            lo_t, hi_t = lo[test_mask] - qhat, hi[test_mask] + qhat
            summary[f"cqr_qhat{tag}"] = qhat
            summary[f"cov{tag}_raw_test"] = float(np.mean((y[test_mask] >= lo[test_mask]) &
                                                          (y[test_mask] <= hi[test_mask])))
            summary[f"cov{tag}_cqr_test"] = float(np.mean((y[test_mask] >= lo_t) &
                                                          (y[test_mask] <= hi_t)))
            summary[f"width{tag}_cqr_test"] = float(np.mean(hi_t - lo_t))
            # spread-SCALED conformal: score E/s(x) with s(x) = ensemble spread.
            # Same finite-sample guarantee (any conformity score qualifies);
            # widths inherit the spread's difficulty ranking, so intervals stay
            # adaptive where the raw spread is rank-informative even if its
            # magnitude is wrong (the station_pressure case).
            s_c = np.maximum(spread[calib_mask], 1e-9)
            s_t = np.maximum(spread[test_mask], 1e-9)
            E_s = np.maximum(lo[calib_mask] - y[calib_mask],
                             y[calib_mask] - hi[calib_mask]) / s_c
            n_c = len(E_s)
            qq = min(1.0, math.ceil((n_c + 1) * lv) / n_c)
            qhat_s = float(np.quantile(E_s, qq))
            lo_s = lo[test_mask] - qhat_s * s_t
            hi_s = hi[test_mask] + qhat_s * s_t
            summary[f"cqrs_qhat{tag}"] = qhat_s
            summary[f"cov{tag}_cqrs_test"] = float(np.mean((y[test_mask] >= lo_s) &
                                                           (y[test_mask] <= hi_s)))
            summary[f"width{tag}_cqrs_test"] = float(np.mean(hi_s - lo_s))
            if abs(lv - 0.90) < 1e-9:
                # adaptivity metric: coefficient of variation of interval widths
                w_add = hi_t - lo_t
                w_scl = hi_s - lo_s
                summary["width90_cv_additive"] = float(np.std(w_add) / np.mean(w_add))
                summary["width90_cv_scaled"] = float(np.std(w_scl) / np.mean(w_scl))
    atomic_to_csv(pd.DataFrame([summary]),
                  os.path.join(outdir, f"metrics_summary_{variable}.csv"))

    # per-station
    lo90, hi90 = interval_bounds(X, 0.90)
    per = meta.copy()
    per["crps_fair"] = crps_f
    per["sq_err"] = err ** 2
    per["in90"] = ((y >= lo90) & (y <= hi90)).astype(float)
    g = per.groupby("station").agg(n=("crps_fair", "size"),
                                   crps_fair=("crps_fair", "mean"),
                                   rmse=("sq_err", lambda s: float(np.sqrt(s.mean()))),
                                   cov90_raw=("in90", "mean")).reset_index()
    atomic_to_csv(g, os.path.join(outdir, f"metrics_by_station_{variable}.csv"))

    if make_figs:
        make_figures(variable, m, counts, ss_rows, levels, X, y,
                     calib_mask, test_mask, outdir)

    return summary


def make_figures(variable, m, rank_counts, ss_rows, levels, X, y,
                 calib_mask, test_mask, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(np.arange(m + 1), rank_counts / rank_counts.sum(), color="#33658A")
    ax.axhline(1.0 / (m + 1), color="k", ls="--", lw=1)
    ax.set_xlabel("rank of observation")
    ax.set_ylabel("frequency")
    ax.set_title(f"Rank histogram: {variable}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"fig_rank_histogram_{variable}.png"), dpi=200)
    plt.close(fig)

    ss = pd.DataFrame(ss_rows)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(ss["mean_spread"], ss["rmse"], "o-", color="#33658A")
    lim = [0, max(ss["mean_spread"].max(), ss["rmse"].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("binned mean spread (corrected)")
    ax.set_ylabel("binned RMSE of ensemble mean")
    ax.set_title(f"Spread-skill: {variable}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"fig_spread_skill_{variable}.png"), dpi=200)
    plt.close(fig)

    noms, raws, cqrs = [], [], []
    for lv in levels:
        lo, hi = interval_bounds(X, lv)
        noms.append(lv)
        raws.append(np.mean((y[test_mask] >= lo[test_mask]) & (y[test_mask] <= hi[test_mask])))
        if calib_mask.sum() > 0:
            qh = cqr_qhat(lo[calib_mask], hi[calib_mask], y[calib_mask], lv)
            cqrs.append(np.mean((y[test_mask] >= lo[test_mask] - qh) &
                                (y[test_mask] <= hi[test_mask] + qh)))
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(noms, raws, "o-", label="raw", color="#F26419")
    if cqrs:
        ax.plot(noms, cqrs, "s-", label="CQR", color="#33658A")
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage (test)")
    ax.set_title(f"Interval coverage: {variable}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"fig_coverage_{variable}.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, nargs="+",
                    help="member parquet path(s); shell or python globs accepted")
    ap.add_argument("--variable", required=True)
    ap.add_argument("--outdir", default="results_partb/dist_eval")
    ap.add_argument("--levels", default="50,80,90,95",
                    help="central interval levels in percent")
    ap.add_argument("--calib-frac", type=float, default=0.3,
                    help="first fraction of unique valid_times used to fit CQR")
    ap.add_argument("--calib-end", default=None,
                    help="ISO datetime: calibration = valid_time < this (overrides --calib-frac)")
    ap.add_argument("--gaussian", action="store_true",
                    help="score EXISTING point parquets (station_id, y_true, y_pred, "
                         "y_spread, time) under a Gaussian N(y_pred, y_spread^2) "
                         "assumption: closed-form CRPS, PIT histogram, normal-quantile "
                         "intervals + CQR. Interim mode for verdict-run outputs that "
                         "kept only mean and spread; the member run supersedes it.")
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()

    paths = []
    for p in args.parquet:
        hits = sorted(glob.glob(p))
        paths.extend(hits if hits else [p])
    print(f"loading {len(paths)} parquet(s) for {args.variable}"
          + (" [GAUSSIAN interim mode]" if args.gaussian else ""))
    if args.gaussian:
        gdf = load_gaussian(paths)
        meta = gdf[["station", "valid_time"]]
        print(f"  {len(gdf)} cases (mean/spread), {meta['station'].nunique()} stations, "
              f"{meta['valid_time'].min()} .. {meta['valid_time'].max()}")
    else:
        long_df = load_members(paths)
        X, y, meta, m = to_matrix(long_df)
        print(f"  {len(y)} cases x {m} members, "
              f"{meta['station'].nunique()} stations, "
              f"{meta['valid_time'].min()} .. {meta['valid_time'].max()}")

    # time-disjoint CQR calibration split (never split within an hour)
    times = np.sort(meta["valid_time"].unique())
    if args.calib_end is not None:
        cutoff = pd.Timestamp(args.calib_end, tz="UTC")
    else:
        cutoff = times[int(len(times) * args.calib_frac)] if len(times) > 1 else times[0]
    calib_mask = (meta["valid_time"] < cutoff).to_numpy()
    print(f"  CQR calibration: valid_time < {cutoff}  "
          f"({int(calib_mask.sum())} calib / {int((~calib_mask).sum())} test)")

    levels = [float(s) / 100.0 for s in args.levels.split(",")]
    os.makedirs(args.outdir, exist_ok=True)
    if args.gaussian:
        summary = evaluate_gaussian(args.variable, gdf, levels,
                                    calib_mask, args.outdir, args.figures)
        head_keys = ("crps_gaussian", "rmse_ens_mean", "rmse_bias_free",
                     "spread_skill_ratio")
    else:
        summary = evaluate(args.variable, X, y, meta, m, levels,
                           calib_mask, args.outdir, args.figures)
        head_keys = ("crps_fair", "crps_gaussian_fit", "rmse_ens_mean",
                     "rmse_bias_free", "spread_skill_ratio")

    print("\n=== summary ===")
    for k in head_keys:
        print(f"  {k:22s} {summary[k]:.4f}")
    for lv in levels:
        tag = f"{int(round(lv * 100)):02d}"
        raw = summary.get(f"cov{tag}_raw_test")
        cq = summary.get(f"cov{tag}_cqr_test")
        cqs = summary.get(f"cov{tag}_cqrs_test")
        if raw is not None:
            extra = f" | scaled {cqs:.3f}" if cqs is not None else ""
            print(f"  cov{tag}  raw {raw:.3f} -> cqr {cq:.3f}{extra}  (nominal {lv:.2f})")
    if "width90_cv_additive" in summary:
        print(f"  width90 CV: additive {summary['width90_cv_additive']:.3f} "
              f"vs scaled {summary['width90_cv_scaled']:.3f} "
              f"(higher = more adaptive widths)")


if __name__ == "__main__":
    main()
