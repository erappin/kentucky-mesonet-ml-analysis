"""ridge_fill.py -- fitted per-station ridge regression for Type D
(sensor-specific) gap filling.

Fills the hole verified on 2026-07-30: register_analytical_regressors()
covers only the Magnus-Tetens pair (RH, Td); every other variable's
Type D rows were left unfilled (P_sta, T, ws10, wd10, wgust, swdn all
0.0% finite). This module supplies a fitted regressor for any variable
lacking an analytical one.

Model, per station and target variable:
  * Features: all sibling variables, standardized, with missing sibling
    entries mean-imputed (Type D guarantees >=50% sibling coverage, not
    100%); wind direction enters as sin/cos; a year index is appended
    so predictions route to per-year models (pooled fallback when a
    year has too few samples) -- the manuscript's "per-station,
    per-year ridge with cross-validated regularization".
  * Alpha chosen by 5-fold CV over a log grid, closed-form numpy ridge.
  * Sigma: robust (MAD-scaled) CV residual spread of the chosen model.
  * Wind-direction TARGET (wd10): two ridges on sin/cos, atan2 back,
    circular sigma.

Duck-types the CrossVarRegressor interface used by
fill_sensor_specific: gather_inputs(values, valid), 
input_available(valid), predict(X).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

ALPHAS = np.logspace(-2, 3, 11)
MIN_FIT = 500          # min valid samples to fit at all
MIN_YEAR = 500         # min samples for a per-year model (else pooled)
COVERAGE = 0.5         # Type D sibling-coverage criterion


def _ridge_solve(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    d = X.shape[1]
    A = X.T @ X + alpha * np.eye(d)
    return np.linalg.solve(A, X.T @ y)


def _cv_alpha(X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """5-fold CV over ALPHAS -> (best alpha, robust residual sigma)."""
    n = len(y)
    idx = np.arange(n)
    rng = np.random.default_rng(0)
    rng.shuffle(idx)
    folds = np.array_split(idx, 5)
    best, best_err, best_resid = ALPHAS[0], np.inf, None
    for a in ALPHAS:
        resid = np.empty(n, dtype=np.float64)
        for k in range(5):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            w = _ridge_solve(X[tr], y[tr], a)
            resid[te] = y[te] - X[te] @ w
        err = float(np.mean(resid ** 2))
        if err < best_err:
            best, best_err, best_resid = a, err, resid
    sig = float(1.4826 * np.median(np.abs(best_resid - np.median(best_resid))))
    return best, max(sig, 1e-6)


class _FittedRidge:
    """Duck-typed CrossVarRegressor: per-station, year-routed ridge."""

    def __init__(self, variable: str, sib_names, times, sib_values,
                 sib_valid, target_values, target_valid):
        self.variable = variable
        self.input_vars = list(sib_names)
        self._years_full = pd.DatetimeIndex(
            pd.to_datetime(np.asarray(times))).year.to_numpy()

        # ---- Feature matrix over the FULL series (mean-imputed) ----
        feats, self._mu, self._sd = [], [], []
        for v in self.input_vars:
            col = sib_values[v].astype(np.float64).copy()
            ok = sib_valid[v].astype(bool) & np.isfinite(col)
            if v == "wd10":
                th = np.deg2rad(col)
                for tr in (np.sin(th), np.cos(th)):
                    c = tr.copy()
                    m = float(np.nanmean(np.where(ok, c, np.nan))) if ok.any() else 0.0
                    c[~ok] = m
                    feats.append(c); self._mu.append(m); self._sd.append(1.0)
                continue
            m = float(col[ok].mean()) if ok.any() else 0.0
            s = float(col[ok].std()) if ok.any() else 1.0
            s = max(s, 1e-6)
            col[~ok] = m
            feats.append((col - m) / s)
            self._mu.append(m); self._sd.append(s)
        X_full = np.stack(feats, axis=-1)
        X_full = np.concatenate([X_full, np.ones((len(X_full), 1))], axis=-1)
        self._X_full = X_full.astype(np.float64)

        # ---- Fit rows: target valid & finite ----
        yv = target_values.astype(np.float64)
        fit_mask = target_valid.astype(bool) & np.isfinite(yv)
        self.ok = int(fit_mask.sum()) >= MIN_FIT
        if not self.ok:
            return
        self._circular = (variable == "wd10")
        Xf = X_full[fit_mask]
        years_f = self._years_full[fit_mask]

        def fit_one(y):
            a, sig = _cv_alpha(Xf, y)
            return _ridge_solve(Xf, y, a), sig

        self._models: Dict[int, tuple] = {}
        if self._circular:
            th = np.deg2rad(yv[fit_mask])
            self._pooled = (fit_one(np.sin(th)), fit_one(np.cos(th)))
            for yr in np.unique(years_f):
                m = years_f == yr
                if m.sum() >= MIN_YEAR:
                    self._models[int(yr)] = (
                        (_ridge_solve(Xf[m], np.sin(th)[m], self._pooled[0][1] and ALPHAS[5]),
                         self._pooled[0][1]),
                        (_ridge_solve(Xf[m], np.cos(th)[m], ALPHAS[5]),
                         self._pooled[1][1]))
        else:
            y = yv[fit_mask]
            self._pooled = fit_one(y)
            for yr in np.unique(years_f):
                m = years_f == yr
                if m.sum() >= MIN_YEAR:
                    a, sig = _cv_alpha(Xf[m], y[m])
                    self._models[int(yr)] = (_ridge_solve(Xf[m], y[m], a), sig)
        log.info("ridge[%s]: fit on %d rows, %d per-year models",
                 variable, int(fit_mask.sum()), len(self._models))

    # ---- CrossVarRegressor duck interface -----------------------------
    def gather_inputs(self, values: Dict, valid: Dict) -> np.ndarray:
        # Full-length features were prebuilt from the same dicts; append
        # the row index so predict() can route by year.
        n = len(self._X_full)
        return np.concatenate(
            [self._X_full, np.arange(n, dtype=np.float64)[:, None]], axis=-1)

    def input_available(self, valid: Dict) -> np.ndarray:
        if not self.ok:
            return np.zeros(len(self._X_full), dtype=bool)
        cov = np.zeros(len(self._X_full), dtype=np.float64)
        for v in self.input_vars:
            cov += valid[v].astype(np.float64)
        return cov / max(len(self.input_vars), 1) >= COVERAGE

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ridx = X[:, -1].astype(np.int64)
        Xp = X[:, :-1]
        years = self._years_full[ridx]
        mean = np.empty(len(Xp)); sig = np.empty(len(Xp))
        if self._circular:
            for i, yr in enumerate(years):
                (ws, ss), (wc, sc) = self._models.get(int(yr), self._pooled)
                s_, c_ = Xp[i] @ ws, Xp[i] @ wc
                mean[i] = np.rad2deg(np.arctan2(s_, c_)) % 360.0
                r = min(np.hypot(s_, c_), 1.0)
                sig[i] = np.rad2deg(np.sqrt(max(-2.0 * np.log(max(r, 1e-6)),
                                                (ss + sc) ** 2)))
        else:
            for i, yr in enumerate(years):
                w, s = self._models.get(int(yr), self._pooled)
                mean[i] = Xp[i] @ w
                sig[i] = s
        return mean, sig


def fit_station_ridge(variable, times, values, is_valid,
                      sibling_values, sibling_valid) -> Optional[_FittedRidge]:
    """Fit a ridge for ``variable`` at one station; None if infeasible."""
    sibs = sorted(sibling_values.keys())
    if not sibs:
        return None
    reg = _FittedRidge(variable, sibs, times, sibling_values,
                       sibling_valid, values, is_valid)
    return reg if reg.ok else None
