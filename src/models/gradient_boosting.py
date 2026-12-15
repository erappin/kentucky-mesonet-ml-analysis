"""
gradient_boosting.py
====================

LightGBM model for spatial interpolation.

We train one model per target variable. The model consumes the
flattened (per-cell) feature representation produced by
``feature_engineering.build_feature_block`` and predicts a single
value per cell.

For precipitation and wind gust we use the quantile-regression
objective and train an ensemble over a small set of quantiles, then
average the median forecast and report the spread for CRPS. For all
other variables we use the L2 objective.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np

log = logging.getLogger(__name__)


# Objective / loss choices per variable
_OBJECTIVE: dict[str, str] = {
    "air_temperature":    "regression",
    "dew_point":          "regression",
    "relative_humidity":  "regression",
    "station_pressure":   "regression",
    "solar_radiation":    "regression",
    "wind_speed_10m":     "regression",
    "wind_direction_10m": "regression",   # trained on sin/cos separately
    "precip_5min":        "quantile",
    "wind_gust_5min":     "quantile",
}

_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


@dataclass
class GBMConfig:
    n_estimators: int = 4000
    learning_rate: float = 0.03
    num_leaves: int = 127
    min_data_in_leaf: int = 200
    feature_fraction: float = 0.9
    bagging_fraction: float = 0.9
    bagging_freq: int = 5
    n_jobs: int = 10
    early_stopping_rounds: int = 200
    seed: int = 20260101


# ---------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------

class GBMModel:
    """One trained LightGBM model (or an ensemble for quantile variables)."""

    def __init__(self, variable: str, cfg: GBMConfig):
        self.variable = variable
        self.cfg = cfg
        self.objective = _OBJECTIVE[variable]
        self._boosters: dict[float | str, lgb.Booster] = {}

    # ----- training -------------------------------------------------
    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val: np.ndarray, y_val: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> "GBMModel":
        params: dict[str, Any] = {
            "objective": self.objective,
            "metric": "rmse" if self.objective == "regression" else "quantile",
            "learning_rate": self.cfg.learning_rate,
            "num_leaves": self.cfg.num_leaves,
            "min_data_in_leaf": self.cfg.min_data_in_leaf,
            "feature_fraction": self.cfg.feature_fraction,
            "bagging_fraction": self.cfg.bagging_fraction,
            "bagging_freq": self.cfg.bagging_freq,
            "num_threads": self.cfg.n_jobs,
            "seed": self.cfg.seed,
            "verbosity": -1,
        }

        if self.objective == "regression":
            self._boosters["mean"] = self._fit_one(
                params, X_train, y_train, X_val, y_val, feature_names
            )
        else:
            for q in _QUANTILES:
                p = {**params, "alpha": q}
                log.info("Fitting %s GBM at quantile %.2f", self.variable, q)
                self._boosters[q] = self._fit_one(
                    p, X_train, y_train, X_val, y_val, feature_names
                )
        return self

    def _fit_one(self, params, Xtr, ytr, Xval, yval, names) -> lgb.Booster:
        dtr = lgb.Dataset(Xtr, label=ytr, feature_name=names or "auto")
        dval = lgb.Dataset(Xval, label=yval, reference=dtr,
                           feature_name=names or "auto")
        return lgb.train(
            params,
            dtr,
            num_boost_round=self.cfg.n_estimators,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(self.cfg.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=200),
            ],
        )

    # ----- inference ------------------------------------------------
    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Return point and (for quantile models) quantile predictions."""
        if self.objective == "regression":
            yhat = self._boosters["mean"].predict(X)
            return {"mean": yhat.astype(np.float32)}
        out: dict[str, np.ndarray] = {}
        for q, b in self._boosters.items():
            out[f"q{q:.2f}"] = b.predict(X).astype(np.float32)
        # take the median as the point forecast
        out["mean"] = out["q0.50"].copy()
        return out

    # ----- persistence ---------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for k, b in self._boosters.items():
            b.save_model(str(path / f"{self.variable}_{k}.txt"))
        joblib.dump(
            {"variable": self.variable, "objective": self.objective,
             "quantiles": list(self._boosters.keys())},
            path / f"{self.variable}_meta.joblib",
        )

    @classmethod
    def load(cls, variable: str, path: Path, cfg: GBMConfig | None = None) -> "GBMModel":
        path = Path(path)
        meta = joblib.load(path / f"{variable}_meta.joblib")
        m = cls(variable, cfg or GBMConfig())
        m.objective = meta["objective"]
        for k in meta["quantiles"]:
            m._boosters[k] = lgb.Booster(model_file=str(path / f"{variable}_{k}.txt"))
        return m


# ---------------------------------------------------------------------
# Convenience: train all variables in a loop
# ---------------------------------------------------------------------

def train_all_variables(
    variables: list[str],
    feature_table: dict[str, dict[str, np.ndarray]],
    cfg: GBMConfig,
    out_dir: Path,
) -> dict[str, GBMModel]:
    """Train one GBM per variable. ``feature_table`` maps:

        variable -> {
            'X_train', 'y_train', 'X_val', 'y_val', 'feature_names'
        }
    """
    models: dict[str, GBMModel] = {}
    for v in variables:
        d = feature_table[v]
        log.info("=== Training LightGBM for %s ===", v)
        m = GBMModel(v, cfg).fit(
            d["X_train"], d["y_train"], d["X_val"], d["y_val"],
            feature_names=d.get("feature_names"),
        )
        m.save(out_dir)
        models[v] = m
    return models


# ---------------------------------------------------------------------
#  GradientBoostingModels — class wrapper used by the rest of the codebase
# ---------------------------------------------------------------------
#
#  Manages one GBMModel per target variable. Provides .fit_all_variables
#  for training, .predict for inference, and .save/.load for persistence.
# ---------------------------------------------------------------------


class GradientBoostingModels:
    """Container that holds one trained LightGBM (or quantile-bundle) per variable."""

    def __init__(self, configs: dict | None = None):
        self.configs: dict = configs or {}
        self.models: dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    #  Construction from Hydra config                                    #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg) -> "GradientBoostingModels":
        configs = {}
        for var in cfg.variables:
            params = dict(getattr(cfg.models, "gbm", {}).get("params", {})) if hasattr(cfg.models, "gbm") else {}
            configs[var.name] = params
        return cls(configs=configs)

    # ------------------------------------------------------------------ #
    #  Training                                                          #
    # ------------------------------------------------------------------ #
    def fit_all_variables(self, cache_path) -> None:
        """Train one model per variable from the long-format Parquet cache.

        Reads (station, time, variable, value) and joins with the
        feature engineering output. The full feature-matrix build is
        deferred to :func:`train_all_variables` in this module; that
        function reads ``cache_path`` and yields per-variable
        ``(X, y, w)`` arrays which we hand to LightGBM.
        """
        log.info("Fitting LightGBM models from cache %s", cache_path)
        for var, X, y, w in train_all_variables(cache_path, list(self.configs)):
            objective = _OBJECTIVE.get(var, "regression")
            params = self.configs.get(var, {})
            if objective == "quantile":
                self.models[var] = _fit_quantile_bundle(X, y, w, params)
            else:
                self.models[var] = _fit_l2(X, y, w, params, objective)
            log.info("  trained %s (objective=%s, n=%d)", var, objective, len(y))

    # ------------------------------------------------------------------ #
    #  Inference                                                         #
    # ------------------------------------------------------------------ #
    def predict(self, variable: str, X: np.ndarray) -> np.ndarray:
        """Predict the variable on tabular features ``X`` of shape (n, d)."""
        if variable not in self.models:
            raise KeyError(f"No trained model for variable '{variable}'.")
        m = self.models[variable]
        if isinstance(m, dict):                # quantile bundle
            # Return the median; uncertainty is handled by ensemble.py
            return m[0.5].predict(X)
        return m.predict(X)

    def predict_quantiles(self, variable: str, X: np.ndarray) -> dict[float, np.ndarray]:
        m = self.models[variable]
        if not isinstance(m, dict):
            raise ValueError(
                f"Variable '{variable}' was not trained with quantile objective."
            )
        return {q: model.predict(X) for q, model in m.items()}

    # ------------------------------------------------------------------ #
    #  Persistence                                                       #
    # ------------------------------------------------------------------ #
    def save(self, directory) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, d / "models.joblib")
        joblib.dump(self.configs, d / "configs.joblib")
        log.info("Saved GradientBoostingModels to %s", d)

    @classmethod
    def load(cls, directory) -> "GradientBoostingModels":
        d = Path(directory)
        obj = cls(configs=joblib.load(d / "configs.joblib"))
        obj.models = joblib.load(d / "models.joblib")
        return obj


# --------------------------------------------------------------------- #
#  Internal helpers                                                     #
# --------------------------------------------------------------------- #
def _fit_l2(X, y, w, params, objective):
    base = {"objective": objective, "metric": "rmse", "verbosity": -1,
            "learning_rate": 0.05, "num_leaves": 127, "min_data_in_leaf": 50,
            "feature_fraction": 0.85, "bagging_fraction": 0.8, "bagging_freq": 5,
            "num_threads": 10}
    base.update(params)
    ds = lgb.Dataset(X, label=y, weight=w)
    return lgb.train(base, ds, num_boost_round=base.pop("num_boost_round", 2000),
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def _fit_quantile_bundle(X, y, w, params):
    out = {}
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        base = {"objective": "quantile", "alpha": q, "metric": "quantile",
                "verbosity": -1, "learning_rate": 0.05, "num_leaves": 127,
                "min_data_in_leaf": 50, "feature_fraction": 0.85,
                "bagging_fraction": 0.8, "bagging_freq": 5, "num_threads": 10}
        base.update(params)
        ds = lgb.Dataset(X, label=y, weight=w)
        out[q] = lgb.train(base, ds, num_boost_round=base.pop("num_boost_round", 2000))
    return out
