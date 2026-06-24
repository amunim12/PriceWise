"""A small model zoo.

Maps a stable string name to (a) a freshly-constructed estimator and (b) a
hyperparameter search space (unprefixed — the trainer adds the pipeline prefix).
XGBoost is optional: it is only offered when the package is importable.
"""

from __future__ import annotations

from typing import Any

from sklearn.base import RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

try:  # XGBoost is an optional extra.
    from xgboost import XGBRegressor

    _HAS_XGBOOST = True
except Exception:  # noqa: BLE001 - any import failure means "unavailable"
    _HAS_XGBOOST = False


def has_xgboost() -> bool:
    """Whether XGBoost is importable in this environment."""
    return _HAS_XGBOOST


def _builders(seed: int) -> dict[str, RegressorMixin]:
    builders: dict[str, RegressorMixin] = {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(random_state=seed),
        "lasso": Lasso(random_state=seed, max_iter=10_000),
        "elastic_net": ElasticNet(random_state=seed, max_iter=10_000),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=seed),
    }
    if _HAS_XGBOOST:
        builders["xgboost"] = XGBRegressor(
            n_estimators=400,
            random_state=seed,
            tree_method="hist",
            n_jobs=-1,
            objective="reg:squarederror",
        )
    return builders


# Hyperparameter search spaces (estimator-relative; no pipeline prefix).
_SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "ridge": {"alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]},
    "lasso": {"alpha": [0.0005, 0.001, 0.01, 0.1, 1.0]},
    "elastic_net": {
        "alpha": [0.001, 0.01, 0.1, 1.0],
        "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
    },
    "random_forest": {
        "n_estimators": [200, 400, 600],
        "max_depth": [None, 10, 20, 30],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5, 1.0],
    },
    "hist_gradient_boosting": {
        "learning_rate": [0.02, 0.05, 0.1, 0.2],
        "max_depth": [None, 3, 6, 9],
        "max_leaf_nodes": [15, 31, 63],
        "l2_regularization": [0.0, 0.1, 1.0],
        "max_iter": [200, 400, 600],
    },
    "xgboost": {
        "n_estimators": [300, 500, 800],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.02, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    },
}


def available_models(candidates: list[str]) -> list[str]:
    """Filter requested candidates to those actually constructable here."""
    builders = _builders(seed=0)
    return [name for name in candidates if name in builders]


def build_estimator(name: str, seed: int) -> RegressorMixin:
    """Construct a fresh estimator by name."""
    builders = _builders(seed)
    if name not in builders:
        raise KeyError(f"Unknown or unavailable model: {name!r}. Have: {list(builders)}")
    return builders[name]


def search_space(name: str) -> dict[str, list[Any]]:
    """Return the (possibly empty) hyperparameter search space for a model."""
    return _SEARCH_SPACES.get(name, {})
