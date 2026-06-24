"""Training orchestrator: compare models, tune the winner, evaluate, persist.

Workflow:

1. Acquire data and carve out a held-out test set.
2. Cross-validate every available candidate on the training split (RMSE).
3. Select the best model and tune it with ``RandomizedSearchCV``.
4. Evaluate the tuned model on the untouched test set (MAE / RMSE / R² / MAPE).
5. Persist the fitted pipeline + a JSON model card, and log to MLflow.

Everything (feature engineering, preprocessing, target transform) lives inside a
single sklearn estimator, so cross-validation is leakage-free and the saved
artifact is fully self-contained.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from pricewise.config import Settings
from pricewise.data.download import get_raw_data
from pricewise.evaluation.metrics import regression_metrics
from pricewise.features.build_features import build_feature_pipeline, split_features_target
from pricewise.logging_conf import get_logger
from pricewise.models import registry
from pricewise.utils import dataframe_hash, library_versions, set_global_seed

log = get_logger(__name__)


@dataclass
class TrainResult:
    """Everything a caller needs to report on or visualize a training run."""

    best_model: str
    best_params: dict[str, Any]
    leaderboard: pd.DataFrame
    metrics: dict[str, float]
    model_card: dict[str, Any]
    pipeline: Pipeline | TransformedTargetRegressor
    X_test: pd.DataFrame
    y_test: pd.Series
    y_pred: np.ndarray


def build_pipeline(name: str, settings: Settings) -> Pipeline | TransformedTargetRegressor:
    """Assemble feature pipeline + estimator, optionally with a log-target wrap."""
    estimator = Pipeline(
        steps=[
            ("features", build_feature_pipeline()),
            ("model", registry.build_estimator(name, settings.seed)),
        ]
    )
    if settings.model.log_target:
        return TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    return estimator


def _param_prefix(settings: Settings) -> str:
    """Pipeline path to the estimator's hyperparameters."""
    return "regressor__model__" if settings.model.log_target else "model__"


def _cv_rmse(
    estimator: object, X: pd.DataFrame, y: pd.Series, settings: Settings
) -> tuple[float, float]:
    """Return (mean, std) cross-validated RMSE on the original price scale."""
    cv = KFold(n_splits=settings.model.cv_folds, shuffle=True, random_state=settings.seed)
    scores = cross_val_score(estimator, X, y, scoring=settings.model.scoring, cv=cv)
    rmse = -scores  # neg_root_mean_squared_error -> positive RMSE
    return float(rmse.mean()), float(rmse.std())


def _tune(
    name: str, X: pd.DataFrame, y: pd.Series, settings: Settings
) -> tuple[Pipeline | TransformedTargetRegressor, dict[str, Any]]:
    """Fit the winning model, running a randomized search when it has a space."""
    estimator = build_pipeline(name, settings)
    space = registry.search_space(name)

    if not space:
        estimator.fit(X, y)
        return estimator, {}

    prefix = _param_prefix(settings)
    distributions = {f"{prefix}{key}": values for key, values in space.items()}
    cv = KFold(n_splits=settings.model.cv_folds, shuffle=True, random_state=settings.seed)
    search = RandomizedSearchCV(
        estimator,
        distributions,
        n_iter=settings.model.search_iter,
        scoring=settings.model.scoring,
        cv=cv,
        random_state=settings.seed,
        refit=True,
    )
    search.fit(X, y)
    best_params = {k.removeprefix(prefix): v for k, v in search.best_params_.items()}
    log.info("Tuned %s: CV RMSE=%.2f, params=%s", name, -search.best_score_, best_params)
    return search.best_estimator_, best_params


def train(
    settings: Settings,
    df: pd.DataFrame | None = None,
    *,
    force_synthetic: bool = False,
) -> TrainResult:
    """Run the full train/select/tune/evaluate/persist workflow."""
    set_global_seed(settings.seed)
    settings.ensure_dirs()

    if df is None:
        df = get_raw_data(settings, force_synthetic=force_synthetic)

    X, y = split_features_target(df, settings)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings.data.test_size, random_state=settings.seed
    )

    candidates = registry.available_models(settings.model.candidates)
    if not candidates:
        raise ValueError("No usable models in config 'model.candidates'.")
    log.info("Comparing %d models with %d-fold CV.", len(candidates), settings.model.cv_folds)

    rows: list[dict[str, Any]] = []
    for name in candidates:
        mean_rmse, std_rmse = _cv_rmse(build_pipeline(name, settings), X_train, y_train, settings)
        rows.append({"model": name, "cv_rmse_mean": mean_rmse, "cv_rmse_std": std_rmse})
        log.info("  %-22s CV RMSE = %12.2f (+/- %.2f)", name, mean_rmse, std_rmse)

    leaderboard = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    best_name = str(leaderboard.iloc[0]["model"])
    log.info("Winner: %s", best_name)

    pipeline, best_params = _tune(best_name, X_train, y_train, settings)

    y_pred = np.asarray(pipeline.predict(X_test))
    metrics = regression_metrics(y_test, y_pred)
    log.info(
        "Holdout: MAE=%.0f  RMSE=%.0f  R2=%.4f  MAPE=%.2f%%",
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
        metrics["mape"],
    )

    model_card = _build_model_card(
        best_name, best_params, leaderboard, metrics, len(X_train), len(X_test), df, settings
    )
    _persist(pipeline, model_card, settings)
    _log_to_mlflow(best_name, best_params, metrics, settings)

    return TrainResult(
        best_model=best_name,
        best_params=best_params,
        leaderboard=leaderboard,
        metrics=metrics,
        model_card=model_card,
        pipeline=pipeline,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred,
    )


def _build_model_card(
    best_name: str,
    best_params: dict[str, Any],
    leaderboard: pd.DataFrame,
    metrics: dict[str, float],
    n_train: int,
    n_test: int,
    df: pd.DataFrame,
    settings: Settings,
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "best_model": best_name,
        "best_params": best_params,
        "cv_leaderboard": leaderboard.to_dict("records"),
        "holdout_metrics": metrics,
        "n_train": n_train,
        "n_test": n_test,
        "target": settings.data.target,
        "numeric_features": settings.features.numeric,
        "categorical_features": settings.features.categorical,
        "log_target": settings.model.log_target,
        "seed": settings.seed,
        "data_hash": dataframe_hash(df),
        "library_versions": library_versions(),
    }


def _persist(estimator: object, model_card: dict[str, Any], settings: Settings) -> None:
    settings.paths.models.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, settings.api.model_path)
    settings.api.metadata_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    log.info("Saved model -> %s", settings.api.model_path)
    log.info("Saved model card -> %s", settings.api.metadata_path)


def _log_to_mlflow(
    best_name: str, best_params: dict[str, Any], metrics: dict[str, float], settings: Settings
) -> None:
    if not settings.mlflow.enabled:
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        mlflow.set_experiment(settings.mlflow.experiment_name)
        with mlflow.start_run(run_name=best_name):
            mlflow.log_param("model", best_name)
            mlflow.log_param("log_target", settings.model.log_target)
            mlflow.log_params({f"hp_{k}": v for k, v in best_params.items()})
            mlflow.log_metrics(metrics)
            if settings.api.metadata_path.exists():
                mlflow.log_artifact(str(settings.api.metadata_path))
        log.info("Logged run to MLflow (%s).", settings.mlflow.tracking_uri)
    except Exception as exc:  # noqa: BLE001 - tracking must never break training
        log.warning("MLflow logging skipped (%s).", exc)
