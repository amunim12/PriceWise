"""Diagnostic plots saved as publication-quality PNGs.

All figures use a non-interactive backend so they render identically in CLI runs,
CI, and containers. Each function returns the path it wrote.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")  # headless-safe; must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from numpy.typing import ArrayLike
from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve

from pricewise.config import Settings
from pricewise.logging_conf import get_logger

if TYPE_CHECKING:
    from pricewise.models.train import TrainResult

log = get_logger(__name__)

_DPI = 120


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")


def _money(value: float, _pos: float | None = None) -> str:
    return f"${value:,.0f}"


def _money_fmt() -> FuncFormatter:
    """A fresh currency tick formatter (one per axis to avoid shared state)."""
    return FuncFormatter(_money)


def plot_predicted_vs_actual(y_true: ArrayLike, y_pred: ArrayLike, path: Path) -> Path:
    """Scatter of predicted vs actual prices with a 45° reference line."""
    _style()
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.45, edgecolor="none", s=28)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "--", color="crimson", lw=2, label="Perfect prediction")
    ax.set_xlabel("Actual SalePrice")
    ax.set_ylabel("Predicted SalePrice")
    ax.set_title("Predicted vs Actual House Prices")
    ax.xaxis.set_major_formatter(_money_fmt())
    ax.yaxis.set_major_formatter(_money_fmt())
    ax.legend()
    return _save(fig, path)


def plot_residuals(y_true: ArrayLike, y_pred: ArrayLike, path: Path) -> Path:
    """Residuals (actual - predicted) versus predicted price."""
    _style()
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, alpha=0.45, edgecolor="none", s=28)
    ax.axhline(0.0, color="crimson", ls="--", lw=2)
    ax.set_xlabel("Predicted SalePrice")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title("Residuals vs Predicted")
    ax.xaxis.set_major_formatter(_money_fmt())
    ax.yaxis.set_major_formatter(_money_fmt())
    return _save(fig, path)


def plot_residual_distribution(y_true: ArrayLike, y_pred: ArrayLike, path: Path) -> Path:
    """Histogram + KDE of residuals to check for bias and normality."""
    _style()
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(residuals, kde=True, ax=ax, bins=40)
    ax.axvline(0.0, color="crimson", ls="--", lw=2)
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_title("Residual Distribution")
    ax.xaxis.set_major_formatter(_money_fmt())
    return _save(fig, path)


def plot_model_comparison(leaderboard: pd.DataFrame, path: Path) -> Path:
    """Horizontal bar chart of cross-validated RMSE per candidate model."""
    _style()
    data = leaderboard.sort_values("cv_rmse_mean", ascending=False)

    fig, ax = plt.subplots(figsize=(9, max(3, 0.6 * len(data) + 1)))
    ax.barh(data["model"], data["cv_rmse_mean"], xerr=data["cv_rmse_std"], color="steelblue")
    ax.set_xlabel("Cross-validated RMSE (lower is better)")
    ax.set_title("Model Comparison")
    ax.xaxis.set_major_formatter(_money_fmt())
    return _save(fig, path)


def plot_feature_importance(
    pipeline: Any,
    X: pd.DataFrame,
    y: ArrayLike,
    path: Path,
    settings: Settings,
    top_n: int = 15,
) -> Path:
    """Permutation importance over the raw input features (model-agnostic)."""
    _style()
    result = permutation_importance(
        pipeline, X, y, n_repeats=10, random_state=settings.seed, scoring="r2"
    )
    importances = (
        pd.DataFrame({"feature": X.columns, "importance": result.importances_mean})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .sort_values("importance")
    )

    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(importances) + 1)))
    ax.barh(importances["feature"], importances["importance"], color="seagreen")
    ax.set_xlabel("Permutation importance (mean R² drop)")
    ax.set_title("Top Feature Importances")
    return _save(fig, path)


def plot_learning_curve(
    pipeline: Any, X: pd.DataFrame, y: ArrayLike, path: Path, settings: Settings
) -> Path:
    """Train vs validation RMSE as a function of training-set size."""
    _style()
    sizes, train_scores, val_scores = learning_curve(
        pipeline,
        X,
        y,
        cv=min(settings.model.cv_folds, 5),
        scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.15, 1.0, 5),
        random_state=settings.seed,
    )
    train_rmse = -train_scores.mean(axis=1)
    val_rmse = -val_scores.mean(axis=1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(sizes, train_rmse, "o-", label="Training RMSE")
    ax.plot(sizes, val_rmse, "o-", label="Validation RMSE")
    ax.set_xlabel("Training examples")
    ax.set_ylabel("RMSE")
    ax.set_title("Learning Curve")
    ax.yaxis.set_major_formatter(_money_fmt())
    ax.legend()
    return _save(fig, path)


def generate_all(result: TrainResult, settings: Settings) -> list[Path]:
    """Produce the full diagnostic figure set for a training run."""
    figdir = settings.paths.figures
    figdir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_predicted_vs_actual(result.y_test, result.y_pred, figdir / "predicted_vs_actual.png"),
        plot_residuals(result.y_test, result.y_pred, figdir / "residuals.png"),
        plot_residual_distribution(
            result.y_test, result.y_pred, figdir / "residual_distribution.png"
        ),
        plot_model_comparison(result.leaderboard, figdir / "model_comparison.png"),
        plot_feature_importance(
            result.pipeline,
            result.X_test,
            result.y_test,
            figdir / "feature_importance.png",
            settings,
        ),
    ]
    try:
        paths.append(
            plot_learning_curve(
                result.pipeline,
                result.X_test,
                result.y_test,
                figdir / "learning_curve.png",
                settings,
            )
        )
    except Exception as exc:  # noqa: BLE001 - learning curve is a nice-to-have
        log.warning("Skipped learning curve (%s).", exc)

    log.info("Saved %d figures to %s", len(paths), figdir)
    return paths


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return path
