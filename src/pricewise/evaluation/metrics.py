"""Regression evaluation metrics.

The task requires MAE and RMSE; R² and MAPE are included for additional context.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute MAE, RMSE, R², and MAPE (%) for predicted vs actual prices.

    Args:
        y_true: Ground-truth target values.
        y_pred: Model predictions.

    Returns:
        Mapping with keys ``mae``, ``rmse``, ``r2``, ``mape`` (all floats).
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
        "mape": float(mean_absolute_percentage_error(y_true_arr, y_pred_arr) * 100.0),
    }
