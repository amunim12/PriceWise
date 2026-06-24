"""Tests for regression metrics."""

from __future__ import annotations

import numpy as np

from pricewise.evaluation.metrics import regression_metrics


def test_perfect_prediction() -> None:
    y = np.array([100.0, 200.0, 300.0])
    m = regression_metrics(y, y)
    assert m["mae"] == 0.0
    assert m["rmse"] == 0.0
    assert m["r2"] == 1.0
    assert m["mape"] == 0.0


def test_known_values() -> None:
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 330.0, 360.0])
    m = regression_metrics(y_true, y_pred)
    # Errors: 10, 10, 30, 40 -> MAE = 22.5
    assert m["mae"] == 22.5
    # RMSE = sqrt((100 + 100 + 900 + 1600) / 4) = sqrt(675)
    assert m["rmse"] == np.sqrt(675.0)
    assert 0.0 <= m["r2"] <= 1.0
    assert m["mape"] > 0.0
