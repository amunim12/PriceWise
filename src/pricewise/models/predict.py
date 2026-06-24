"""Load a trained pipeline and produce predictions.

This is the single prediction code path shared by the CLI, the API, and the
dashboard, so behavior is identical everywhere.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pricewise.config import Settings
from pricewise.logging_conf import get_logger

log = get_logger(__name__)


class ModelNotTrainedError(RuntimeError):
    """Raised when prediction is attempted before a model has been trained."""


def load_model(settings: Settings) -> tuple[Any, dict[str, Any]]:
    """Load the persisted pipeline and its model card.

    Raises:
        ModelNotTrainedError: If no serialized model exists yet.
    """
    if not settings.api.model_path.exists():
        raise ModelNotTrainedError(
            f"No trained model at {settings.api.model_path}. "
            "Run `pricewise train` (or `make train`) first."
        )
    # Security note: this deserializes a model artifact that *this project*
    # produced via `pricewise train` and wrote to its own models/ directory. It
    # is a trusted, locally-generated file, not untrusted external input. Never
    # point model_path at a file from an untrusted source (pickle/joblib can
    # execute arbitrary code on load).
    pipeline = joblib.load(settings.api.model_path)
    card: dict[str, Any] = {}
    if settings.api.metadata_path.exists():
        card = json.loads(settings.api.metadata_path.read_text(encoding="utf-8"))
    return pipeline, card


def predict_frame(pipeline: Any, X: pd.DataFrame) -> np.ndarray:
    """Predict prices for a dataframe of raw features."""
    return np.asarray(pipeline.predict(X), dtype=float)


def predict_records(
    records: dict[str, Any] | list[dict[str, Any]],
    settings: Settings,
    pipeline: Any | None = None,
) -> list[float]:
    """Predict prices from one or more raw feature dictionaries.

    Missing feature columns are filled with NaN and handled by the pipeline's
    imputers, so partial inputs still produce a prediction.
    """
    if pipeline is None:
        pipeline, _ = load_model(settings)
    if isinstance(records, dict):
        records = [records]

    X = pd.DataFrame.from_records(records)
    for column in settings.features.all:
        if column not in X.columns:
            X[column] = np.nan
    X = X.loc[:, settings.features.all]

    return [float(value) for value in predict_frame(pipeline, X)]
