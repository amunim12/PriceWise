"""Shared pytest fixtures.

The ``settings`` fixture points every artifact path at a per-test temp directory
and shrinks the training workload, so the full pipeline runs in seconds and never
touches the developer's real ``data/`` or ``models/`` folders.
"""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest

from pricewise.config import Settings, get_settings
from pricewise.data.make_dataset import generate_synthetic


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """A fast, fully-isolated Settings instance backed by env overrides."""
    env = {
        "PRICEWISE_PATHS__DATA_RAW": str(tmp_path / "data" / "raw"),
        "PRICEWISE_PATHS__DATA_PROCESSED": str(tmp_path / "data" / "processed"),
        "PRICEWISE_PATHS__MODELS": str(tmp_path / "models"),
        "PRICEWISE_PATHS__REPORTS": str(tmp_path / "reports"),
        "PRICEWISE_PATHS__FIGURES": str(tmp_path / "reports" / "figures"),
        "PRICEWISE_API__MODEL_PATH": str(tmp_path / "models" / "pipeline.joblib"),
        "PRICEWISE_API__METADATA_PATH": str(tmp_path / "models" / "model_card.json"),
        "PRICEWISE_MODEL__CV_FOLDS": "2",
        "PRICEWISE_MODEL__SEARCH_ITER": "3",
        "PRICEWISE_MODEL__CANDIDATES": '["linear_regression", "hist_gradient_boosting"]',
        "PRICEWISE_DATA__SYNTHETIC_N_SAMPLES": "300",
        "PRICEWISE_MLFLOW__ENABLED": "false",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


@pytest.fixture
def small_df() -> pd.DataFrame:
    """A tiny deterministic synthetic dataframe."""
    return generate_synthetic(n_samples=120, seed=7)
