"""Tests for synthetic data generation and acquisition."""

from __future__ import annotations

import pandas as pd

from pricewise.config import Settings
from pricewise.data.download import get_raw_data
from pricewise.data.make_dataset import generate_synthetic


def test_synthetic_is_deterministic() -> None:
    a = generate_synthetic(n_samples=200, seed=123)
    b = generate_synthetic(n_samples=200, seed=123)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_has_expected_schema_and_target() -> None:
    df = generate_synthetic(n_samples=50, seed=1)
    assert "SalePrice" in df.columns
    assert (df["SalePrice"] > 0).all()
    # A handful of the curated Ames columns must be present.
    for col in ("GrLivArea", "BedroomAbvGr", "Neighborhood", "OverallQual"):
        assert col in df.columns


def test_synthetic_injects_some_missing_values() -> None:
    df = generate_synthetic(n_samples=1000, seed=2)
    assert df["GarageArea"].isna().any()
    assert df["KitchenQual"].isna().any()


def test_get_raw_data_writes_and_caches(settings: Settings) -> None:
    df = get_raw_data(settings, force_synthetic=True)
    assert settings.raw_data_path.exists()
    assert len(df) == settings.data.synthetic_n_samples

    # Second call should hit the on-disk cache and return identical content.
    cached = get_raw_data(settings, force_synthetic=True)
    pd.testing.assert_frame_equal(df, cached)
