"""Tests for feature engineering and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricewise.config import Settings
from pricewise.features.build_features import (
    FeatureEngineer,
    build_feature_pipeline,
    split_features_target,
)


def test_feature_engineer_adds_expected_columns(small_df: pd.DataFrame) -> None:
    out = FeatureEngineer().fit_transform(small_df)
    for col in ("TotalSF", "TotalBath", "HouseAge", "QualityScore", "HasGarage"):
        assert col in out.columns


def test_feature_engineer_values_are_correct() -> None:
    df = pd.DataFrame(
        {
            "GrLivArea": [1000],
            "TotalBsmtSF": [500],
            "FullBath": [2],
            "HalfBath": [1],
            "YearBuilt": [2000],
            "YearRemodAdd": [2010],
            "YrSold": [2012],
            "GarageArea": [400],
            "Fireplaces": [0],
            "OverallQual": [7],
            "OverallCond": [5],
        }
    )
    out = FeatureEngineer().transform(df)
    assert out.loc[0, "TotalSF"] == 1500
    assert out.loc[0, "TotalBath"] == 2.5
    assert out.loc[0, "HouseAge"] == 12
    assert out.loc[0, "IsRemodeled"] == 1
    assert out.loc[0, "HasFireplace"] == 0
    assert out.loc[0, "QualityScore"] == 35


def test_pipeline_imputes_missing_and_outputs_finite(small_df: pd.DataFrame) -> None:
    df = small_df.copy()
    df.loc[df.index[:10], "GarageArea"] = np.nan
    X = df.drop(columns=["SalePrice"])
    transformed = build_feature_pipeline().fit_transform(X)
    assert transformed.shape[0] == len(df)
    assert np.isfinite(np.asarray(transformed, dtype=float)).all()


def test_split_features_target_raises_on_missing_target(
    settings: Settings, small_df: pd.DataFrame
) -> None:
    with pytest.raises(KeyError):
        split_features_target(small_df.drop(columns=["SalePrice"]), settings)
