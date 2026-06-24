"""Feature engineering + preprocessing, expressed as composable sklearn steps.

Two pieces:

* :class:`FeatureEngineer` — a stateless transformer that derives domain features
  (total square footage, house age, bath count, boolean amenity flags, ...).
* :func:`build_preprocessor` — a :class:`~sklearn.compose.ColumnTransformer` that
  imputes + scales numeric columns and imputes + one-hot-encodes categoricals.

Both are designed to live *inside* the model pipeline so that every transform is
fit only on training folds — eliminating leakage and train/serve skew.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.impute import SimpleImputer  # isort: skip  (grouped with sklearn)

from pricewise.config import Settings


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive domain-specific features from the raw housing columns.

    Stateless (``fit`` is a no-op): the transform is a pure function of each row,
    so it is safe to apply identically to train, test, and live requests.
    """

    # Raw columns this transformer reads; used to validate inputs early.
    REQUIRED = (
        "GrLivArea",
        "TotalBsmtSF",
        "FullBath",
        "HalfBath",
        "YearBuilt",
        "YearRemodAdd",
        "YrSold",
        "GarageArea",
        "Fireplaces",
        "OverallQual",
        "OverallCond",
    )

    def fit(self, X: pd.DataFrame, y: object = None) -> FeatureEngineer:  # noqa: ARG002
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        df["TotalSF"] = df["GrLivArea"].fillna(0) + df["TotalBsmtSF"].fillna(0)
        df["TotalBath"] = df["FullBath"].fillna(0) + 0.5 * df["HalfBath"].fillna(0)
        df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
        df["SinceRemodel"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
        df["IsRemodeled"] = (df["YearRemodAdd"] > df["YearBuilt"]).astype(int)
        df["QualityScore"] = df["OverallQual"] * df["OverallCond"]
        df["HasGarage"] = (df["GarageArea"].fillna(0) > 0).astype(int)
        df["HasFireplace"] = (df["Fireplaces"].fillna(0) > 0).astype(int)
        df["HasBasement"] = (df["TotalBsmtSF"].fillna(0) > 0).astype(int)

        return df

    def get_feature_names_out(self, input_features: object = None) -> object:
        # Names are resolved downstream by the ColumnTransformer's selectors.
        raise NotImplementedError


def build_preprocessor() -> ColumnTransformer:
    """Build the impute/scale/encode column transformer.

    Column selection is by dtype *after* feature engineering, so newly derived
    numeric columns are handled automatically without hard-coded name lists.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, make_column_selector(dtype_include="number")),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(dtype_include=["object", "category"]),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_feature_pipeline() -> Pipeline:
    """Feature engineering followed by preprocessing (no estimator attached)."""
    return Pipeline(
        steps=[
            ("engineer", FeatureEngineer()),
            ("preprocess", build_preprocessor()),
        ]
    )


def split_features_target(df: pd.DataFrame, settings: Settings) -> tuple[pd.DataFrame, pd.Series]:
    """Split a raw dataframe into the model input matrix X and target y."""
    target = settings.data.target
    if target not in df.columns:
        raise KeyError(f"Target column {target!r} not found in data.")
    feature_cols = settings.features.all
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected feature columns: {missing}")
    X = df.loc[:, feature_cols].copy()
    y = df[target].copy()
    return X, y
