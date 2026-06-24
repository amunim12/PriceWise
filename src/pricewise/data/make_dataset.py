"""Deterministic synthetic Ames-style housing data.

The generator produces a dataframe whose columns match a curated subset of the
real Ames dataset, with a realistic (non-linear, noisy) relationship between
features and ``SalePrice``. This lets the entire pipeline run end-to-end offline
with zero credentials, and gives the model genuine signal to learn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Neighborhood -> relative price multiplier (loosely mirrors real Ames spread).
NEIGHBORHOODS: dict[str, float] = {
    "StoneBr": 1.50,
    "NridgHt": 1.45,
    "NoRidge": 1.40,
    "Somerst": 1.20,
    "Timber": 1.18,
    "CollgCr": 1.05,
    "Gilbert": 1.00,
    "NWAmes": 0.98,
    "Sawyer": 0.85,
    "BrkSide": 0.82,
    "OldTown": 0.80,
    "Edwards": 0.78,
    "IDOTRR": 0.70,
    "MeadowV": 0.68,
}

HOUSE_STYLES = ["1Story", "2Story", "1.5Fin", "SLvl", "SFoyer"]
BLDG_TYPES = ["1Fam", "TwnhsE", "Twnhs", "Duplex", "2fmCon"]
SALE_CONDITIONS = ["Normal", "Partial", "Abnorml", "Family", "Alloca", "AdjLand"]
QUALITY_LEVELS = ["Ex", "Gd", "TA", "Fa"]
QUALITY_MULTIPLIER: dict[str, float] = {"Ex": 1.25, "Gd": 1.10, "TA": 1.00, "Fa": 0.88}


def generate_synthetic(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible synthetic housing dataset.

    Args:
        n_samples: Number of rows to generate.
        seed: Seed for the random generator (fully determines the output).

    Returns:
        A dataframe with the configured feature columns plus ``SalePrice``.
    """
    rng = np.random.default_rng(seed)
    n = n_samples

    overall_qual = np.clip(rng.normal(6.1, 1.4, n).round(), 1, 10).astype(int)
    overall_cond = np.clip(rng.normal(5.5, 1.1, n).round(), 1, 9).astype(int)

    gr_liv_area = np.clip(rng.normal(1500, 480, n), 400, 4200).round().astype(int)
    total_bsmt_sf = np.clip(rng.normal(1050, 420, n), 0, 2800).round().astype(int)
    garage_area = np.clip(rng.normal(480, 200, n), 0, 1300).round().astype(int)
    garage_cars = np.clip((garage_area / 250 + rng.normal(0, 0.4, n)).round(), 0, 4).astype(int)
    lot_area = np.clip(rng.lognormal(9.1, 0.45, n), 1500, 60000).round().astype(int)

    bedrooms = np.clip(rng.normal(2.9, 0.9, n).round(), 0, 6).astype(int)
    full_bath = np.clip(rng.normal(1.6, 0.6, n).round(), 0, 4).astype(int)
    half_bath = np.clip(rng.normal(0.4, 0.5, n).round(), 0, 2).astype(int)
    tot_rms = np.clip((bedrooms + rng.normal(3.2, 1.2, n)).round(), 2, 14).astype(int)
    fireplaces = np.clip(rng.normal(0.6, 0.7, n).round(), 0, 3).astype(int)

    year_built = rng.integers(1900, 2011, n)
    remod_gap = rng.integers(0, 40, n)
    year_remod = np.minimum(year_built + remod_gap, 2010)
    yr_sold = rng.integers(2006, 2011, n)

    neighborhood = rng.choice(list(NEIGHBORHOODS), size=n)
    house_style = rng.choice(HOUSE_STYLES, size=n, p=[0.45, 0.30, 0.12, 0.08, 0.05])
    bldg_type = rng.choice(BLDG_TYPES, size=n, p=[0.78, 0.08, 0.06, 0.05, 0.03])
    exter_qual = rng.choice(QUALITY_LEVELS, size=n, p=[0.05, 0.33, 0.55, 0.07])
    kitchen_qual = rng.choice(QUALITY_LEVELS, size=n, p=[0.07, 0.40, 0.48, 0.05])
    central_air = rng.choice(["Y", "N"], size=n, p=[0.93, 0.07])
    sale_condition = rng.choice(SALE_CONDITIONS, size=n, p=[0.82, 0.08, 0.05, 0.02, 0.02, 0.01])

    df = pd.DataFrame(
        {
            "OverallQual": overall_qual,
            "OverallCond": overall_cond,
            "GrLivArea": gr_liv_area,
            "TotalBsmtSF": total_bsmt_sf,
            "GarageArea": garage_area,
            "GarageCars": garage_cars,
            "LotArea": lot_area,
            "BedroomAbvGr": bedrooms,
            "FullBath": full_bath,
            "HalfBath": half_bath,
            "TotRmsAbvGrd": tot_rms,
            "Fireplaces": fireplaces,
            "YearBuilt": year_built,
            "YearRemodAdd": year_remod,
            "YrSold": yr_sold,
            "Neighborhood": neighborhood,
            "HouseStyle": house_style,
            "BldgType": bldg_type,
            "ExterQual": exter_qual,
            "KitchenQual": kitchen_qual,
            "CentralAir": central_air,
            "SaleCondition": sale_condition,
        }
    )

    df["SalePrice"] = _price(df, rng)
    df = _inject_missing(df, rng)
    return df


def _price(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Compute a realistic, noisy SalePrice from the generated features."""
    neigh_mult = df["Neighborhood"].map(NEIGHBORHOODS).to_numpy()
    exter_mult = df["ExterQual"].map(QUALITY_MULTIPLIER).to_numpy()
    kitchen_mult = df["KitchenQual"].map(QUALITY_MULTIPLIER).to_numpy()
    air_bonus = np.where(df["CentralAir"].to_numpy() == "Y", 1.0, 0.93)

    base = (
        30_000.0
        + df["OverallQual"].to_numpy() * 17_500
        + df["OverallCond"].to_numpy() * 2_500
        + df["GrLivArea"].to_numpy() * 52
        + df["TotalBsmtSF"].to_numpy() * 24
        + df["GarageArea"].to_numpy() * 33
        + df["GarageCars"].to_numpy() * 5_500
        + df["FullBath"].to_numpy() * 7_500
        + df["HalfBath"].to_numpy() * 3_000
        + df["Fireplaces"].to_numpy() * 4_800
        + df["TotRmsAbvGrd"].to_numpy() * 1_800
        + (df["YearBuilt"].to_numpy() - 1900) * 240
        + (df["YearRemodAdd"].to_numpy() - 1900) * 130
        + np.log1p(df["LotArea"].to_numpy()) * 4_500
    )

    price = base * neigh_mult * exter_mult * kitchen_mult * air_bonus
    # Heteroscedastic, right-skewed multiplicative noise.
    noise = rng.normal(0.0, 0.09, len(df))
    price = price * np.exp(noise)
    return np.clip(price, 40_000, None).round(-2)


def _inject_missing(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Introduce a small amount of realistic missingness to exercise imputers."""
    df = df.copy()
    for col, frac in (("GarageArea", 0.03), ("LotArea", 0.02), ("KitchenQual", 0.025)):
        mask = rng.random(len(df)) < frac
        df.loc[mask, col] = np.nan
    return df
