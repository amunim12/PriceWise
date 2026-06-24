"""Interactive Streamlit dashboard.

Run with ``pricewise dashboard`` (or ``streamlit run src/pricewise/dashboard/app.py``).
Lets a user dial in property features and see the predicted price, alongside the
model's evaluation figures and metrics.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from pricewise.config import get_settings
from pricewise.data.make_dataset import (
    BLDG_TYPES,
    HOUSE_STYLES,
    NEIGHBORHOODS,
    QUALITY_LEVELS,
    SALE_CONDITIONS,
)
from pricewise.models.predict import ModelNotTrainedError, load_model, predict_records


@st.cache_resource
def _load() -> tuple[Any, dict[str, Any]]:
    return load_model(get_settings())


def _sidebar_inputs() -> dict[str, Any]:
    st.sidebar.header("Property features")
    return {
        "OverallQual": st.sidebar.slider("Overall quality", 1, 10, 7),
        "OverallCond": st.sidebar.slider("Overall condition", 1, 10, 5),
        "GrLivArea": st.sidebar.number_input("Above-grade living area (sq ft)", 300, 6000, 1800),
        "TotalBsmtSF": st.sidebar.number_input("Basement area (sq ft)", 0, 4000, 1000),
        "GarageArea": st.sidebar.number_input("Garage area (sq ft)", 0, 1500, 480),
        "GarageCars": st.sidebar.slider("Garage cars", 0, 4, 2),
        "LotArea": st.sidebar.number_input("Lot area (sq ft)", 1000, 80000, 9600),
        "BedroomAbvGr": st.sidebar.slider("Bedrooms", 0, 8, 3),
        "FullBath": st.sidebar.slider("Full baths", 0, 4, 2),
        "HalfBath": st.sidebar.slider("Half baths", 0, 3, 1),
        "TotRmsAbvGrd": st.sidebar.slider("Total rooms above grade", 2, 15, 7),
        "Fireplaces": st.sidebar.slider("Fireplaces", 0, 4, 1),
        "YearBuilt": st.sidebar.number_input("Year built", 1880, 2024, 2003),
        "YearRemodAdd": st.sidebar.number_input("Year remodeled", 1880, 2024, 2004),
        "YrSold": st.sidebar.number_input("Year sold", 2006, 2024, 2008),
        "Neighborhood": st.sidebar.selectbox("Neighborhood", sorted(NEIGHBORHOODS)),
        "HouseStyle": st.sidebar.selectbox("House style", HOUSE_STYLES),
        "BldgType": st.sidebar.selectbox("Building type", BLDG_TYPES),
        "ExterQual": st.sidebar.selectbox("Exterior quality", QUALITY_LEVELS, index=1),
        "KitchenQual": st.sidebar.selectbox("Kitchen quality", QUALITY_LEVELS, index=1),
        "CentralAir": st.sidebar.selectbox("Central air", ["Y", "N"]),
        "SaleCondition": st.sidebar.selectbox("Sale condition", SALE_CONDITIONS),
    }


def main() -> None:
    st.set_page_config(page_title="PriceWise", page_icon="🏠", layout="wide")
    st.title("🏠 PriceWise — House Price Predictor")

    settings = get_settings()
    try:
        pipeline, card = _load()
    except ModelNotTrainedError:
        st.error("No trained model found. Run `pricewise train` first, then reload.")
        st.stop()

    features = _sidebar_inputs()

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Prediction")
        [price] = predict_records(features, settings, pipeline=pipeline)
        st.metric("Estimated SalePrice", f"${price:,.0f}")
        st.caption(f"Model: **{card.get('best_model', 'unknown')}**")

    with right:
        st.subheader("Model performance (holdout)")
        metrics = card.get("holdout_metrics", {})
        if metrics:
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE", f"${metrics['mae']:,.0f}")
            c2.metric("RMSE", f"${metrics['rmse']:,.0f}")
            c3.metric("R²", f"{metrics['r2']:.3f}")

    st.divider()
    st.subheader("Diagnostics")
    figdir = settings.paths.figures
    figures = {
        "Predicted vs Actual": figdir / "predicted_vs_actual.png",
        "Residuals": figdir / "residuals.png",
        "Feature importance": figdir / "feature_importance.png",
        "Model comparison": figdir / "model_comparison.png",
    }
    cols = st.columns(2)
    for i, (caption, path) in enumerate(figures.items()):
        if path.exists():
            cols[i % 2].image(str(path), caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()
