"""FastAPI service exposing the trained model.

Endpoints:
    GET  /health      liveness + whether a model is loaded
    GET  /model-info  the model card (best model, metrics, features)
    POST /predict     score a single house
    POST /predict/batch  score many houses

The model is loaded once at startup and reused. If no model has been trained,
the service still starts but prediction endpoints return 503.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pricewise.config import get_settings
from pricewise.logging_conf import configure_logging, get_logger
from pricewise.models.predict import ModelNotTrainedError, load_model, predict_records

log = get_logger(__name__)


class HouseFeatures(BaseModel):
    """Raw house features. All optional — missing values are imputed downstream."""

    OverallQual: Annotated[int | None, Field(ge=1, le=10)] = None
    OverallCond: Annotated[int | None, Field(ge=1, le=10)] = None
    GrLivArea: Annotated[float | None, Field(ge=0)] = None
    TotalBsmtSF: Annotated[float | None, Field(ge=0)] = None
    GarageArea: Annotated[float | None, Field(ge=0)] = None
    GarageCars: Annotated[int | None, Field(ge=0)] = None
    LotArea: Annotated[float | None, Field(ge=0)] = None
    BedroomAbvGr: Annotated[int | None, Field(ge=0)] = None
    FullBath: Annotated[int | None, Field(ge=0)] = None
    HalfBath: Annotated[int | None, Field(ge=0)] = None
    TotRmsAbvGrd: Annotated[int | None, Field(ge=0)] = None
    Fireplaces: Annotated[int | None, Field(ge=0)] = None
    YearBuilt: Annotated[int | None, Field(ge=1800, le=2100)] = None
    YearRemodAdd: Annotated[int | None, Field(ge=1800, le=2100)] = None
    YrSold: Annotated[int | None, Field(ge=1800, le=2100)] = None
    Neighborhood: str | None = None
    HouseStyle: str | None = None
    BldgType: str | None = None
    ExterQual: str | None = None
    KitchenQual: str | None = None
    CentralAir: str | None = None
    SaleCondition: str | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "OverallQual": 7,
                "OverallCond": 5,
                "GrLivArea": 1800,
                "TotalBsmtSF": 1000,
                "GarageArea": 480,
                "GarageCars": 2,
                "LotArea": 9600,
                "BedroomAbvGr": 3,
                "FullBath": 2,
                "HalfBath": 1,
                "TotRmsAbvGrd": 7,
                "Fireplaces": 1,
                "YearBuilt": 2003,
                "YearRemodAdd": 2004,
                "YrSold": 2008,
                "Neighborhood": "CollgCr",
                "HouseStyle": "2Story",
                "BldgType": "1Fam",
                "ExterQual": "Gd",
                "KitchenQual": "Gd",
                "CentralAir": "Y",
                "SaleCondition": "Normal",
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_price: float = Field(description="Predicted SalePrice in USD.")
    currency: str = "USD"


class BatchPredictionResponse(BaseModel):
    predictions: list[float]
    currency: str = "USD"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup; degrade gracefully if absent."""
    configure_logging(get_settings().log_level)
    app.state.pipeline = None
    app.state.model_card = {}
    try:
        pipeline, card = load_model(get_settings())
        app.state.pipeline = pipeline
        app.state.model_card = card
        log.info("Model loaded: %s", card.get("best_model", "unknown"))
    except ModelNotTrainedError as exc:
        log.warning("Starting without a model: %s", exc)
    yield


app = FastAPI(
    title="PriceWise API",
    description="Predict house sale prices from property features.",
    version="0.1.0",
    lifespan=lifespan,
)


def _require_model() -> Any:
    if app.state.pipeline is None:
        raise HTTPException(status_code=503, detail="No model trained yet. Run `pricewise train`.")
    return app.state.pipeline


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=app.state.pipeline is not None)


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    if not app.state.model_card:
        raise HTTPException(status_code=503, detail="No model trained yet.")
    card = app.state.model_card
    return {
        "best_model": card.get("best_model"),
        "best_params": card.get("best_params"),
        "holdout_metrics": card.get("holdout_metrics"),
        "created_at": card.get("created_at"),
        "numeric_features": card.get("numeric_features"),
        "categorical_features": card.get("categorical_features"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures) -> PredictionResponse:
    pipeline = _require_model()
    [price] = predict_records(features.model_dump(), get_settings(), pipeline=pipeline)
    return PredictionResponse(predicted_price=round(price, 2))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(houses: list[HouseFeatures]) -> BatchPredictionResponse:
    pipeline = _require_model()
    records = [h.model_dump() for h in houses]
    prices = predict_records(records, get_settings(), pipeline=pipeline)
    return BatchPredictionResponse(predictions=[round(p, 2) for p in prices])
