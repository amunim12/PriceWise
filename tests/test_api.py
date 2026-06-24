"""Tests for the FastAPI service via Starlette's TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from pricewise.config import Settings
from pricewise.models.train import train

EXAMPLE_HOUSE = {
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


def test_endpoints_after_training(settings: Settings) -> None:
    train(settings, force_synthetic=True)

    # Import after training so the lifespan loads the freshly trained model.
    from pricewise.api.app import app

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        info = client.get("/model-info")
        assert info.status_code == 200
        assert "holdout_metrics" in info.json()

        pred = client.post("/predict", json=EXAMPLE_HOUSE)
        assert pred.status_code == 200
        body = pred.json()
        assert body["predicted_price"] > 0
        assert body["currency"] == "USD"

        batch = client.post("/predict/batch", json=[EXAMPLE_HOUSE, EXAMPLE_HOUSE])
        assert batch.status_code == 200
        assert len(batch.json()["predictions"]) == 2


def test_predict_validation_rejects_bad_input(settings: Settings) -> None:
    train(settings, force_synthetic=True)
    from pricewise.api.app import app

    with TestClient(app) as client:
        # OverallQual must be within [1, 10].
        resp = client.post("/predict", json={**EXAMPLE_HOUSE, "OverallQual": 99})
        assert resp.status_code == 422
