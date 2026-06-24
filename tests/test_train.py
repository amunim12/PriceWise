"""End-to-end (smoke) training test on tiny synthetic data."""

from __future__ import annotations

from pricewise.config import Settings
from pricewise.models.predict import load_model, predict_records
from pricewise.models.train import train


def test_train_produces_artifacts_and_signal(settings: Settings) -> None:
    result = train(settings, force_synthetic=True)

    # Artifacts written.
    assert settings.api.model_path.exists()
    assert settings.api.metadata_path.exists()

    # Leaderboard is sorted ascending by CV RMSE and the winner is first.
    rmse = result.leaderboard["cv_rmse_mean"].tolist()
    assert rmse == sorted(rmse)
    assert result.best_model == result.leaderboard.iloc[0]["model"]

    # The model has learned real signal from the synthetic data.
    assert result.metrics["r2"] > 0.6
    assert result.metrics["mae"] > 0.0

    # Model card captured the essentials.
    card = result.model_card
    assert card["target"] == "SalePrice"
    assert "library_versions" in card
    assert "data_hash" in card


def test_saved_model_can_predict(settings: Settings) -> None:
    train(settings, force_synthetic=True)
    pipeline, card = load_model(settings)

    record = {
        "OverallQual": 8,
        "GrLivArea": 2200,
        "TotalBsmtSF": 1100,
        "GarageArea": 600,
        "GarageCars": 3,
        "Neighborhood": "NridgHt",
        "ExterQual": "Gd",
        "KitchenQual": "Gd",
        "CentralAir": "Y",
    }
    [price] = predict_records(record, settings, pipeline=pipeline)
    assert price > 0
    assert card["best_model"] in {"linear_regression", "hist_gradient_boosting"}
