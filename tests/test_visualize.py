"""Smoke tests for the plotting module: figures render without error."""

from __future__ import annotations

from pricewise.config import Settings
from pricewise.evaluation import visualize
from pricewise.models.train import train


def test_individual_plots_write_files(settings: Settings, tmp_path) -> None:
    result = train(settings, force_synthetic=True)

    pva = visualize.plot_predicted_vs_actual(result.y_test, result.y_pred, tmp_path / "pva.png")
    res = visualize.plot_residuals(result.y_test, result.y_pred, tmp_path / "res.png")
    comp = visualize.plot_model_comparison(result.leaderboard, tmp_path / "comp.png")

    for path in (pva, res, comp):
        assert path.exists()
        assert path.stat().st_size > 0


def test_generate_all_produces_figure_set(settings: Settings) -> None:
    result = train(settings, force_synthetic=True)
    paths = visualize.generate_all(result, settings)

    # At least the five core figures (learning curve is best-effort).
    assert len(paths) >= 5
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
