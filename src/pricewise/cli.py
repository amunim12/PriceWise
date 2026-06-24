"""PriceWise command-line interface.

Examples:
    pricewise data --synthetic          # acquire/generate the dataset
    pricewise train                     # compare models, tune, evaluate, save
    pricewise evaluate                  # show the latest model's metrics
    pricewise predict --json '{"GrLivArea": 1800, "OverallQual": 7}'
    pricewise serve                     # launch the FastAPI service
    pricewise dashboard                 # launch the Streamlit app
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from pricewise.config import get_settings
from pricewise.logging_conf import configure_logging

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Production-grade house price prediction toolkit.",
)
console = Console()


def _force_utf8() -> None:
    """Best-effort UTF-8 console output (Windows defaults to cp1252 when piped)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(ValueError, OSError):  # platform dependent
                reconfigure(encoding="utf-8")


@app.callback()
def _main() -> None:
    """Initialize logging for every invocation."""
    _force_utf8()
    configure_logging(get_settings().log_level)


@app.command()
def data(
    synthetic: Annotated[bool, typer.Option(help="Force the synthetic generator.")] = False,
    refresh: Annotated[bool, typer.Option(help="Re-acquire even if cached.")] = False,
) -> None:
    """Acquire the dataset (Kaggle if available, else synthetic) and cache it."""
    from pricewise.data.download import get_raw_data

    settings = get_settings()
    df = get_raw_data(settings, force_synthetic=synthetic, refresh=refresh)
    console.print(
        f"[green]Ready:[/green] {len(df):,} rows x {df.shape[1]} cols -> {settings.raw_data_path}"
    )


@app.command()
def train(
    synthetic: Annotated[bool, typer.Option(help="Force the synthetic generator.")] = False,
    figures: Annotated[bool, typer.Option(help="Generate diagnostic figures.")] = True,
) -> None:
    """Compare models, tune the winner, evaluate on holdout, and persist."""
    from pricewise.evaluation.visualize import generate_all
    from pricewise.models.train import train as run_training

    settings = get_settings()
    result = run_training(settings, force_synthetic=synthetic)

    _print_leaderboard(result.leaderboard, result.best_model)
    _print_metrics(result.metrics)
    if figures:
        generate_all(result, settings)
        console.print(f"[green]Figures:[/green] {settings.paths.figures}")


@app.command()
def evaluate() -> None:
    """Print the metrics and leaderboard of the most recently trained model."""
    from pricewise.models.predict import ModelNotTrainedError, load_model

    settings = get_settings()
    try:
        _, card = load_model(settings)
    except ModelNotTrainedError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(f"[bold]Model:[/bold] {card.get('best_model', 'unknown')}")
    if card.get("best_params"):
        console.print(f"[bold]Best params:[/bold] {card['best_params']}")
    leaderboard = card.get("cv_leaderboard")
    if leaderboard:
        import pandas as pd

        _print_leaderboard(pd.DataFrame(leaderboard), card.get("best_model", ""))
    _print_metrics(card.get("holdout_metrics", {}))


@app.command()
def predict(
    json_str: Annotated[
        str | None, typer.Option("--json", help="A JSON object of house features.")
    ] = None,
    csv: Annotated[Path | None, typer.Option(help="CSV file of houses to score.")] = None,
) -> None:
    """Predict price(s) from a JSON feature object or a CSV file."""
    from pricewise.models.predict import (
        ModelNotTrainedError,
        load_model,
        predict_frame,
        predict_records,
    )

    settings = get_settings()
    try:
        pipeline, _ = load_model(settings)
    except ModelNotTrainedError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if json_str:
        record = json.loads(json_str)
        [price] = predict_records(record, settings, pipeline=pipeline)
        console.print(f"[green]Predicted SalePrice:[/green] ${price:,.0f}")
    elif csv:
        import pandas as pd

        frame = pd.read_csv(csv)
        preds = predict_frame(pipeline, frame)
        for i, price in enumerate(preds):
            console.print(f"Row {i}: ${price:,.0f}")
    else:
        console.print("[red]Provide --json or --csv.[/red]")
        raise typer.Exit(code=1)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Auto-reload (dev only).")] = False,
) -> None:
    """Launch the FastAPI prediction service with uvicorn."""
    import uvicorn

    uvicorn.run("pricewise.api.app:app", host=host, port=port, reload=reload)


@app.command()
def dashboard(
    port: Annotated[int, typer.Option(help="Streamlit port.")] = 8501,
) -> None:
    """Launch the Streamlit dashboard."""
    import subprocess
    import sys

    app_path = Path(__file__).with_name("dashboard") / "app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)],
        check=True,
    )


# -- presentation helpers -----------------------------------------------------
def _print_leaderboard(leaderboard: object, best_model: str) -> None:
    import pandas as pd

    assert isinstance(leaderboard, pd.DataFrame)
    table = Table(title="Model Comparison (cross-validated RMSE)")
    table.add_column("Model")
    table.add_column("CV RMSE", justify="right")
    table.add_column("± Std", justify="right")
    for _, row in leaderboard.iterrows():
        name = str(row["model"])
        marker = "  <- best" if name == best_model else ""
        table.add_row(
            f"{name}{marker}",
            f"${row['cv_rmse_mean']:,.0f}",
            f"${row['cv_rmse_std']:,.0f}",
        )
    console.print(table)


def _print_metrics(metrics: dict[str, float]) -> None:
    if not metrics:
        return
    table = Table(title="Holdout Metrics")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("MAE", f"${metrics['mae']:,.0f}")
    table.add_row("RMSE", f"${metrics['rmse']:,.0f}")
    table.add_row("R²", f"{metrics['r2']:.4f}")
    table.add_row("MAPE", f"{metrics['mape']:.2f}%")
    console.print(table)


if __name__ == "__main__":
    app()
