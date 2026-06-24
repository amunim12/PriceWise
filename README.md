# 🏠 PriceWise — House Price Prediction (MLOps)

[![CI](https://github.com/amunim12/pricewise/actions/workflows/ci.yml/badge.svg)](https://github.com/amunim12/pricewise/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2a6db2.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end, production-grade regression system that predicts residential house
prices from property features (square footage, bedrooms, location/neighborhood,
quality, age, …). It takes the classic "House Prices" exercise and wraps it in
real software engineering: a typed, config-driven, tested, containerized package
with a CLI, a REST API, an interactive dashboard, and experiment tracking.

> **Models trained:** Linear Regression (baseline) + Gradient Boosting (primary),
> with Ridge/Lasso/ElasticNet/RandomForest (and optional XGBoost) for comparison.
> **Evaluation:** MAE & RMSE (plus R² and MAPE). **Visuals:** predicted-vs-actual,
> residuals, feature importance, and more.

---

## Highlights

- **Leakage-free sklearn `Pipeline`** — feature engineering, imputation, scaling,
  and one-hot encoding live inside one estimator, fit only on training folds.
- **Log-target modeling** — `TransformedTargetRegressor` with `log1p(SalePrice)`
  to handle right-skewed prices (the Kaggle-standard objective).
- **Automatic model selection** — every candidate is cross-validated; the winner
  is tuned with `RandomizedSearchCV`.
- **Reproducible & traceable** — centralized seeds, a JSON **model card** (metrics,
  feature list, data hash, library versions) and **MLflow** runs.
- **Three ways to consume the model** — Typer **CLI**, FastAPI **REST API**, and a
  Streamlit **dashboard**, all sharing one prediction code path.
- **Quality gates** — `ruff`, `mypy`, `pytest` (+coverage), `pre-commit`, GitHub
  Actions CI, and a `Dockerfile`/`docker-compose` for serving.
- **Runs anywhere, offline** — if Kaggle credentials are absent, a deterministic
  synthetic generator produces schema-compatible data so the whole pipeline works.

## Architecture

```
download (Kaggle)  ─┐
                    ├─▶ raw CSV ─▶ split ─▶  Pipeline                       ─▶ evaluate ─▶ artifacts
synthetic fallback ─┘                       ├─ FeatureEngineer (domain feats)   (MAE/RMSE   ├─ models/pipeline.joblib
                                            ├─ ColumnTransformer               /R²/MAPE)    ├─ models/model_card.json
                                            │   ├─ numeric: impute+scale                    ├─ reports/figures/*.png
                                            │   └─ categorical: impute+one-hot              └─ mlruns/ (MLflow)
                                            └─ TransformedTargetRegressor(model)
                                                                                   serve ─▶ FastAPI + Streamlit
```

## Quickstart

```bash
# 1. Create an environment and install (with serving + tracking + dev extras)
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash; use .venv\Scripts\activate on cmd/pwsh
pip install -e ".[serve,tracking,dev]"

# 2. Train (auto-acquires data; falls back to synthetic if no Kaggle creds)
pricewise train

# 3. Inspect the latest model
pricewise evaluate

# 4. Predict from the command line
pricewise predict --json '{"GrLivArea": 2200, "OverallQual": 8, "Neighborhood": "NridgHt"}'

# 5. Serve the API, or launch the dashboard
pricewise serve          # http://127.0.0.1:8000/docs
pricewise dashboard      # http://localhost:8501
```

### Using the real Kaggle dataset

Place a `kaggle.json` token in `~/.kaggle/` (or set `KAGGLE_USERNAME`/`KAGGLE_KEY`),
then run `pricewise data --refresh`. The downloader pulls the
[House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
competition data and selects the configured feature columns. Without credentials
the project automatically uses the synthetic generator.

## REST API

```bash
pricewise serve
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual": 7, "GrLivArea": 1800, "Neighborhood": "CollgCr", "CentralAir": "Y"}'
# -> {"predicted_price": 215300.0, "currency": "USD"}
```

| Method | Path             | Description                              |
| ------ | ---------------- | ---------------------------------------- |
| GET    | `/health`        | Liveness + whether a model is loaded     |
| GET    | `/model-info`    | Model card (best model, metrics, schema) |
| POST   | `/predict`       | Score a single house                     |
| POST   | `/predict/batch` | Score a list of houses                   |

Interactive docs are auto-generated at `/docs`.

## Results

_Numbers below are from the latest local run on the **synthetic** dataset
(`pricewise train`). Re-run to regenerate; values on the real Ames data differ._

<!-- RESULTS:START -->
**Selected model:** `linear_regression` (with `log1p` target transform) — chosen
automatically as the lowest cross-validated RMSE. Holdout set: 400 houses.

| Metric | Value      |
| ------ | ---------- |
| MAE    | **$29,995** |
| RMSE   | **$38,035** |
| R²     | **0.916**   |
| MAPE   | **7.48%**   |

Cross-validated model comparison (5-fold, RMSE on the original price scale):

| Model                    | CV RMSE   |
| ------------------------ | --------- |
| linear_regression ⭐     | $41,154   |
| ridge                    | $41,171   |
| hist_gradient_boosting   | $48,569   |
| random_forest            | $59,565   |
| elastic_net              | $132,807  |
| lasso                    | $132,807  |

> On this synthetic data the price signal is close to log-linear, so the linear
> model edges out the boosters; on the real Ames data the gradient-boosted models
> typically lead. The point is the **framework selects the winner from the data**.
<!-- RESULTS:END -->

Diagnostic figures are saved to `reports/figures/` on every run (a snapshot is in
[`docs/assets/`](docs/assets/)):

| Predicted vs Actual | Residuals | Feature Importance |
| --- | --- | --- |
| ![](docs/assets/predicted_vs_actual.png) | ![](docs/assets/residuals.png) | ![](docs/assets/feature_importance.png) |

## Project layout

```
src/pricewise/
├── config.py            # typed, layered configuration (YAML + env)
├── logging_conf.py      # centralized logging
├── utils.py             # seeding, hashing, environment capture
├── data/                # acquisition: Kaggle + synthetic fallback
├── features/            # feature engineering + preprocessing
├── models/              # registry (model zoo), training, prediction
├── evaluation/          # metrics + visualizations
├── api/                 # FastAPI service
├── dashboard/           # Streamlit app
└── cli.py               # Typer CLI entry point
config/config.yaml       # single source of truth
tests/                   # pytest suite (data, features, metrics, train, api)
notebooks/               # EDA notebook (imports from the package)
```

## Development

```bash
pip install -e ".[serve,tracking,dev]"
pre-commit install

make test     # pytest with coverage
make lint     # ruff + mypy
make train    # full training run
```

| Command            | What it does                              |
| ------------------ | ----------------------------------------- |
| `make data`        | Acquire/generate the dataset              |
| `make train`       | Compare models, tune, evaluate, save      |
| `make evaluate`    | Print the latest model's metrics          |
| `make test`        | Run the test suite with coverage          |
| `make lint`        | `ruff check` + `mypy`                      |
| `make format`      | `ruff format`                             |
| `make serve`       | Launch the FastAPI service                |
| `make dashboard`   | Launch the Streamlit dashboard            |
| `make docker-up`   | Build & run API + dashboard via compose   |

## Configuration

All behavior is driven by [`config/config.yaml`](config/config.yaml). Any value can
be overridden by an environment variable prefixed with `PRICEWISE_` (nested keys use
`__`), e.g.:

```bash
PRICEWISE_MODEL__CV_FOLDS=3 PRICEWISE_SEED=7 pricewise train
```

## License

[MIT](LICENSE) © 2026 amunim12
