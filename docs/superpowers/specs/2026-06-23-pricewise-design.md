# PriceWise — End-to-End House Price Prediction (MLOps)

**Status:** Approved
**Date:** 2026-06-23
**Author:** amunim12

## 1. Problem & Goal

Predict residential house sale prices from property features (square footage,
number of bedrooms, location/neighborhood, quality, age, etc.) using a regression
model. The deliverable extends a basic data-science exercise into a production-grade
ML system that demonstrates real software-engineering practice.

**Original task requirements (all satisfied):**

1. Preprocess features such as square footage, number of bedrooms, and location.
2. Train a regression model (Linear Regression and Gradient Boosting).
3. Visualize predicted prices vs actual prices.
4. Evaluate with Mean Absolute Error (MAE) and RMSE.

## 2. Dataset

The **Ames, Iowa housing dataset** ("House Prices – Advanced Regression
Techniques" on Kaggle). Rich feature set: `GrLivArea`, `BedroomAbvGr`,
`Neighborhood`, `OverallQual`, `YearBuilt`, etc. Target: `SalePrice`.

- **Primary path:** download via the Kaggle API (`kaggle competitions download`).
- **Fallback path:** a deterministic synthetic generator that produces a
  schema-compatible dataset so the entire pipeline runs offline with zero
  credentials. This makes the project fully reproducible in CI and on any machine.

## 3. Architecture

A single installable Python package (`pricewise`) with a clean `src/` layout.
Each module has one responsibility and a well-defined interface.

```
download/synthetic -> raw CSV -> validate -> train/test split
  -> sklearn Pipeline[ ColumnTransformer -> TransformedTargetRegressor(model) ]
  -> fit (cross-validated on train) -> evaluate on holdout (MAE, RMSE, R2, MAPE)
  -> persist pipeline + model card + figures + MLflow run
  -> serve via FastAPI / Streamlit
```

### Repository layout

```
PriceWise/
├── pyproject.toml          # PEP 621 metadata + deps + tool config (ruff/mypy/pytest)
├── README.md               # badges, quickstart, results table, architecture
├── Makefile                # setup | data | train | evaluate | test | serve | dashboard
├── Dockerfile  docker-compose.yml
├── .github/workflows/ci.yml
├── .pre-commit-config.yaml  .env.example  .gitignore  LICENSE
├── config/config.yaml      # paths, seeds, CV folds, model params, feature lists
├── data/{raw,processed}/   # gitignored
├── models/                 # serialized pipeline + model-card JSON
├── reports/figures/        # saved plots
├── notebooks/01_exploratory_analysis.ipynb
├── src/pricewise/
│   ├── config.py           # typed config (pydantic-settings) from yaml/env
│   ├── logging_conf.py
│   ├── data/{download.py, make_dataset.py}
│   ├── features/build_features.py
│   ├── models/{registry.py, train.py, predict.py}
│   ├── evaluation/{metrics.py, visualize.py}
│   ├── api/app.py          # FastAPI: /health /predict /model-info
│   ├── dashboard/app.py    # Streamlit interactive predictor
│   └── cli.py              # Typer: pricewise data|train|evaluate|predict|serve
└── tests/                  # pytest: data, features, metrics, train-smoke, api
```

## 4. Key engineering decisions

- **One sklearn `Pipeline` end-to-end** (`ColumnTransformer` → model): preprocessing
  is fit only on training folds → no leakage, no train/serve skew, single artifact.
- **`TransformedTargetRegressor` with `log1p(SalePrice)`**: prices are right-skewed;
  also matches the Kaggle metric (RMSE of log price).
- **Model zoo + auto-selection** (`registry.py`): `LinearRegression` (required
  baseline), Ridge/Lasso/ElasticNet, RandomForest, `HistGradientBoostingRegressor`
  (primary), XGBoost (optional, auto-detected, gracefully skipped if absent).
  Cross-validated; best chosen by CV RMSE; winner tuned via `RandomizedSearchCV`.
- **Config-driven + reproducible**: single typed `config.yaml`, centralized seeds,
  data hashing.
- **Model card**: each train run persists the pipeline (joblib) + JSON sidecar
  (metrics, feature names, timestamp, data hash, library versions).
- **MLflow**: logs params/metrics/figures/model per run; local file backend by
  default (no server required).
- **Quality gates**: ruff (lint+format), mypy (types), pytest + coverage,
  pre-commit, GitHub Actions CI.

## 5. Modeling

`LinearRegression` is the required baseline. `HistGradientBoostingRegressor` is the
primary gradient-boosting model (sklearn-native — installs cleanly on Python 3.14,
handles missing values, fast). Ridge/Lasso/ElasticNet and RandomForest provide
breadth. XGBoost is wired as an optional extra used only when installed.

Hyperparameter search uses `RandomizedSearchCV` (sklearn-native; Optuna omitted to
keep dependencies lean — YAGNI).

## 6. Evaluation & visualization

- **Metrics:** MAE and RMSE (primary), plus R² and MAPE for context.
- **Plots:** predicted-vs-actual scatter (45° reference line), residuals-vs-predicted,
  residual distribution, permutation feature importance, model-comparison bar chart,
  learning curve. Saved to `reports/figures/` and embedded in README + notebook.

## 7. Serving

- **FastAPI** (`/health`, `/predict`, `/model-info`) with pydantic request/response
  schemas; loads the persisted pipeline at startup; `/predict` returns the predicted
  price (and a simple uncertainty band where available).
- **Streamlit** dashboard with interactive feature inputs that calls the same
  prediction code path.

## 8. Testing strategy

Fast, offline unit tests: metrics on known inputs, feature transformer
(shape / no-leakage / missing-value handling), deterministic synthetic data, a tiny
smoke-train, and API endpoints via `TestClient`. No network access required.

## 9. Error handling

- Graceful Kaggle → synthetic fallback.
- Fail-fast typed config validation with helpful messages.
- Clear, actionable error if serving is attempted before a model is trained.
- Input validation at the API boundary via pydantic.

## 10. Out of scope (YAGNI)

Authentication, databases, Kubernetes, cloud deployment, Optuna, and
hyperparameter-tuning dashboards. The MLflow tracking server is optional
(file backend is the default).
```
