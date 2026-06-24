# PriceWise developer tasks. Assumes the project venv is active (or PY is set).
PY ?= python

.DEFAULT_GOAL := help
.PHONY: help install data train evaluate predict test lint format typecheck \
        serve dashboard docker-build docker-up docker-down clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install the package with all extras + pre-commit hooks
	$(PY) -m pip install -e ".[serve,tracking,dev]"
	pre-commit install

data: ## Acquire/generate the dataset
	$(PY) -m pricewise.cli data

train: ## Compare models, tune, evaluate, and persist
	$(PY) -m pricewise.cli train

evaluate: ## Print the latest model's metrics
	$(PY) -m pricewise.cli evaluate

predict: ## Example single prediction
	$(PY) -m pricewise.cli predict --json '{"GrLivArea": 2000, "OverallQual": 7}'

test: ## Run the test suite with coverage
	$(PY) -m pytest

lint: ## Lint (ruff) + type-check (mypy)
	$(PY) -m ruff check .
	$(PY) -m mypy

format: ## Auto-format with ruff
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

typecheck: ## Type-check with mypy
	$(PY) -m mypy

serve: ## Launch the FastAPI service
	$(PY) -m pricewise.cli serve

dashboard: ## Launch the Streamlit dashboard
	$(PY) -m pricewise.cli dashboard

docker-build: ## Build the Docker image
	docker compose build

docker-up: ## Run API + dashboard via docker compose
	docker compose up

docker-down: ## Stop docker compose services
	docker compose down

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
