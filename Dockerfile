# Single-stage image for serving the PriceWise API / dashboard.
# Uses 3.12-slim for broad wheel availability; the package supports 3.11+.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first (better layer caching) — copy only what's needed
# to resolve metadata, then the source.
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config

RUN pip install --upgrade pip && pip install ".[serve,tracking]"

# Artifacts (model + figures) are mounted at runtime via docker-compose volumes.
EXPOSE 8000

# Default: serve the API. Override the command for the dashboard service.
CMD ["uvicorn", "pricewise.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
