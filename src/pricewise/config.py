"""Typed, layered configuration.

A single ``config/config.yaml`` is the source of truth. Any value can be
overridden by an environment variable prefixed with ``PRICEWISE_`` (nested keys
use ``__``), which makes the pipeline easy to reconfigure in CI or containers
without editing files.

Precedence (highest first): environment variables → ``.env`` → YAML → defaults.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# Repository root: <root>/src/pricewise/config.py -> parents[2] == <root>
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config" / "config.yaml"


class Paths(BaseModel):
    """Filesystem locations for data and artifacts (resolved to absolute)."""

    data_raw: Path
    data_processed: Path
    models: Path
    reports: Path
    figures: Path


class DataConfig(BaseModel):
    """Dataset acquisition and splitting parameters."""

    target: str
    raw_filename: str
    test_size: float = Field(gt=0.0, lt=1.0)
    synthetic_n_samples: int = Field(gt=0)
    kaggle_competition: str


class FeatureConfig(BaseModel):
    """Raw input feature contract (engineered features are derived in code)."""

    numeric: list[str]
    categorical: list[str]

    @property
    def all(self) -> list[str]:
        return [*self.numeric, *self.categorical]


class ModelConfig(BaseModel):
    """Model selection, cross-validation, and search parameters."""

    cv_folds: int = Field(ge=2)
    search_iter: int = Field(ge=1)
    scoring: str
    log_target: bool
    candidates: list[str]


class MLflowConfig(BaseModel):
    """Experiment-tracking configuration."""

    enabled: bool
    tracking_uri: str
    experiment_name: str


class APIConfig(BaseModel):
    """Serving configuration."""

    # ``model_`` is a pydantic-protected prefix; opt out so we can use it freely.
    model_config = ConfigDict(protected_namespaces=())

    model_path: Path
    metadata_path: Path


class Settings(BaseSettings):
    """Root settings object, assembled from YAML + environment."""

    model_config = SettingsConfigDict(
        env_prefix="PRICEWISE_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
        protected_namespaces=(),
    )

    seed: int = 42
    log_level: str = "INFO"
    paths: Paths
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    mlflow: MLflowConfig
    api: APIConfig

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,  # noqa: ARG003 (pydantic API)
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Layer YAML beneath env/dotenv so environment variables win."""
        yaml_file = os.environ.get("PRICEWISE_CONFIG_FILE", str(DEFAULT_CONFIG_FILE))
        yaml_source = YamlConfigSettingsSource(settings_cls, yaml_file=yaml_file)
        return (init_settings, env_settings, dotenv_settings, yaml_source)

    @model_validator(mode="after")
    def _resolve_paths(self) -> Settings:
        """Make every path absolute, anchored at the project root."""
        for field in ("data_raw", "data_processed", "models", "reports", "figures"):
            value = getattr(self.paths, field)
            if not value.is_absolute():
                setattr(self.paths, field, (PROJECT_ROOT / value).resolve())
        for field in ("model_path", "metadata_path"):
            value = getattr(self.api, field)
            if not value.is_absolute():
                setattr(self.api, field, (PROJECT_ROOT / value).resolve())
        return self

    # -- Convenience accessors -------------------------------------------------
    @property
    def raw_data_path(self) -> Path:
        """Full path to the raw dataset CSV."""
        return self.paths.data_raw / self.data.raw_filename

    def ensure_dirs(self) -> None:
        """Create all artifact directories if they do not yet exist."""
        for path in (
            self.paths.data_raw,
            self.paths.data_processed,
            self.paths.models,
            self.paths.reports,
            self.paths.figures,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached, validated settings singleton."""
    return Settings()  # type: ignore[call-arg]  # values supplied by sources
