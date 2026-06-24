"""Dataset acquisition.

Resolution order for :func:`get_raw_data`:

1. If the raw CSV already exists (and ``refresh`` is False), load it.
2. Otherwise try to download the real Ames dataset from Kaggle.
3. If Kaggle is unavailable (no package / no credentials / offline), fall back to
   the deterministic synthetic generator.

The function always returns a dataframe and writes the raw CSV to disk so later
stages have a stable on-disk artifact.
"""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from pricewise.config import Settings
from pricewise.data.make_dataset import generate_synthetic
from pricewise.logging_conf import get_logger

log = get_logger(__name__)


def get_raw_data(
    settings: Settings,
    *,
    force_synthetic: bool = False,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return the raw dataset, acquiring and caching it if necessary."""
    settings.ensure_dirs()
    raw_path = settings.raw_data_path

    if raw_path.exists() and not refresh:
        log.info("Loading cached raw data from %s", raw_path)
        return pd.read_csv(raw_path)

    df: pd.DataFrame | None = None
    if not force_synthetic:
        df = _try_kaggle_download(settings)

    if df is None:
        source = "synthetic"
        log.info("Generating synthetic dataset (%d rows).", settings.data.synthetic_n_samples)
        df = generate_synthetic(settings.data.synthetic_n_samples, settings.seed)
    else:
        source = "kaggle"

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)
    log.info("Wrote %s raw data (%d rows) to %s", source, len(df), raw_path)
    return df


def _try_kaggle_download(settings: Settings) -> pd.DataFrame | None:
    """Attempt to download + subset the real Ames dataset. Returns None on any failure."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception:  # noqa: BLE001 - any import problem means "not available"
        log.info("kaggle package not installed; skipping real download.")
        return None

    try:
        api = KaggleApi()
        api.authenticate()
    except Exception as exc:  # noqa: BLE001 - missing/invalid credentials
        log.info("Kaggle credentials unavailable (%s); falling back to synthetic.", exc)
        return None

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            api.competition_download_files(
                settings.data.kaggle_competition, path=str(tmp_path), quiet=True
            )
            _extract_zips(tmp_path)
            train_csv = tmp_path / "train.csv"
            if not train_csv.exists():
                log.warning("train.csv not found in Kaggle download; using synthetic.")
                return None
            df = pd.read_csv(train_csv)
            return _select_columns(df, settings)
    except Exception as exc:  # noqa: BLE001 - network/API issues
        log.warning("Kaggle download failed (%s); falling back to synthetic.", exc)
        return None


def _extract_zips(directory: Path) -> None:
    """Extract every .zip found in ``directory`` in place."""
    for archive in directory.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(directory)


def _select_columns(df: pd.DataFrame, settings: Settings) -> pd.DataFrame | None:
    """Keep only the configured feature columns + target; None if any are absent."""
    wanted = [*settings.features.all, settings.data.target]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        log.warning("Kaggle data missing expected columns %s; using synthetic.", missing)
        return None
    return df.loc[:, wanted].copy()
