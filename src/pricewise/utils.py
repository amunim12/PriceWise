"""Small cross-cutting helpers: reproducibility, hashing, environment capture."""

from __future__ import annotations

import hashlib
import os
import platform
import random
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

_TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "xgboost",
)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and the hash seed for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def dataframe_hash(df: pd.DataFrame) -> str:
    """Return a stable SHA-256 fingerprint of a dataframe's contents."""
    row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy()
    digest = hashlib.sha256(row_hashes.tobytes())
    digest.update(",".join(map(str, df.columns)).encode())
    return digest.hexdigest()


def library_versions() -> dict[str, str]:
    """Capture versions of key libraries plus the Python runtime."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions
