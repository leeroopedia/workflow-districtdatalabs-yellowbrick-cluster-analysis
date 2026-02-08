"""
Dataset loading utilities for cluster analysis.

Supports Yellowbrick built-in datasets and custom CSV/NumPy data sources.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_dataset(
    source: str = "nfl",
    path: Optional[str] = None,
    target_column: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Load a dataset for cluster analysis.

    Supports Yellowbrick built-in datasets by name, or custom CSV files
    via the ``path`` parameter.

    Parameters
    ----------
    source : str, default="nfl"
        Name of a Yellowbrick built-in dataset. Supported values:
        "nfl", "mushroom", "occupancy", "credit", "bikeshare".
        Ignored if ``path`` is provided.

    path : str, optional
        Path to a CSV file to load instead of a built-in dataset.

    target_column : str, optional
        Column name to use as the target variable when loading from CSV.
        If not provided, only features (X) are returned and y is None.

    Returns
    -------
    X : np.ndarray of shape (n_samples, n_features)
        Feature matrix.

    y : np.ndarray of shape (n_samples,) or None
        Target vector. May be None for unsupervised tasks.

    Examples
    --------
    >>> X, y = load_dataset("nfl")
    >>> X.shape
    (494, 28)

    >>> X, y = load_dataset(path="my_data.csv", target_column="label")
    """
    if path is not None:
        return _load_csv(path, target_column)
    return _load_yellowbrick(source)


def _load_yellowbrick(name: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load a Yellowbrick built-in dataset by name."""
    from yellowbrick.datasets import (
        load_nfl,
        load_mushroom,
        load_occupancy,
        load_credit,
        load_bikeshare,
    )

    loaders = {
        "nfl": load_nfl,
        "mushroom": load_mushroom,
        "occupancy": load_occupancy,
        "credit": load_credit,
        "bikeshare": load_bikeshare,
    }

    if name not in loaders:
        raise ValueError(
            f"Unknown dataset '{name}'. Choose from: {sorted(loaders.keys())}"
        )

    logger.info("Loading Yellowbrick dataset '%s'", name)
    X, y = loaders[name]()
    logger.info("Loaded %d samples with %d features", X.shape[0], X.shape[1])
    return np.asarray(X, dtype=float), np.asarray(y) if y is not None else None


def _load_csv(
    path: str, target_column: Optional[str] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load a dataset from a CSV file."""
    logger.info("Loading CSV dataset from '%s'", path)
    df = pd.read_csv(path)

    if target_column and target_column in df.columns:
        y = df[target_column].values
        X = df.drop(columns=[target_column]).values
        logger.info(
            "Loaded %d samples with %d features (target: '%s')",
            X.shape[0],
            X.shape[1],
            target_column,
        )
    else:
        X = df.values
        y = None
        logger.info("Loaded %d samples with %d features (no target)", X.shape[0], X.shape[1])

    return X.astype(float), y
