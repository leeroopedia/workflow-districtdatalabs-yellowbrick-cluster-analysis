"""
Data preprocessing utilities for cluster analysis.

Clustering algorithms are sensitive to feature scaling, so standardization
or normalization is typically required before fitting.
"""

import logging
from typing import Optional

import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

logger = logging.getLogger(__name__)

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


def preprocess_features(
    X: np.ndarray,
    scaler: str = "standard",
    remove_nan: bool = True,
) -> np.ndarray:
    """
    Preprocess features for clustering.

    Applies scaling and handles missing values. Clustering algorithms are
    distance-based, so feature scaling is essential for meaningful results.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Raw feature matrix.

    scaler : str, default="standard"
        Scaling strategy. One of "standard" (zero mean, unit variance),
        "minmax" (scale to [0, 1]), or "robust" (median/IQR scaling).

    remove_nan : bool, default=True
        If True, rows containing NaN values are removed. If False, NaN
        values raise an error during scaling.

    Returns
    -------
    X_scaled : np.ndarray of shape (n_samples, n_features)
        Scaled feature matrix.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[1.0, 200.0], [2.0, 400.0], [3.0, 600.0]])
    >>> X_scaled = preprocess_features(X, scaler="standard")
    >>> X_scaled.mean(axis=0)  # approximately [0, 0]
    array([0., 0.])
    """
    if scaler not in SCALERS:
        raise ValueError(f"Unknown scaler '{scaler}'. Choose from: {sorted(SCALERS.keys())}")

    n_before = X.shape[0]

    if remove_nan:
        nan_mask = ~np.isnan(X).any(axis=1)
        X = X[nan_mask]
        n_removed = n_before - X.shape[0]
        if n_removed > 0:
            logger.warning("Removed %d rows containing NaN values", n_removed)

    scaler_obj = SCALERS[scaler]()
    X_scaled = scaler_obj.fit_transform(X)

    logger.info(
        "Preprocessed %d samples with '%s' scaler",
        X_scaled.shape[0],
        scaler,
    )
    return X_scaled
