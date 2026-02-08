"""Tests for data preprocessing utilities."""

import numpy as np
import pytest

from src.data.preprocessing import preprocess_features


def test_standard_scaler_zero_mean():
    """Standard scaler should produce approximately zero mean."""
    X = np.array([[1.0, 100.0], [2.0, 200.0], [3.0, 300.0], [4.0, 400.0]])
    X_scaled = preprocess_features(X, scaler="standard")
    np.testing.assert_array_almost_equal(X_scaled.mean(axis=0), [0.0, 0.0], decimal=10)


def test_minmax_scaler_range():
    """MinMax scaler should produce values in [0, 1]."""
    X = np.array([[1.0, 10.0], [5.0, 50.0], [10.0, 100.0]])
    X_scaled = preprocess_features(X, scaler="minmax")
    assert X_scaled.min() >= 0.0
    assert X_scaled.max() <= 1.0


def test_nan_removal():
    """Rows with NaN values should be removed when remove_nan=True."""
    X = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]])
    X_scaled = preprocess_features(X, scaler="standard", remove_nan=True)
    assert X_scaled.shape[0] == 2


def test_invalid_scaler_raises():
    """Unknown scaler name should raise ValueError."""
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="Unknown scaler"):
        preprocess_features(X, scaler="unknown")
