"""
K-Elbow visualizer for optimal cluster count selection.

Uses the elbow method to evaluate a range of K values by fitting the
clustering model for each K and plotting a scoring metric. The built-in
KneeLocator algorithm automatically detects the elbow point.
"""

import logging
from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from yellowbrick.cluster import KElbowVisualizer

logger = logging.getLogger(__name__)


def run_elbow_analysis(
    X: np.ndarray,
    k_range: Union[int, Tuple[int, int]] = (2, 12),
    metric: str = "distortion",
    estimator: Optional[object] = None,
    timings: bool = True,
    outpath: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> KElbowVisualizer:
    """
    Run K-Elbow analysis to find the optimal number of clusters.

    Fits a clustering model across a range of K values, computes the
    specified scoring metric for each, and identifies the elbow point
    where adding more clusters yields diminishing returns.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Scaled feature matrix.

    k_range : int or tuple of (int, int), default=(2, 12)
        Range of K values to evaluate. If int, evaluates K=2..k_range.
        If tuple, evaluates K=k_range[0]..k_range[1].

    metric : str, default="distortion"
        Scoring metric. One of:
        - "distortion": sum of squared distances to nearest cluster center
        - "silhouette": mean silhouette coefficient
        - "calinski_harabasz": Calinski-Harabasz index

    estimator : sklearn clusterer, optional
        Clustering estimator to use. Defaults to KMeans().

    timings : bool, default=True
        Whether to display a timing curve showing fit duration per K.

    outpath : str, optional
        File path to save the plot. If None, displays interactively.

    ax : matplotlib Axes, optional
        Axes to draw on. If None, a new figure is created.

    Returns
    -------
    visualizer : KElbowVisualizer
        Fitted visualizer. Access ``visualizer.elbow_value_`` for the
        optimal K and ``visualizer.elbow_score_`` for its metric value.

    Examples
    --------
    >>> from src.data import load_dataset, preprocess_features
    >>> X, _ = load_dataset("nfl")
    >>> X = preprocess_features(X)
    >>> viz = run_elbow_analysis(X, k_range=(2, 10))
    >>> print(f"Optimal K: {viz.elbow_value_}")
    """
    if estimator is None:
        estimator = KMeans(random_state=42, n_init=10)

    logger.info(
        "Running K-Elbow analysis with k=%s, metric='%s'", k_range, metric
    )

    visualizer = KElbowVisualizer(
        estimator,
        k=k_range,
        metric=metric,
        timings=timings,
        locate_elbow=True,
        ax=ax,
    )

    visualizer.fit(X)
    visualizer.show(outpath=outpath, clear_figure=outpath is not None)

    if visualizer.elbow_value_ is not None:
        logger.info(
            "Elbow detected at K=%d (score=%.4f)",
            visualizer.elbow_value_,
            visualizer.elbow_score_,
        )
    else:
        logger.warning("No clear elbow detected in the specified range")

    return visualizer
