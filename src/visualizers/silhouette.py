"""
Silhouette visualizer for cluster quality validation.

The silhouette coefficient measures how similar each sample is to its own
cluster versus neighboring clusters, ranging from -1 (wrong cluster) to
+1 (well-matched). This module wraps Yellowbrick's SilhouetteVisualizer.
"""

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from yellowbrick.cluster import SilhouetteVisualizer

logger = logging.getLogger(__name__)


def run_silhouette_analysis(
    X: np.ndarray,
    n_clusters: int,
    estimator: Optional[object] = None,
    colors: Optional[list] = None,
    outpath: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> SilhouetteVisualizer:
    """
    Run silhouette analysis for a given number of clusters.

    Visualizes per-sample silhouette coefficients grouped by cluster,
    showing how well each sample fits its assigned cluster.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Scaled feature matrix.

    n_clusters : int
        Number of clusters to evaluate.

    estimator : sklearn clusterer, optional
        Clustering estimator. Defaults to KMeans(n_clusters=n_clusters).

    colors : list, optional
        Colors for each cluster. If None, uses Yellowbrick defaults.

    outpath : str, optional
        File path to save the plot. If None, displays interactively.

    ax : matplotlib Axes, optional
        Axes to draw on. If None, a new figure is created.

    Returns
    -------
    visualizer : SilhouetteVisualizer
        Fitted visualizer. Access ``visualizer.silhouette_score_`` for the
        mean silhouette coefficient.

    Examples
    --------
    >>> from src.data import load_dataset, preprocess_features
    >>> X, _ = load_dataset("nfl")
    >>> X = preprocess_features(X)
    >>> viz = run_silhouette_analysis(X, n_clusters=5)
    >>> print(f"Silhouette score: {viz.silhouette_score_:.4f}")
    """
    if estimator is None:
        estimator = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

    logger.info("Running silhouette analysis with K=%d", n_clusters)

    visualizer = SilhouetteVisualizer(
        estimator,
        colors=colors,
        ax=ax,
    )

    visualizer.fit(X)
    visualizer.show(outpath=outpath, clear_figure=outpath is not None)

    logger.info(
        "Mean silhouette score: %.4f (K=%d)",
        visualizer.silhouette_score_,
        n_clusters,
    )

    return visualizer
