"""
Intercluster Distance Map visualizer.

Displays a 2D embedding of cluster centers where distance between circles
reflects distance in the original feature space. Circle size indicates
cluster membership count (number of samples assigned to each cluster).
"""

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from yellowbrick.cluster import InterclusterDistance

logger = logging.getLogger(__name__)


def run_intercluster_distance(
    X: np.ndarray,
    n_clusters: int,
    estimator: Optional[object] = None,
    embedding: str = "mds",
    outpath: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> InterclusterDistance:
    """
    Visualize intercluster distances as a 2D map.

    Cluster centers are projected into 2D via MDS or t-SNE and rendered
    as circles proportional to their membership count.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Scaled feature matrix.

    n_clusters : int
        Number of clusters.

    estimator : sklearn clusterer, optional
        Clustering estimator. Defaults to KMeans(n_clusters=n_clusters).

    embedding : str, default="mds"
        Dimensionality reduction method for projecting cluster centers.
        One of "mds" (Multidimensional Scaling) or "tsne".

    outpath : str, optional
        File path to save the plot. If None, displays interactively.

    ax : matplotlib Axes, optional
        Axes to draw on. If None, a new figure is created.

    Returns
    -------
    visualizer : InterclusterDistance
        Fitted visualizer displaying cluster positions and sizes.

    Examples
    --------
    >>> from src.data import load_dataset, preprocess_features
    >>> X, _ = load_dataset("nfl")
    >>> X = preprocess_features(X)
    >>> viz = run_intercluster_distance(X, n_clusters=5)
    """
    if estimator is None:
        estimator = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

    logger.info(
        "Running intercluster distance visualization with K=%d, embedding='%s'",
        n_clusters,
        embedding,
    )

    visualizer = InterclusterDistance(
        estimator,
        embedding=embedding,
        ax=ax,
    )

    visualizer.fit(X)
    visualizer.show(outpath=outpath, clear_figure=outpath is not None)

    logger.info("Intercluster distance map rendered for K=%d", n_clusters)

    return visualizer
