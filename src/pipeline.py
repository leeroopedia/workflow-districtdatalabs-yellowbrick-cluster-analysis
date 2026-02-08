"""
Cluster analysis pipeline orchestrator.

Runs the complete 5-step workflow: load data, find optimal K, validate
with silhouette analysis, visualize intercluster distances, and render
all results.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from src.data.loader import load_dataset
from src.data.preprocessing import preprocess_features
from src.visualizers.elbow import run_elbow_analysis
from src.visualizers.silhouette import run_silhouette_analysis
from src.visualizers.intercluster import run_intercluster_distance
from src.utils.helpers import create_output_dir, save_results_summary

logger = logging.getLogger(__name__)


@dataclass
class ClusterAnalysisConfig:
    """Configuration for the cluster analysis pipeline.

    Parameters
    ----------
    dataset : str
        Name of the Yellowbrick dataset or path to a CSV file.

    dataset_path : str or None
        Path to a custom CSV file. If set, ``dataset`` is ignored.

    target_column : str or None
        Target column name when loading from CSV.

    scaler : str
        Scaling strategy: "standard", "minmax", or "robust".

    k_range : tuple of (int, int)
        Range of K values for the elbow method.

    elbow_metric : str
        Metric for elbow analysis: "distortion", "silhouette", or
        "calinski_harabasz".

    output_dir : str
        Directory to save plots and results.

    save_plots : bool
        Whether to save plots to files.

    show_plots : bool
        Whether to display plots interactively.
    """

    dataset: str = "nfl"
    dataset_path: Optional[str] = None
    target_column: Optional[str] = None
    scaler: str = "standard"
    k_range: Tuple[int, int] = (2, 12)
    elbow_metric: str = "distortion"
    output_dir: str = "output"
    save_plots: bool = True
    show_plots: bool = False


@dataclass
class ClusterAnalysisResults:
    """Results from the cluster analysis pipeline.

    Attributes
    ----------
    optimal_k : int or None
        Optimal number of clusters detected by the elbow method.

    elbow_score : float or None
        Metric score at the elbow point.

    silhouette_score : float or None
        Mean silhouette coefficient at the optimal K.

    plots_saved : list of str
        Paths to saved plot files.
    """

    optimal_k: Optional[int] = None
    elbow_score: Optional[float] = None
    silhouette_score: Optional[float] = None
    plots_saved: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimal_k": self.optimal_k,
            "elbow_score": self.elbow_score,
            "silhouette_score": self.silhouette_score,
            "plots_saved": self.plots_saved,
        }


def run_pipeline(config: ClusterAnalysisConfig) -> ClusterAnalysisResults:
    """
    Execute the full cluster analysis pipeline.

    Steps:
        1. Load and preprocess data
        2. Find optimal K with the elbow method
        3. Validate with silhouette analysis
        4. Visualize intercluster distances
        5. Save results summary

    Parameters
    ----------
    config : ClusterAnalysisConfig
        Pipeline configuration.

    Returns
    -------
    results : ClusterAnalysisResults
        Summary of the analysis.
    """
    results = ClusterAnalysisResults()
    output_dir = create_output_dir(config.output_dir) if config.save_plots else None

    # ── Step 1: Load and Preprocess Data ────────────────────────────
    logger.info("Step 1: Loading and preprocessing data")
    X, y = load_dataset(
        source=config.dataset,
        path=config.dataset_path,
        target_column=config.target_column,
    )
    X_scaled = preprocess_features(X, scaler=config.scaler)
    logger.info("Data ready: %d samples, %d features", X_scaled.shape[0], X_scaled.shape[1])

    # ── Step 2: Find Optimal K with Elbow Method ───────────────────
    logger.info("Step 2: Finding optimal K with elbow method")
    elbow_path = str(output_dir / "elbow.png") if output_dir else None

    elbow_viz = run_elbow_analysis(
        X_scaled,
        k_range=config.k_range,
        metric=config.elbow_metric,
        outpath=elbow_path,
    )

    results.optimal_k = elbow_viz.elbow_value_
    results.elbow_score = elbow_viz.elbow_score_
    if elbow_path:
        results.plots_saved.append(elbow_path)

    if results.optimal_k is None:
        logger.warning(
            "No elbow detected. Defaulting to K=%d (midpoint of range)",
            (config.k_range[0] + config.k_range[1]) // 2,
        )
        results.optimal_k = (config.k_range[0] + config.k_range[1]) // 2

    # ── Step 3: Validate with Silhouette Analysis ──────────────────
    logger.info("Step 3: Validating with silhouette analysis (K=%d)", results.optimal_k)
    sil_path = str(output_dir / "silhouette.png") if output_dir else None

    sil_viz = run_silhouette_analysis(
        X_scaled,
        n_clusters=results.optimal_k,
        outpath=sil_path,
    )

    results.silhouette_score = sil_viz.silhouette_score_
    if sil_path:
        results.plots_saved.append(sil_path)

    # ── Step 4: Visualize Intercluster Distance ────────────────────
    logger.info("Step 4: Visualizing intercluster distances (K=%d)", results.optimal_k)
    icdm_path = str(output_dir / "intercluster_distance.png") if output_dir else None

    run_intercluster_distance(
        X_scaled,
        n_clusters=results.optimal_k,
        outpath=icdm_path,
    )

    if icdm_path:
        results.plots_saved.append(icdm_path)

    # ── Step 5: Save Results ───────────────────────────────────────
    if output_dir:
        save_results_summary(output_dir, results.to_dict())

    logger.info("Pipeline complete. Optimal K=%d, Silhouette=%.4f",
                results.optimal_k, results.silhouette_score)
    return results
