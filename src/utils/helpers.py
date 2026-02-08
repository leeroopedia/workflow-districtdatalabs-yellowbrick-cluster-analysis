"""
Helper utilities for the cluster analysis workflow.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def create_output_dir(base_dir: str = "output") -> Path:
    """
    Create an output directory for saving plots and results.

    Parameters
    ----------
    base_dir : str, default="output"
        Base directory name.

    Returns
    -------
    path : Path
        Path to the created output directory.
    """
    path = Path(base_dir)
    path.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", path.resolve())
    return path


def save_results_summary(
    output_dir: Path,
    results: Dict[str, Any],
    filename: str = "results.json",
) -> Path:
    """
    Save a summary of cluster analysis results to JSON.

    Parameters
    ----------
    output_dir : Path
        Directory to save the results file.

    results : dict
        Dictionary of analysis results (e.g., optimal K, silhouette scores).

    filename : str, default="results.json"
        Output filename.

    Returns
    -------
    path : Path
        Path to the saved results file.
    """
    filepath = output_dir / filename
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", filepath)
    return filepath
