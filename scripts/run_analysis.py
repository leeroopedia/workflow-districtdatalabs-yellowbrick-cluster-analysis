#!/usr/bin/env python3
"""
Run the full cluster analysis pipeline.

Usage:
    python scripts/run_analysis.py
    python scripts/run_analysis.py --dataset nfl --k-range 2 12 --metric distortion
    python scripts/run_analysis.py --csv data.csv --target-column label
    python scripts/run_analysis.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import ClusterAnalysisConfig, run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Data source
    data_group = parser.add_argument_group("data source")
    data_group.add_argument(
        "--dataset",
        type=str,
        default="nfl",
        help="Yellowbrick built-in dataset name (default: nfl). "
             "Options: nfl, mushroom, occupancy, credit, bikeshare.",
    )
    data_group.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to a custom CSV file (overrides --dataset).",
    )
    data_group.add_argument(
        "--target-column",
        type=str,
        default=None,
        help="Target column name when loading from CSV.",
    )

    # Preprocessing
    preproc_group = parser.add_argument_group("preprocessing")
    preproc_group.add_argument(
        "--scaler",
        type=str,
        default="standard",
        choices=["standard", "minmax", "robust"],
        help="Feature scaling strategy (default: standard).",
    )

    # Clustering
    cluster_group = parser.add_argument_group("clustering")
    cluster_group.add_argument(
        "--k-range",
        type=int,
        nargs=2,
        default=[2, 12],
        metavar=("MIN", "MAX"),
        help="Range of K values for elbow method (default: 2 12).",
    )
    cluster_group.add_argument(
        "--metric",
        type=str,
        default="distortion",
        choices=["distortion", "silhouette", "calinski_harabasz"],
        help="Elbow scoring metric (default: distortion).",
    )

    # Output
    output_group = parser.add_argument_group("output")
    output_group.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory to save plots and results (default: output).",
    )
    output_group.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save plots to files.",
    )
    output_group.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively.",
    )

    args = parser.parse_args()

    config = ClusterAnalysisConfig(
        dataset=args.dataset,
        dataset_path=args.csv,
        target_column=args.target_column,
        scaler=args.scaler,
        k_range=tuple(args.k_range),
        elbow_metric=args.metric,
        output_dir=args.output_dir,
        save_plots=not args.no_save,
        show_plots=args.show,
    )

    logger.info("Starting cluster analysis pipeline")
    logger.info("Config: dataset=%s, k_range=%s, metric=%s, scaler=%s",
                config.dataset, config.k_range, config.elbow_metric, config.scaler)

    results = run_pipeline(config)

    print("\n" + "=" * 60)
    print("CLUSTER ANALYSIS RESULTS")
    print("=" * 60)
    print(f"  Optimal K:        {results.optimal_k}")
    print(f"  Elbow Score:      {results.elbow_score:.4f}" if results.elbow_score else "  Elbow Score:      N/A")
    print(f"  Silhouette Score: {results.silhouette_score:.4f}" if results.silhouette_score else "  Silhouette Score: N/A")
    if results.plots_saved:
        print(f"  Plots saved to:   {args.output_dir}/")
        for p in results.plots_saved:
            print(f"    - {p}")
    print("=" * 60)


if __name__ == "__main__":
    main()
