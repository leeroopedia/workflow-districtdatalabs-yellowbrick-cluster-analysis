#!/usr/bin/env python3
"""
Compare silhouette scores across multiple K values.

Generates silhouette plots for several K values side by side to help
decide the optimal cluster count when the elbow method is ambiguous.

Usage:
    python scripts/compare_k_values.py
    python scripts/compare_k_values.py --k-values 3 4 5 6
    python scripts/compare_k_values.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataset
from src.data.preprocessing import preprocess_features
from src.visualizers.silhouette import run_silhouette_analysis
from src.utils.helpers import create_output_dir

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
    parser.add_argument(
        "--dataset",
        type=str,
        default="nfl",
        help="Yellowbrick dataset name (default: nfl).",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[3, 4, 5, 6],
        help="K values to compare (default: 3 4 5 6).",
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default="standard",
        choices=["standard", "minmax", "robust"],
        help="Feature scaling strategy (default: standard).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory to save plots (default: output).",
    )

    args = parser.parse_args()

    logger.info("Loading dataset '%s'", args.dataset)
    X, _ = load_dataset(args.dataset)
    X_scaled = preprocess_features(X, scaler=args.scaler)

    output_dir = create_output_dir(args.output_dir)
    scores = {}

    for k in args.k_values:
        outpath = str(output_dir / f"silhouette_k{k}.png")
        viz = run_silhouette_analysis(X_scaled, n_clusters=k, outpath=outpath)
        scores[k] = viz.silhouette_score_
        plt.close("all")

    print("\n" + "=" * 40)
    print("SILHOUETTE SCORE COMPARISON")
    print("=" * 40)
    best_k = max(scores, key=scores.get)
    for k, score in sorted(scores.items()):
        marker = " <-- best" if k == best_k else ""
        print(f"  K={k:2d}:  {score:.4f}{marker}")
    print("=" * 40)
    print(f"Plots saved to: {output_dir}/")


if __name__ == "__main__":
    main()
