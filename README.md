# Yellowbrick Cluster Analysis

> Determine the optimal number of clusters and evaluate cluster quality using visual diagnostic tools from Yellowbrick.

## Overview

### What is this?

A ready-to-run pipeline for unsupervised cluster analysis that answers the fundamental clustering question: *"How many clusters should I use?"* It combines three complementary visual diagnostics — the K-Elbow method, silhouette analysis, and intercluster distance mapping — into a single workflow built on top of [Yellowbrick](https://www.scikit-yb.org/) and scikit-learn.

### Why use this?

Choosing the number of clusters (K) is the most critical and error-prone step in K-Means and similar algorithms. Picking K by intuition or trial-and-error is slow and unreliable. This workflow automates the process with statistical methods and produces publication-ready plots that make the reasoning transparent and reproducible.

### When to use this?

Use this workflow when you have an unlabeled dataset and need to discover natural groupings. It is appropriate for customer segmentation, document clustering, anomaly detection preprocessing, or any task where you want to identify structure in data without predefined labels.

**Example use cases:**
- Segmenting customers based on purchasing behavior
- Grouping text documents by topic similarity
- Identifying player archetypes in sports analytics (e.g., NFL receiver types)
- Preprocessing step before anomaly detection

---

## Quick Start

### Prerequisites

- Python 3.10+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-districtdatalabs-yellowbrick-cluster-analysis.git
cd workflow-districtdatalabs-yellowbrick-cluster-analysis
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with the built-in NFL dataset
python scripts/run_analysis.py

# Specify a K range and scoring metric
python scripts/run_analysis.py --dataset nfl --k-range 2 10 --metric silhouette

# Use a custom CSV file
python scripts/run_analysis.py --csv data/my_data.csv --target-column label
```

Plots are saved to the `output/` directory by default.

---

## Project Structure

```
workflow-districtdatalabs-yellowbrick-cluster-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml           # Default pipeline parameters
├── src/
│   ├── __init__.py
│   ├── pipeline.py            # Pipeline orchestrator (runs all 5 steps)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py          # Dataset loading (Yellowbrick + CSV)
│   │   └── preprocessing.py   # Feature scaling and cleaning
│   ├── visualizers/
│   │   ├── __init__.py
│   │   ├── elbow.py           # K-Elbow analysis (Step 2)
│   │   ├── silhouette.py      # Silhouette analysis (Step 3)
│   │   └── intercluster.py    # Intercluster distance map (Step 4)
│   └── utils/
│       ├── __init__.py
│       └── helpers.py         # Output directory and results I/O
├── scripts/
│   ├── run_analysis.py        # Main entry point
│   └── compare_k_values.py    # Side-by-side K comparison
├── tests/
│   ├── __init__.py
│   └── test_preprocessing.py  # Unit tests for preprocessing
└── output/                    # Generated plots (gitignored)
```

**Why this structure?** Cluster analysis is an evaluation/benchmarking workflow: you load data, run multiple diagnostic visualizers, and interpret the combined output. The code separates data handling (`src/data/`), individual visualizers (`src/visualizers/`), and orchestration (`src/pipeline.py`) so each diagnostic can be used independently or composed into the full pipeline.

---

## Configuration

The pipeline can be configured via command-line arguments or by editing `config/default.yaml`.

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| Dataset | `--dataset` | Yellowbrick built-in dataset name | `nfl` |
| CSV path | `--csv` | Path to custom CSV file | None |
| Scaler | `--scaler` | Feature scaling: `standard`, `minmax`, `robust` | `standard` |
| K range | `--k-range` | Min and max K for elbow method | `2 12` |
| Metric | `--metric` | Elbow metric: `distortion`, `silhouette`, `calinski_harabasz` | `distortion` |
| Output dir | `--output-dir` | Directory for saved plots | `output` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline executes five steps in sequence:

**Step 1 — Load and Preprocess Data**
Loads a dataset (built-in or CSV) and applies feature scaling. Clustering algorithms are distance-based, so scaling ensures all features contribute proportionally.

**Step 2 — Find Optimal K with Elbow Method**
Fits KMeans for each K in the specified range, computes a scoring metric, and automatically detects the "elbow" — the point of diminishing returns. The elbow is marked with a dashed line on the plot.

**Step 3 — Validate with Silhouette Analysis**
At the optimal K, computes per-sample silhouette coefficients showing how well each point fits its cluster vs. neighboring clusters. Look for uniform bar widths across clusters and values close to +1.

**Step 4 — Visualize Intercluster Distance**
Projects cluster centers into 2D using MDS and draws circles sized by membership count. Well-separated circles indicate distinct clusters; overlapping circles suggest clusters may need merging.

**Step 5 — Render and Interpret**
All plots are saved to the output directory along with a `results.json` summary.

### Comparing Multiple K Values

If the elbow is ambiguous, compare silhouette plots across several K values:

```bash
python scripts/compare_k_values.py --k-values 3 4 5 6 7
```

### Using a Custom Estimator

The visualizer functions accept any scikit-learn clusterer:

```python
from sklearn.cluster import MiniBatchKMeans
from src.data import load_dataset, preprocess_features
from src.visualizers import run_elbow_analysis

X, _ = load_dataset("nfl")
X = preprocess_features(X)
viz = run_elbow_analysis(X, estimator=MiniBatchKMeans(random_state=0))
print(f"Optimal K: {viz.elbow_value_}")
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

This project uses standard Python conventions: type hints, docstrings (NumPy style), and logging via the `logging` module.

---

## References

- [Yellowbrick Documentation — Cluster Visualizers](https://www.scikit-yb.org/en/latest/api/cluster/index.html)
- [Yellowbrick GitHub Repository](https://github.com/DistrictDataLabs/yellowbrick)
- [scikit-learn Clustering Guide](https://scikit-learn.org/stable/modules/clustering.html)

---

## License

This project is released under the Apache 2.0 License, consistent with the Yellowbrick project.
