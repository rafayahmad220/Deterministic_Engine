# Deterministic Engine

A document clustering validation system that produces **fully reproducible results**. It takes a text corpus, clusters it using K-means, and validates the clustering quality across three independent dimensions before issuing a final pass/fail decision.

---

## How It Works

The pipeline runs end-to-end in a single script:

```
Raw Text Corpus
      │
      ▼
TF-IDF Vectorization
      │
      ▼
K-Means Clustering (K=3, seed=42)
      │
      ▼
Document Pruning (remove outliers)
      │
      ├──► Separation Test  (silhouette score ≥ 0.25)
      ├──► Stability Test   (ARI across 10 trials ≥ 0.80)
      └──► Semantic Test    (≥ 3 interpretable terms per cluster)
                │
                ▼
        Rule-Based Gate
        (ALL three must pass)
                │
                ▼
         JSON Metrics + Artifacts
```

All random operations are seeded (seed = 42) to guarantee identical results on every run.

---

## Project Structure

```
Deterministic_Engine/
├── deterministic_structure_v01.py   # Main script — run this
├── requirements.txt                 # Python dependencies
├── artifacts/                       # Auto-generated output per run
│   └── run_XXX/
│       ├── vectorizer.pkl           # Serialized TF-IDF vectorizer
│       ├── kmeans_model.pkl         # Serialized K-means model
│       ├── cluster_assignments.pkl  # Cluster label for each document
│       ├── metrics_log.json         # Final validation scores & gate result
│       ├── cluster_summaries.json   # Top 5 terms per cluster
│       ├── pruning_log.json         # Outlier documents removed/kept
│       └── stability_log.json       # Per-trial ARI scores
└── logs/
    └── run_XXX.log                  # Timestamped execution log
```

> `artifacts/` and `logs/` are created automatically when the script runs.

---

## Prerequisites

- **Python 3.8 or higher**

Verify your Python version:

```bash
python --version
```

---

## Setup

### 1. Clone / Download the Project

Place the project folder somewhere on your machine, e.g.:

```
C:\Users\YourName\Documents\Deterministic_Engine\
```

### 2. Open a Terminal

Navigate to the project directory:

```bash
cd path/to/Deterministic_Engine
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

This creates a `venv/` folder inside the project directory.

### 4. Activate the Virtual Environment

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

Once activated, your terminal prompt will show `(venv)`.

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `numpy` — numerical operations
- `scikit-learn` — TF-IDF vectorization, K-means clustering, and validation metrics

---

## Running the Project

```bash
python deterministic_structure_v01.py
```

The script will:
1. Build the synthetic document corpus
2. Vectorize documents with TF-IDF
3. Cluster documents into 3 groups
4. Prune outlier documents
5. Run all three validation tests
6. Print a JSON summary to the console
7. Save all artifacts to `artifacts/run_XXX/` and a log to `logs/run_XXX.log`

**No command-line arguments are needed.**

---

## Configuration

All settings are constants defined at the top of `deterministic_structure_v01.py`. Edit these to adjust behavior:

| Constant | Default | Description |
|---|---|---|
| `SEED` | `42` | Random seed — change to get different (but still reproducible) runs |
| `K_FIXED` | `3` | Number of clusters for K-means |
| `STABILITY_N_TRIALS` | `10` | How many sub-sampling trials to run for the stability test |
| `STABILITY_REMOVAL_COUNT` | `2` | Documents removed per stability trial |
| `SEPARATION_THRESHOLD` | `0.25` | Minimum silhouette score to pass separation check |
| `STABILITY_THRESHOLD` | `0.80` | Minimum mean ARI score to pass stability check |
| `SEMANTIC_MIN_TOP_TERMS` | `3` | Minimum interpretable terms required per cluster |
| `RUN_ID` | `"run_002"` | Label for the output folder and log file — increment for each new run |

> **Tip:** Before each new run, update `RUN_ID` (e.g. `"run_003"`) so previous artifacts are not overwritten.

---

## Validation Gate (Pass/Fail Logic)

The engine uses three independent checks. **All three must pass** for the final gate to be `true`.

| Check | Metric | Threshold | What It Measures |
|---|---|---|---|
| Separation | Silhouette Score | ≥ 0.25 | Are clusters well-separated and compact? |
| Stability | Mean ARI (10 trials) | ≥ 0.80 | Does clustering hold up when a few documents are removed? |
| Semantic | Top terms per cluster | ≥ 3 terms | Are the clusters human-interpretable? |

If any check fails, `final_pass` is `false` and the margin column in the metrics log shows how far off the score was.

---

## Example Output

Console output (also saved to `artifacts/run_XXX/metrics_log.json`):

```json
{
  "run_id": "run_002",
  "separation_score": 0.375,
  "separation_threshold": 0.25,
  "pass_separation": true,
  "stability_score": 0.752,
  "stability_threshold": 0.80,
  "pass_stability": false,
  "semantic_pass": true,
  "final_pass": false,
  "margins": {
    "separation": 0.125,
    "stability": -0.048
  }
}
```

Cluster top terms (`cluster_summaries.json`):

```json
{
  "cluster_0": ["vehicle", "car", "truck", "bus", "road"],
  "cluster_1": ["python", "java", "code", "programming", "software"],
  "cluster_2": ["fruit", "banana", "apple", "mango", "orange"]
}
```

---

## Deactivating the Virtual Environment

When you are done, deactivate the virtual environment:

```bash
deactivate
```
