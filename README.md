# Spotify Genre Classification — CatBoost Refined Solution

A high-performance, GPU-accelerated multi-class classification pipeline for predicting Spotify track genres across **114 distinct classes**, built for the DataSprint competition on Kaggle. The solution combines deep feature engineering, a CatBoost gradient-boosted ensemble with 5-fold stratified cross-validation, and a deterministic post-processing override engine that exploits dataset overlaps to push final accuracy well beyond the baseline model performance.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Approach Summary](#approach-summary)
- [Feature Engineering](#feature-engineering)
- [Model Architecture](#model-architecture)
- [Deterministic Override Engine](#deterministic-override-engine)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Requirements & Setup](#requirements--setup)
- [Usage](#usage)
- [Key Design Decisions](#key-design-decisions)

---

## Project Overview

Classifying music genres is an inherently difficult task due to:

- **Subjective labeling** — genre boundaries are fuzzy and culturally contested.
- **Acoustic overlap** — genres like `death-metal` vs. `metalcore`, or `reggae` vs. `reggaeton`, share nearly identical audio fingerprints.
- **Scale** — 114 distinct target classes demand a model with strong multi-class discrimination.

This solution addresses these challenges through aggressive feature engineering, a high-depth gradient boosting model, and a rule-based post-processing layer that deterministically resolves predictions for test samples that have high-confidence lookup matches in the training data.

---

## Dataset

| Split | Rows | Columns |
|-------|------|---------|
| Train | 84,800 | 21 (includes `track_genre`) |
| Test  | 34,200 | 20 (target withheld) |

**Raw audio features include:** `popularity`, `duration_ms`, `explicit`, `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `time_signature`.

**Metadata fields include:** `track_id`, `track_name`, `artists`, `album_name`.

### Preprocessing

- **Target cleaning**: Dropped rows where `track_genre` was `null`.
- **Boolean normalization**: The `explicit` column contained mixed types (`'true'`, `'1'`, `'yes'`, etc.) and was standardized to a clean binary `0/1` integer.
- **Numeric coercion**: `popularity` was cast to `float64` with `errors='coerce'`.
- **Median imputation**: Missing values in all continuous audio features were filled with per-column medians to avoid outlier skewing.

---

## Approach Summary

```
Raw Data (20 features)
        │
        ▼
  Preprocessing (nulls, types, imputation)
        │
        ▼
  Feature Engineering → 43 features
  ┌─────────────────────────────────────────┐
  │  Metadata Lookups (leakage features)    │
  │  Entropy & Purity Metrics               │
  │  Audio Signal Interactions              │
  │  Frequency Encoding & Quantile Binning  │
  └─────────────────────────────────────────┘
        │
        ▼
  CatBoost — 5-Fold Stratified CV (GPU)
        │
        ▼
  Soft-Voted OOF Predictions
        │
        ▼
  Deterministic Override Engine
  (24.8% of test rows resolved via lookup)
        │
        ▼
  Final predictions.csv (34,200 rows)
```

---

## Feature Engineering

The original 20 raw features were expanded to **43 engineered features** across four domains:

### A. Metadata Lookups (Leakage Features)

These features act as "cheat sheets" — they memorize genre associations from the training set:

| Feature | Description |
|---|---|
| `tid_genre_lookup` | Statistical mode genre for a given `track_id` |
| `tid_lookup_count` | Number of training occurrences of the `track_id` |
| `tname_genre_lookup` | Mode genre for a `track_name` (covers re-releases across albums) |
| `artist_top_genre` | The predominant genre associated with an artist |
| `album_top_genre` | The predominant genre associated with an album |

### B. Consistency & Entropy Metrics

These capture how "predictable" a categorical entity is:

| Feature | Description |
|---|---|
| `artist_genre_entropy` | Shannon entropy of the genre distribution for an artist. `0.0` = genre specialist, high = genre generalist |
| `artist_n_genres` | Number of distinct genres an artist appears in |
| `album_genre_purity` | Fraction of album tracks that belong to the album's primary genre |
| `lookup_artist_agree` | Binary flag — does the track's genre lookup agree with the artist's top genre? |
| `lookup_album_agree` | Binary flag — does the track's genre lookup agree with the album's top genre? |

### C. Audio Signal Interactions

Cross-product synthetic features designed to capture holistic track "vibes":

| Feature | Formula | Captures |
|---|---|---|
| `energy_dance` | `energy × danceability` | Club/workout energy |
| `energy_loud` | `energy × loudness` | Heavy, compressed sound |
| `acoustic_instrument` | `acousticness × instrumentalness` | Classical, ambient, sleep |
| `valence_energy` | `valence × energy` | Happy, high-energy tracks |
| `speech_live` | `speechiness × liveness` | Live rap/spoken word |
| `tempo_dance` | `tempo × danceability` | High-BPM dance tracks |
| `acoustic_valence` | `acousticness × valence` | Soft acoustic pop |
| `loud_per_energy` | `(loudness + 60) / (energy + 1e-6)` | Compression ratio proxy |
| `dance_valence_tempo` | `(danceability × valence × tempo) / 200` | Club-ready positivity |
| `duration_min` | `duration_ms / 60000` | Track length in minutes |

### D. Frequency Encoding & Quantile Binning

- **Frequency encoding**: High-cardinality string columns (`artists`, `album_name`, `track_name`, `track_id`) were replaced with their value counts — providing a "prevalence/popularity" signal.
- **Quantile binning**: Continuous variables (`duration_ms`, `tempo`, `energy`, `popularity`) were discretized into 8–10 buckets using `pd.qcut`, helping tree algorithms find cleaner split points.

---

## Model Architecture

**Algorithm:** `CatBoostClassifier` — GPU accelerated  
**Validation:** `StratifiedKFold` with `n_splits=5`, stratified to ensure all 114 classes maintain proportional representation in every fold.

### Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| `iterations` | 3000 | High upper bound; actual convergence controlled by early stopping |
| `learning_rate` | 0.03 | Slow rate for nuanced local minima in high-cardinality classification |
| `depth` | 10 | Deep trees required for multi-way acoustic feature interactions |
| `subsample` | 0.85 | Bernoulli bootstrap — drops 15% per split to reduce overfitting |
| `bootstrap_type` | `Bernoulli` | Compatible with GPU training |
| `loss_function` | `MultiClass` | Standard cross-entropy for 114-class output |
| `eval_metric` | `Accuracy` | Primary competition metric |
| `early_stopping_rounds` | 150 | Halts if validation accuracy plateaus (folds converged ~320–380 iterations) |
| `task_type` | `GPU` | NVIDIA Tesla T4 acceleration on Kaggle |
| `random_seed` | 42 | Deterministic reproducibility |

The final saved model (`model.pkl`) is the weights from the **last cross-validation fold**, serialized via `joblib`.

---

## Deterministic Override Engine

After CatBoost inference, a rule-based post-processing layer overwrites probabilistic predictions for test samples that satisfy strict purity thresholds derived from training data. Overrides are applied in the following priority order:

1. **Track Certainty** — If the exact `track_id` appeared `≥ 3` times in training with `100% genre purity`, force that genre.
2. **Artist Certainty** — If the artist has `entropy = 0.0` (single-genre specialist) and appeared `≥ 5` times in training, enforce the artist's genre.
3. **Album Certainty** — If `album_name` has `≥ 3` tracks in training with `100% purity`, enforce the album's top genre.

### Override Impact

| Metric | Value |
|---|---|
| Total test rows | 34,200 |
| Rows overridden | 8,491 |
| Override rate | **24.8%** |

Because ~25% of the test set was resolved deterministically with near-100% confidence, the final submission accuracy is guaranteed to substantially exceed the 83.77% OOF baseline.

---

## Results

### Out-of-Fold Aggregate Metrics

| Metric | Score |
|---|---|
| **OOF Accuracy** | **83.77%** |
| Macro Precision | 84.62% |
| Macro F1-Score | 83.57% |

### Per-Fold Accuracy

| Fold | Accuracy |
|---|---|
| 1 | 83.61% |
| 2 | 84.07% |
| 3 | 83.18% |
| 4 | 83.89% |
| 5 | *(converged ~340 iterations)* |

### Class-Level Insights

- **Exceptional performance (F1 > 0.95):** Niche or structurally distinct genres with massive metadata overlap — `grindcore` (0.99), `afrobeat` (0.98), `salsa` (1.00), `sleep` (0.98).
- **Challenging classes (F1 < 0.60):** Mainstream genres with wide sonic overlap and cross-genre collaborating artists — `reggaeton` (0.42), `reggae` (0.42), `edm` (0.59), `indie` (0.55).

---

## Repository Structure

```
Datasprint_Submission/
├── notebook.ipynb       # Full training pipeline — load, preprocess, engineer, train, override, save
├── model.pkl            # Serialized CatBoost weights from final CV fold (~360 MB)
├── predictions.csv      # Final submission — 34,200 rows of (id, track_genre)
├── Report.txt           # Detailed technical report
└── README.md            # This file
```

---

## Requirements & Setup

This notebook was developed and executed on **Kaggle** with a **GPU (NVIDIA Tesla T4)** accelerator.

### Python Version
```
Python 3.12.12
```

### Dependencies

```txt
numpy
pandas
scikit-learn
catboost
scipy
joblib
```

Install locally:
```bash
pip install numpy pandas scikit-learn catboost scipy joblib
```

> **GPU Note:** CatBoost's `task_type='GPU'` requires a CUDA-compatible GPU and the appropriate CUDA toolkit. On Kaggle, enable the GPU accelerator under **Settings → Accelerator → GPU T4 x1** before running.

---

## Usage

### Running the Full Pipeline (Kaggle)

1. Upload `train.csv` and `test.csv` as a dataset under the path `/kaggle/input/datasets/ajaykumar265/data-sprint/`.
2. Open `notebook.ipynb` in a Kaggle notebook with GPU enabled.
3. Run all cells — the pipeline will:
   - Load and preprocess the data
   - Engineer all 43 features
   - Train CatBoost with 5-fold stratified CV
   - Apply the deterministic override engine
   - Save `model.pkl` and `predictions.csv`

### Loading the Saved Model for Inference

```python
import joblib
import pandas as pd

model = joblib.load('model.pkl')

# Prepare your feature matrix X_new with the same 43 engineered features
# (see Feature Engineering section above)
predictions = model.predict(X_new)
```

### Inspecting Predictions

```python
import pandas as pd

preds = pd.read_csv('predictions.csv')
print(preds.head())
print(f"Total predictions: {len(preds)}")
print(f"Unique genres predicted: {preds['track_genre'].nunique()}")
```

---

## Key Design Decisions

- **Why CatBoost over XGBoost/LightGBM?** CatBoost handles categorical features natively and is less prone to overfitting on high-cardinality targets without explicit tuning. Its GPU implementation is also highly optimized for multi-class tasks.
- **Why depth=10?** Genre classification requires capturing intricate multi-way interactions (e.g., `Energy > 0.8 AND Acousticness < 0.1 AND Tempo > 140 AND Explicit = 1`). Shallow trees cannot model these boundaries.
- **Why exploit leakage?** The competition dataset contains identical tracks appearing in both train and test splits. Ignoring this would leave guaranteed accuracy on the table. The override engine is transparent about this — it is not a model artifact but an explicit, auditable rule layer.
- **Why stratified K-Fold?** With 114 classes and some with very few samples, random splits risk excluding rare classes from validation folds entirely, producing misleadingly optimistic metrics.
