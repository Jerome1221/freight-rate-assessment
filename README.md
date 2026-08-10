# Freight Rate Prediction ML Assessment
An end-to-end machine learning solution for predicting freight `posted_rate` on future loads.

This repository includes both the **experimental modeling journey** and the **final reproducible pipeline**. The notebooks document how the solution evolved through EDA, temporal validation, baselines, feature experiments, model comparison, and error analysis. The final `src/` pipeline contains only the selected production-facing logic.

## Key result

The final model is a **CatBoost regressor** selected using expanding-window temporal validation.

| Model | Avg MAE |
|---|---:|
| Global median | ~$1,136 |
| Global rate-per-mile | ~$258 |
| Equipment-specific RPM | ~$233 |
| **CatBoost** | **~$123** |
| XGBoost challenger | ~$176 |

The selected CatBoost model improved MAE by approximately **47% versus the strongest simple freight-pricing baseline**.

> These are internal out-of-time validation results. The final Nov–Dec labels are hidden and scored by Spotter after submission.

---

## Why temporal validation?

The training data covers **January–October 2025**, while the hidden validation set covers **November–December 2025**.

Because the actual task is to predict future loads, I avoided a random train/test split and instead used expanding-window validation:

| Fold | Train | Validate |
|---|---|---|
| 1 | Jan–Jul | Aug |
| 2 | Jan–Aug | Sep |
| 3 | Jan–Sep | Oct |

This makes the validation setup better match how the model would be used in practice: learn from the past, predict the future.

All learned preprocessing statistics, such as medians used for imputation, were fitted on the training side of each fold only.

---

## Modeling journey

The project was developed as a sequence of experiments rather than jumping directly to a final model.

### 1. EDA

Initial analysis identified several important characteristics:

- missing `weight` and `market_index` values,
- physically invalid negative weights,
- a right-skewed target with a small high-rate tail,
- strong pricing structure around distance and equipment,
- approximately 12% of final validation rows involving unseen cities or lanes,
- a noticeable shift in `market_index` between train and validation periods.

These findings shaped the validation and preprocessing strategy.

### 2. Business baselines

Before using ML, I built interpretable freight-pricing baselines.

```text
Global median          ~$1,136 MAE
Global RPM             ~$258 MAE
Equipment-specific RPM ~$233 MAE
```

The RPM baselines showed that distance explains a large amount of freight pricing variation and established a meaningful benchmark for ML models.

### 3. CatBoost baseline

CatBoost produced a large improvement across all three future-month folds:

| Month | CatBoost MAE |
|---|---:|
| Aug | $139.22 |
| Sep | $110.97 |
| Oct | $119.77 |
| **Average** | **$123.32** |

Average WMAPE was approximately **5.2%**, with near-zero average bias.

### 4. Feature engineering experiments

I tested additional feature groups under the same temporal validation setup.

| Experiment | Avg MAE | Decision |
|---|---:|---|
| Base CatBoost | **~$123.32** | Keep |
| Geographic derived features | ~$124.50 | Reject |
| Explicit directional lane | ~$123.19 | Reject |
| Market interaction features | ~$129.18 | Reject |

The explicit lane feature produced only a tiny and inconsistent gain, while the market interactions were unstable across months.

The final model therefore stayed intentionally simple.

### 5. Challenger model

I also evaluated XGBoost using one-hot encoded categorical features.

```text
CatBoost  ~$123.32 MAE
XGBoost   ~$175.73 MAE
```

CatBoost performed better across all temporal folds and was more stable month to month, so it was selected as the final model.

---

## Error analysis

The final model was evaluated on 14,282 combined out-of-time predictions from August through October.

Key diagnostics:

- **MAE:** ~$123
- **Median absolute error:** ~$45
- **P95 absolute error:** ~$250
- **RMSE:** ~$629
- **Bias:** approximately -$3 per load

The main weakness is the **rare high-rate tail**. Loads above $5,000 showed substantially higher error and a tendency toward underprediction.

The top 5% of absolute errors accounted for approximately **98% of total squared error**, which explains the large gap between MAE and RMSE.

Long-distance loads also showed higher error than short-distance loads.

I kept these observations in the analysis rather than removing legitimate expensive loads to improve the headline metric.

---

## Final models

Two models are used because the challenge contains two different input schemas.

### Full validation model

Uses the complete feature set, including:

- pickup and delivery,
- coordinates,
- distance,
- equipment,
- weight,
- `market_index`,
- `quote_signal`,
- missingness indicators,
- calendar features.

The final model is retrained on all **48,000 Jan–Oct labeled rows** using **219 trees**.

It produces the required 12,000-row:

```text
outputs/validation_predictions.csv
```

### December chart model

The provided December chart input does not contain coordinates, `market_index`, or `quote_signal`.

Rather than fabricate unavailable values, I trained a separate reduced CatBoost model using only the fields genuinely available in that file.

Its average temporal-validation MAE was approximately **$125.39**, compared with **$123.32** for the full model.

The final reduced model uses **241 trees** and produces:

```text
outputs/december_chart_inputs.csv
```

---

## Reproducible pipeline

The notebooks are the experimental record. The final reusable code lives in `src/`.

```text
.
├── data/
├── notebooks/
│   ├── 001_eda.ipynb
│   ├── 002_validation_baselines.ipynb
│   ├── 003_preprocessing.ipynb
│   ├── 004_catboost_baseline.ipynb
│   ├── 005_feature_engineering.ipynb
│   ├── 006_model_comparison.ipynb
│   ├── 007_error_analysis.ipynb
│   ├── 008_final_training.ipynb
│   └── 009_december_chart.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict_validation.py
│   └── predict_december.py
├── models/
├── outputs/
├── scorer_results/
├── run_pipeline.py
├── score.py
├── requirements.txt
└── README.md
```

### Run everything

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Then run:

```bash
python run_pipeline.py
```

This single command:

1. trains the full model,
2. trains the reduced December model,
3. generates validation predictions,
4. generates December chart predictions,
5. runs the provided scorer,
6. recreates `candidate_december.png`.

Expected final outputs:

```text
outputs/validation_predictions.csv
outputs/december_chart_inputs.csv
scorer_results/candidate_december.png
```

The provided scorer successfully validates:

```text
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: scorer_results/candidate_december.png
Final validation metrics are calculated by Spotter after submission.
```

---

## Notebook map

| Notebook | Purpose |
|---|---|
| `001_eda.ipynb` | Data quality, drift, target distribution, unseen geography |
| `002_validation_baselines.ipynb` | Temporal validation and freight-pricing baselines |
| `003_preprocessing.ipynb` | Leakage-safe preprocessing |
| `004_catboost_baseline.ipynb` | Initial CatBoost evaluation |
| `005_feature_engineering.ipynb` | Controlled feature experiments |
| `006_model_comparison.ipynb` | CatBoost vs XGBoost |
| `007_error_analysis.ipynb` | Segment and failure-mode analysis |
| `008_final_training.ipynb` | Final Jan–Oct training and hidden predictions |
| `009_december_chart.ipynb` | Reduced model for the chart-specific schema |

The negative experiments are intentionally retained because they show how the final model was selected, not just what the final model is.

---

## Key engineering decisions

- **Temporal validation over random splitting** to match deployment.
- **Training-only preprocessing statistics** to avoid leakage.
- **Business baselines before ML** to establish a meaningful benchmark.
- **Controlled feature experiments** instead of adding complexity by default.
- **Explicit challenger-model comparison** before final selection.
- **Error analysis before finalization** to understand where the model fails.
- **Separate reduced model for the December schema** rather than inventing missing predictors.
- **One-command reproducibility** through `run_pipeline.py`.

---

## Known limitations

The main known limitation is underprediction on rare high-rate loads.

The hidden Nov–Dec validation period also contains more unseen geography than the internal temporal folds, so cold-start performance remains a generalization risk.

The internal validation results provide evidence of future-month performance, but the final hidden metric is determined by Spotter after submission.

---

## Final takeaway

The final solution is intentionally not the most complicated model tested.

The workflow was:

```text
EDA
→ temporal validation
→ freight baselines
→ leakage-safe preprocessing
→ CatBoost
→ feature experiments
→ XGBoost challenger
→ error analysis
→ final training
→ reduced December model
→ reproducible pipeline
```

The selected model is the configuration that delivered the strongest and most consistent out-of-time performance while remaining simple, reproducible, and easy to audit.
