# Phone-Addiction-Kaggle

Smartphone Addiction Prediction — 5-Fold GBDT Ensemble Pipeline for Kaggle Playground Series Season 6, Episode 8.

## Project Overview

This project predicts smartphone addiction using a gradient boosting ensemble of three models (LightGBM, XGBoost, and CatBoost) with 5-fold stratified cross-validation and optimized blending strategies.

- **Target Metric:** ROC-AUC
- **Models:** LightGBM, XGBoost, CatBoost
- **Validation Strategy:** 5-Fold Stratified Cross-Validation
- **Ensembling:** Softmax-Optimized & Rank-Averaged Blending

## Setup Instructions

### Prerequisites

- Python 3.8+
- Jupyter Notebook

### Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy lightgbm xgboost catboost
```

### Data Setup

Place the Kaggle Playground Series S6E8 datasets in a `data/` directory:

```
data/
├── train.csv
└── test.csv
```

The notebook automatically falls back to Kaggle's default paths if local data is not found:

```
/kaggle/input/competitions/playground-series-s6e8/train.csv
/kaggle/input/competitions/playground-series-s6e8/test.csv
```

## Usage

Run the Jupyter notebook to execute the full pipeline:

```bash
jupyter notebook phone-addiction.ipynb
```

The notebook will:

1. Load and inspect the training and test datasets
2. Apply feature engineering
3. Train three gradient boosting models using 5-fold stratified cross-validation
4. Evaluate individual model performance (ROC-AUC)
5. Optimize ensemble blending weights
6. Generate a submission file (`submission.csv`)

## Feature Engineering

The `build_features()` function creates domain-specific features from the raw input data:

### Input Features
- `daily_screen_time_hours`
- `social_media_hours`
- `gaming_hours`
- `work_study_hours`
- `sleep_hours`
- `notifications_per_day`
- `app_opens_per_day`
- `weekend_screen_time`
- `age`
- `stress_level` (Low, Medium, High)
- `academic_work_impact` (Yes, No)
- `gender` (Male, Female, Other)

### Engineered Features

| Category | Features |
|---|---|
| **Missingness Indicators** | `missing_count`, per-column `_isna` flags |
| **Categorical Encodings** | `stress_level_num`, `academic_work_impact_num`, `gender_code` |
| **Nonlinear & Power** | `screen_sq`, `screen_cubed`, `screen_by_age`, `sleep_deficit_screen` |
| **Ratios & Log** | `recreational_ratio`, `work_study_ratio`, `notif_per_screen_hour`, `app_opens_per_screen_hour`, `sleep_to_screen_ratio`, `weekend_to_daily_ratio`, `app_session_duration_mins`, `work_to_rec_ratio`, `app_opens_per_notification`, `log_notifications`, `log_app_opens` |
| **Differences & Budget** | `unproductive_screen_hours`, `weekend_screen_diff`, `daily_active_budget`, `unaccounted_hours`, `weekend_vs_weekday_ratio` |
| **Behavioral Interactions** | `compulsive_habit_index`, `screen_x_stress`, `screen_x_academic`, `recreational_x_stress`, `multi_impact_score`, `notif_x_app_opens` |
| **Cohort Relative** | `age_group`, `screen_diff_age_group`, `notif_ratio_by_stress` |

## Model Configuration

### LightGBM
- Objective: `binary`
- Metric: `auc`
- Boosting Type: `gbdt`
- Learning Rate: `0.03`
- Num Leaves: `63`
- Max Depth: `8`
- Min Child Samples: `50`
- Subsample: `0.8`
- Colsample by Tree: `0.7`
- Reg Alpha: `0.1`
- Reg Lambda: `1.0`
- Estimators: `3000`
- Early Stopping: `100` rounds

### XGBoost
- Objective: `binary:logistic`
- Eval Metric: `auc`
- Tree Method: `hist`
- Learning Rate: `0.03`
- Max Depth: `6`
- Min Child Weight: `30`
- Subsample: `0.8`
- Colsample by Tree: `0.7`
- Reg Alpha: `0.1`
- Reg Lambda: `1.0`
- Estimators: `3000`
- Early Stopping: `100` rounds

### CatBoost
- Iterations: `3000`
- Learning Rate: `0.03`
- Depth: `6`
- Eval Metric: `AUC`
- Early Stopping: `100` rounds
- Categorical Features: `gender`, `stress_level`, `academic_work_impact`

## Ensembling Strategy

Two blending approaches are evaluated on out-of-fold predictions:

1. **Probability Softmax-Weighted Blend** — Weights are optimized using `scipy.optimize.minimize` (Nelder-Mead method) to maximize ROC-AUC on out-of-fold predictions.
2. **Rank-Averaged Blend** — Predictions are rank-normalized before weighted averaging using the same optimized weights.

The better-performing strategy is automatically selected for the final submission.

## Output

A `submission.csv` file is generated with columns:

| Column | Description |
|---|---|
| `id` | Row identifier |
| `addicted_label` | Predicted probability of smartphone addiction |

## Pipeline Notes & Fixes

The following issues were addressed in this pipeline:

1. **LightGBM CV Loop Fix** — Training and fold evaluation are merged inside the 5-fold CV loop so all folds participate in training and out-of-fold prediction accumulation.
2. **XGBoost Early Stopping** — Added `early_stopping_rounds=100` to prevent overfitting over 3,000 estimators.
3. **LightGBM Metric Typo Fix** — Corrected `etric='auc'` to `metric='auc'` so early stopping optimizes for ROC-AUC instead of the default logloss.
4. **Leak-Free Cohort Features** — Age and stress cohort statistics are calculated cleanly across folds to prevent data leakage.

## Repository Structure

```
.
├── .gitignore
├── README.md
├── phone-addiction.ipynb   # Main pipeline notebook
└── data/                   # Dataset directory (not tracked)
    ├── train.csv
    └── test.csv
```