# Retail Store Sales Forecasting

A structured, end-to-end machine learning project to forecast daily retail sales across **1,115 Rossmann stores**. The project focuses on leakage-free chronological preprocessing, feature engineering from calendar and promotional data, and comparing **Linear Regression**, **Decision Tree**, and **Random Forest** regression models.

![DEPI Project Roadmap](reports/depi_roadmap_slide.png)

---

## Project Overview

- **Dataset:** Rossmann Store Sales (`1,017,209` historical rows across `1,115` stores; `844,338` active open store-days)
- **Split Strategy:** Chronological time split (`Date < 2015-06-20`) — **`804,056`** training rows vs. **`40,282`** future 42-day holdout test rows
- **Target Variable:** `Sales` (continuous daily store revenue in `€`)
- **Models Evaluated:**
  - **Linear Regression + Interactions** (`ML codes/linear_regression.py`) — OLS baseline (`44` features), `Ridge`/`Lasso` sweeps, and `65`-feature interaction model
  - **Decision Tree Regressor** (`ML codes/decision_tree.py`) — tuned via 3-fold expanding 6-week time-based CV (`RandomizedSearchCV`)
  - **Random Forest Regressor** (`ML codes/random_forest.py`) — `50`-tree ensemble (`max_depth=14`, `min_samples_leaf=10`)

---

## Model Benchmark Results (42-Day Test Holdout)

| Model | Test RMSE (€) | Test MAE (€) | Test R² | MAPE | Accuracy (`100 - MAPE`) | RMSPE | Within ±20% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Train Mean) | 3,054.77 | 2,252.96 | -0.01% | 38.55% | 61.45% | 58.29% | 37.85% |
| Decision Tree Regressor | 1,269.95 | 894.14 | 82.72% | 13.95% | 86.05% | 20.45% | 78.87% |
| Linear Regression + Interactions | 1,258.34 | 898.08 | 83.03% | 14.95% | 85.05% | 23.22% | 77.02% |
| **Random Forest Regressor (Best)** | **1,186.92** | **833.41** | **84.90%** | **13.05%** | **86.95%** | **19.16%** | **81.40%** |

> Exported metrics, feature weights/importances, and diagnostic plots are saved in [`reports/`](reports/).

---

## Project Workflow

```text
Raw Data ─► 01 EDA ─► 02 Cleaning & Features ─► 03 Missing Values ─► 04 Outliers ─► 05 Scaling ─► 07 Encoding ─► 06 Transforms ─► 08 Pipeline ─► ML Modeling
```

### Preprocessing Scripts (`code/`)
1. **`code/01_data_exploration.py`** — EDA across sales distributions, customer counts, store types, assortments, and promotions.
2. **`code/02_data_cleaning_feature_engineering.py`** — Drops closed store days and zero-sales open records; engineers calendar features (`Quarter`, `IsWeekend`, `IsMonthStart`, `IsMonthEnd`) and competition/promo duration (`CompetitionOpenMonths`, `Promo2OpenWeeks`).
3. **`code/03_missing_values_handling.py`** — Domain-specific imputation: median for skewed competition features, mode for opening dates, and explicit zero/`None` placeholders for non-`Promo2` stores.
4. **`code/04_outliers_handling.py`** — Fixes the invalid `1900` competitor opening year (`Store 815`) and verifies IQR bounds on `Sales`, `Customers`, and `CompetitionDistance` without removing genuine high-volume days.
5. **`code/05_numerical_feature_scaling.py`** — Fits `RobustScaler`, `MinMaxScaler`, and `StandardScaler` strictly before `2015-06-20`, keeping non-`Promo2` placeholders masked at `0`.
6. **`code/06_numerical_feature_transformation.py`** — Fits Yeo-Johnson `PowerTransformer` strictly before `2015-06-20` on skewed continuous features (`|skew| > 0.75`).
7. **`code/07_categorical_features_handling.py`** — Fits `OneHotEncoder` strictly before `2015-06-20` on `StoreType`, `Assortment`, `StateHoliday`, `PromoInterval`, and `DayOfWeek` (`22` binary features).
8. **`code/08_pipeline.py`** — Splits at `Date < 2015-06-20`, computes train-only `StoreMeanSales`, drops `Date`/`Store`/`Customers`, validates integrity, and exports `data/train_ready.csv` (`804,056 × 45`) and `data/test_ready.csv` (`40,282 × 45`).

### Machine Learning Scripts (`ML codes/`)
9. **`ML codes/linear_regression.py`** — Evaluates Train Mean baseline, Base OLS (`44` features), `Ridge`/`Lasso` regularization sweeps, and `65`-feature Interaction OLS (`Test R² = 83.03%`).
10. **`ML codes/decision_tree.py`** — Reconstructs dates for 3-fold 6-week expanding Time-CV tuning (`RandomizedSearchCV`, `squared_error`) and exports the tuned tree (`Test R² = 82.72%`).
11. **`ML codes/random_forest.py`** — Trains the tuned `RandomForestRegressor` (`50` trees, `max_depth=14`, `min_samples_leaf=10`), achieving **`Test R² = 84.90%` (`86.95%` accuracy)**.

---

## Quick Start

Run any ML script directly from the repository root (`train_ready.csv` and `test_ready.csv` are already included via Git LFS):

```bash
python "ML codes/linear_regression.py"
python "ML codes/decision_tree.py"
python "ML codes/random_forest.py"
```

To rebuild the dataset from raw `data/train.csv`:

```bash
python code/02_data_cleaning_feature_engineering.py
python code/03_missing_values_handling.py
python code/04_outliers_handling.py
python code/05_numerical_feature_scaling.py
python code/07_categorical_features_handling.py
python code/06_numerical_feature_transformation.py
python code/08_pipeline.py
```

---

## Repository Structure

```text
Retail-Store-Sales-Forecasting/
├── code/
│   ├── 01_data_exploration.py
│   ├── 02_data_cleaning_feature_engineering.py
│   ├── 03_missing_values_handling.py
│   ├── 04_outliers_handling.py
│   ├── 05_numerical_feature_scaling.py
│   ├── 06_numerical_feature_transformation.py
│   ├── 07_categorical_features_handling.py
│   └── 08_pipeline.py
├── ML codes/
│   ├── decision_tree.py
│   ├── linear_regression.py
│   └── random_forest.py
├── data/
│   ├── categorical_encoder.joblib # Fitted OneHotEncoder (step 07)
│   ├── power_transformer.joblib   # Fitted PowerTransformer (step 06)
│   ├── scalers.joblib             # Fitted scalers (step 05)
│   ├── test_ready.csv             # Model-ready test split (Git LFS)
│   └── train_ready.csv            # Model-ready train split (Git LFS)
├── models/                        # Serialized .joblib models (gitignored locally)
├── reports/
│   ├── decision_tree_diagnostics.png
│   ├── decision_tree_feature_importance.csv
│   ├── decision_tree_metrics.csv
│   ├── depi_roadmap_slide.png
│   ├── linear_regression_coefficients.csv
│   ├── linear_regression_comparison.png
│   ├── linear_regression_diagnostics.png
│   ├── linear_regression_metrics.csv
│   ├── linear_regression_sales_dist.png
│   ├── linear_regression_top_coefficients.png
│   ├── random_forest_diagnostics.png
│   ├── random_forest_feature_importance.csv
│   └── random_forest_metrics.csv
├── .gitattributes
├── .gitignore
└── README.md
```

---

## Tech Stack

- **Core:** Python, Pandas, NumPy, SciPy
- **Machine Learning:** Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Versioning:** GitHub + Git LFS
