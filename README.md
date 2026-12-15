# Retail Store Sales Forecasting

An end-to-end machine learning & interactive analytics project to forecast daily retail sales (`Sales` in `€`) across **1,115 Rossmann stores**. It includes a leakage-free chronological preprocessing pipeline (`code/01`–`08`), three trained regression models (`Linear Regression`, `Decision Tree`, `Random Forest`), exported metrics/diagnostic reports, a DEPI presentation roadmap slide, and an interactive 5-tab **Streamlit + Plotly** dashboard.

![DEPI Project Roadmap](reports/depi_roadmap_slide.png)

---

## Project Overview

- **Dataset:** Rossmann Store Sales (`1,017,209` historical rows across `1,115` stores; `844,338` active open store-days)
- **Chronological Split:** Strictly split at `Date < 2015-06-20` to prevent future leakage:
  - **Training Set (`data/train_ready.csv`):** `804,056` rows × `45` columns (`2013-01-01` → `2015-06-19`)
  - **Test Holdout (`data/test_ready.csv`):** `40,282` rows × `45` columns (`2015-06-20` → `2015-07-31`, 42 days)
- **Target Variable:** `Sales` (continuous daily store revenue in Euros `€`)
- **Models Evaluated (`ML codes/`):**
  - **Linear Regression (`ML codes/linear_regression.py`):** OLS baseline across `44` scaled/one-hot features
  - **Decision Tree (`ML codes/decision_tree.py`):** `DecisionTreeRegressor(max_depth=14, min_samples_leaf=10, random_state=42)`
  - **Random Forest (`ML codes/random_forest.py`):** `RandomForestRegressor(n_estimators=50, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=42)`

---

## Model Benchmark Results (42-Day Test Holdout)

All models are evaluated on the exact same `40,282` future holdout days (`2015-06-20` → `2015-07-31`):

| Model | Test RMSE (€) | Test MAE (€) | Test R² | MAPE | Accuracy (`100 - MAPE`) | RMSPE | Within ±20% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Train Mean) | 3,054.77 | 2,252.96 | -0.01% | 38.55% | 61.45% | 58.29% | 37.85% |
| Linear Regression (`44f` OLS) | 1,352.80 | 980.60 | 80.39% | 16.20% | 83.80% | 24.52% | 73.33% |
| Decision Tree Regressor | 1,275.30 | 890.31 | 82.57% | 13.85% | 86.15% | 20.61% | 79.65% |
| **Random Forest Regressor (Best)** | **1,186.92** | **833.41** | **84.90%** | **13.05%** | **86.95%** | **19.16%** | **81.40%** |

- **Top Sales Drivers (Random Forest Importances):** `StoreMeanSales` (`68.3%`), `Promo` (`15.8%`), `DayOfWeek_1` (`3.6%`), `WeekOfYear` (`2.7%`), `Day` (`2.6%`).
- **Key Takeaway:** Random Forest cuts RMSE by **61.1%** compared to predicting the training mean and puts **81.40%** of test predictions within `±20%` of actual sales.

---

## Interactive Streamlit Dashboard (`app.py`)

The project includes a full 5-tab interactive web dashboard powered by **Streamlit** and **Plotly** (`app.py` + `dashboard_utils.py`):

1. **Overview & Roadmap:** High-level KPIs, data attrition funnel (`1,017,209` → `844,338` → `804,056` / `40,282`), live 3-model leaderboard, repository file inspector, and the DEPI roadmap slide.
2. **Interactive EDA:** Filter across date range, `StoreType (a/b/c/d)`, `Assortment (a/b/c)`, `Promo`, `School`/`StateHoliday`, or any `Store ID (1–1,115)` with 7-day rolling revenue charts, weekday × promo lift, and an all-1,115-store competition scatter plot + catalog.
3. **Pipeline & Features:** Interactive walkthrough of preprocessing steps `01`–`08`, raw missing-value audit, live inspector for `scalers.joblib` & `power_transformer.joblib` (before/after skewness & λ chart), and a searchable 44-feature table.
4. **Model Benchmark:** Side-by-side holdout metric comparison, interactive 42-day actual-vs-predicted time-series explorer per store/segment, scatter/residual/`% error` diagnostics, feature importance comparator, and saved PNG report gallery.
5. **Live Forecaster & Promo Simulator:** Pick any real Rossmann store (`1`–`1,115`) or define a custom store profile, configure date/promo/holiday/competition/`Promo2` inputs, pass them through the saved preprocessors into all 3 `.joblib` models in real time, compute live **Promo On vs. Off** lift (`+€` / `+%`), simulate a 7–21 day forecast curve, download forecast CSVs, and inspect the 44 transformed features.

---

## Step-by-Step Setup Guide

### 1. Clone the Repository & Pull Git LFS Data

`data/train_ready.csv` (~219 MB) and `data/test_ready.csv` (~11.4 MB) are stored in **Git LFS**. Make sure Git LFS is installed before or right after cloning:

```bash
git lfs install
git clone https://github.com/anonymousyen/Retail-Store-Sales-Forecasting.git
cd Retail-Store-Sales-Forecasting
git lfs pull
```

### 2. Install Python Dependencies

Python `3.10+` is recommended. Create a virtual environment (optional) and install all required packages:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Raw Data Note (`data/train.csv`)

- **To run the ML training scripts (`ML codes/*.py`) only:** You already have `train_ready.csv` and `test_ready.csv` from Git LFS—no extra download is needed.
- **To run preprocessing (`code/01`–`08`) OR the Streamlit dashboard (`app.py`):** Download the Rossmann dataset (`train.csv` + `store.csv`, or pre-merged `train.csv` with all 18 columns) from Kaggle (see [`data/README.md`](data/README.md)) and place it inside `data/`.
  - `code/02_data_cleaning_feature_engineering.py` automatically merges `data/store.csv` if `StoreType` isn't already in `train.csv`.
  - If you run `app.py`, `data/train.csv` should already include the 18 merged store+sales columns (`Store` through `PromoInterval`).

---

## Every Way to Run & Train the Code

### A. Run the Interactive Streamlit Dashboard

Standard launch (opens at `http://localhost:8501`):

```bash
streamlit run app.py
```

Run headless on a custom port (e.g., `8502`):

```bash
streamlit run app.py --server.port 8502 --server.headless true
```

Run from anywhere outside the project folder by pointing directly to `app.py`:

```bash
streamlit run path/to/Retail-Store-Sales-Forecasting/app.py
```

### B. Train & Evaluate the 3 ML Models (`ML codes/`)

> **Important:** Because `models/*.joblib` files are excluded from Git via `.gitignore`, run each training script below after cloning so `models/linear_regression.joblib`, `models/decision_tree.joblib`, and `models/random_forest.joblib` exist locally before launching `app.py`.

Run each model individually (works from any terminal directory thanks to `ROOT_DIR`):

```bash
python "ML codes/linear_regression.py"
python "ML codes/decision_tree.py"
python "ML codes/random_forest.py"
```

Run all 3 models sequentially in **Windows PowerShell**:

```powershell
foreach ($script in @("linear_regression.py", "decision_tree.py", "random_forest.py")) {
    python "ML codes\$script"
}
```

Run all 3 headless without GUI plot windows (`MPLBACKEND=Agg`):

```powershell
$env:MPLBACKEND="Agg"
python "ML codes/linear_regression.py"
python "ML codes/decision_tree.py"
python "ML codes/random_forest.py"
```

Each script prints Train vs. Test metrics and saves:
- Model artifact in `models/*.joblib`
- Metrics & weights/importances CSVs in `reports/*.csv`
- Diagnostic plots in `reports/*.png`

### C. Run the Preprocessing Scripts (`code/01`–`08`)

Every script in `code/` uses `pipeline_loader.py` so **you can run any single script standalone in any order**—if intermediate CSVs (`train_cleaned.csv`, `train_scaled.csv`, etc.) aren't on disk, upstream stages are computed cleanly in memory straight from `data/train.csv`:

```bash
# Run EDA charts & dataset audit
python code/01_data_exploration.py

# Run ONLY step 08 directly from data/train.csv (writes train_ready.csv & test_ready.csv without intermediate CSV bloat)
python code/08_pipeline.py

# Or run any individual preprocessing stage standalone:
python code/02_data_cleaning_feature_engineering.py
python code/03_missing_values_handling.py
python code/04_outliers_handling.py
python code/05_numerical_feature_scaling.py
python code/07_categorical_features_handling.py
python code/06_numerical_feature_transformation.py
```

*(Note: running `02`–`07` individually saves its intermediate `.csv` and `.joblib` locally; `.gitignore` keeps intermediate CSVs out of Git. Deleting those intermediate CSVs keeps only `train_ready.csv` and `test_ready.csv`, and `08_pipeline.py` still works without them.)*

---

## Every Way to Check & Verify Everything Works

Use these commands anytime after setup or edits to confirm data integrity, model artifacts, and dashboard health:

### 1. Check Git LFS & File Integrity

Confirm `train_ready.csv` and `test_ready.csv` are actual CSVs (not tiny LFS pointer files) and check shapes/nulls:

```bash
git lfs ls-files -s
python -c "import pandas as pd; tr=pd.read_csv('data/train_ready.csv'); te=pd.read_csv('data/test_ready.csv'); assert tr.isna().sum().sum()==0 and te.isna().sum().sum()==0 and list(tr.columns)==list(te.columns); print('Train:', tr.shape, '| Test:', te.shape, '| All checks PASS')"
```

### 2. Check Syntax Across All Python Files

```bash
python -m py_compile app.py dashboard_utils.py code/*.py "ML codes/*.py"
```

*(In PowerShell, pass explicit filenames or check `Get-ChildItem code/*.py, "ML codes/*.py" | ForEach-Object { python -m py_compile $_.FullName }`.)*

```powershell
python -m py_compile app.py dashboard_utils.py
Get-ChildItem "code/*.py", "ML codes/*.py" | ForEach-Object { python -m py_compile $_.FullName; if ($LASTEXITCODE -ne 0) { throw "Failed: $_" } }
Write-Host "All Python scripts compiled cleanly!"
```

### 3. Check All 3 Models Load & Predict Live

```bash
python -c "import joblib, pandas as pd; X=pd.read_csv('data/test_ready.csv').drop(columns=['Sales']); [print(n, 'OK -> pred[0]:', round(joblib.load(f'models/{n}.joblib').predict(X.iloc[:5])[0], 2)) for n in ['linear_regression','decision_tree','random_forest']]"
```

### 4. Check Standalone Preprocessing Pipeline Stages (`02`–`07`) in Memory

```bash
python -c "import sys; sys.path.insert(0, 'code'); from pipeline_loader import load_script_module; [print(s, load_script_module(s).prepare_data().shape) for s in ['02_data_cleaning_feature_engineering.py','03_missing_values_handling.py','04_outliers_handling.py','05_numerical_feature_scaling.py','07_categorical_features_handling.py','06_numerical_feature_transformation.py']]"
```

### 5. Check the Streamlit Dashboard End-to-End (`AppTest`)

Verify all 5 tabs, charts, metrics, and Store `2` (`Promo2=1`) / Store `262` forecasts execute cleanly without launching a browser:

```bash
python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('app.py', default_timeout=60).run(); assert not at.exception, at.exception; [sb.set_value(2) for sb in at.selectbox if sb.label=='Store ID']; at.run(); assert not at.exception, at.exception; print('Dashboard AppTest PASS | Tabs:', len(at.tabs), '| Charts:', len(at.get('plotly_chart')))"
```

---

## Project Workflow & Path Architecture (`ROOT_DIR`)

```text
Raw Data (train.csv) ─► 01 EDA ─► 02 Clean & Features ─► 03 Missing ─► 04 Outliers ─► 05 Scale ─► 07 OHE ─► 06 Transform ─► 08 Split ─► ML Models ─► Streamlit App
```

- Every script anchors paths with `ROOT_DIR = Path(__file__).resolve().parent.parent` (`ROOT_DIR = Path(__file__).resolve().parent` in `app.py` / `dashboard_utils.py`).
- That eliminates working-directory errors (`FileNotFoundError` when running from another terminal folder) and removes Colab/hardcoded paths cleanly.

---

## Repository Structure

```text
Retail-Store-Sales-Forecasting/
├── .streamlit/
│   └── config.toml                    # Custom DEPI light theme for Streamlit
├── code/
│   ├── 01_data_exploration.py
│   ├── 02_data_cleaning_feature_engineering.py
│   ├── 03_missing_values_handling.py
│   ├── 04_outliers_handling.py
│   ├── 05_numerical_feature_scaling.py
│   ├── 06_numerical_feature_transformation.py
│   ├── 07_categorical_features_handling.py
│   ├── 08_pipeline.py
│   └── pipeline_loader.py             # Shared in-memory stage loader for standalone runs
├── ML codes/
│   ├── decision_tree.py
│   ├── linear_regression.py
│   └── random_forest.py
├── data/
│   ├── categorical_encoder.joblib     # Fitted OneHotEncoder (step 07)
│   ├── power_transformer.joblib       # Fitted PowerTransformer (step 06)
│   ├── scalers.joblib                 # Fitted scalers (step 05)
│   ├── test_ready.csv                 # Model-ready test split (Git LFS)
│   ├── train_ready.csv                # Model-ready train split (Git LFS)
│   └── README.md
├── models/                            # Trained .joblib models (generated locally, gitignored)
│   └── README.md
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
│   ├── random_forest_metrics.csv
│   └── README.md
├── app.py                             # Interactive 5-tab Streamlit dashboard
├── dashboard_utils.py                 # Dashboard data loading, metrics & live preprocessing
├── requirements.txt                   # Full Python dependencies
├── .gitattributes
├── .gitignore
└── README.md
```

---

## Tech Stack

- **Core Data & Math:** Python, Pandas, NumPy, SciPy
- **Machine Learning:** Scikit-learn, Joblib
- **Interactive Dashboard & Plots:** Streamlit, Plotly, Matplotlib, Seaborn
- **Version Control:** Git + Git LFS
