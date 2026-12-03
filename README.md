# Retail Store Sales Forecasting

A structured, end-to-end machine learning project to forecast daily retail sales across Rossmann stores. The project focuses on disciplined data preprocessing, feature engineering from temporal and operational store data, and comparing linear vs. tree-based regression models.

---

## Project Overview

- **Dataset:** Rossmann Store Sales (historical daily sales across 1,115 stores)
- **Target Variable:** `Sales` (daily store revenue)
- **Problem Type:** Supervised Regression
- **Core Models:** 
  - **Linear Regression** — baseline linear model evaluating direct feature relationships
  - **Decision Tree Regressor** — non-linear model capturing store interactions, promotions, and seasonality thresholds
  - **Random Forest Regressor** — ensemble of decision trees reducing variance and improving forecast accuracy

---

## Project Workflow

```
Raw Data ─► 01 EDA ─► 02 Cleaning & Features ─► 03 Missing Values ─► 04 Outliers ─► 05 Scaling ─► 07 Encoding ─► 06 Transforms ─► 08 Pipeline ─► ML Modeling
```

1. **`code/01_data_exploration.py`**  
   Exploratory data analysis covering sales distributions, customer behavior, store types, assortments, and promotions.
2. **`code/02_data_cleaning_feature_engineering.py`**  
   Drops closed store days and invalid records; engineers calendar features (`Quarter`, `IsWeekend`, `IsMonthStart`, `IsMonthEnd`) and calculates competition/promotion duration metrics (`CompetitionOpenMonths`, `Promo2OpenWeeks`).
3. **`code/03_missing_values_handling.py`**  
   Domain-specific imputation: median for skewed numericals (`CompetitionDistance`, `CompetitionOpenMonths`), mode for competitor dates, and explicit zero/None values for non-Promo2 stores.
4. **`code/04_outliers_handling.py`**  
   Fixes the invalid `1900` competitor opening year (`Store 815`) and checks IQR bounds on `Sales`, `Customers`, and `CompetitionDistance`, keeping genuine high-volume store days intact.
5. **`code/05_numerical_feature_scaling.py`**  
   Applies `RobustScaler`, `MinMaxScaler`, and `StandardScaler` (fitted on the training period only) across 13 numerical features, keeping `Promo2` placeholders at `0`.
6. **`code/06_numerical_feature_transformation.py`**  
   Applies Yeo-Johnson `PowerTransformer` (fitted on `Date < 2015-06-20` only) across the 5 skewed continuous features (`|skew| > 0.75`), bringing skewness close to zero without breaking on negative scaled values.
7. **`code/07_categorical_features_handling.py`**  
   One-hot encodes `StoreType`, `Assortment`, `StateHoliday`, `PromoInterval`, and `DayOfWeek` (`22` binary columns) using `OneHotEncoder` fitted strictly before `2015-06-20`.
8. **`code/08_pipeline.py`**  
   Time-splits the transformed dataset (`Date < 2015-06-20`), replaces raw `Store` IDs with train-only scaled `StoreMeanSales`, drops `Date`/`Customers`, validates integrity, and exports `train_ready.csv` and `test_ready.csv`.
9. **`ML codes/random_forest.py`** *(plus Linear Regression & Decision Tree next)*  
   Trains and evaluates `RandomForestRegressor` on `train_ready.csv` / `test_ready.csv` using RMSE, MAE, $R^2$, MAPE, RMSPE, and residual/feature-importance visualizations.

---

## Repository Structure

```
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
│   └── random_forest.py
├── data/
│   ├── categorical_encoder.joblib # Fitted OneHotEncoder from step 07
│   ├── power_transformer.joblib   # Fitted PowerTransformer from step 06
│   ├── scalers.joblib             # Fitted scalers from step 05
│   ├── test_ready.csv             # Model-ready test split (tracked with Git LFS)
│   └── train_ready.csv            # Model-ready train split (tracked with Git LFS)
├── models/
├── reports/
├── README.md
└── .gitignore
```

---

## Tech Stack

- **Python** (Pandas, NumPy)
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Data Versioning:** Git LFS
