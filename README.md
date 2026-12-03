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

1. **`01 - Data Exploration.ipynb`**  
   Exploratory data analysis covering sales distributions, customer behavior, store types, assortments, and promotions.
2. **`02 - Data Cleaning & Feature Engineering.ipynb`**  
   Drops closed store days and invalid records; engineers calendar features (`Quarter`, `IsWeekend`, `IsMonthStart`, `IsMonthEnd`) and calculates competition/promotion duration metrics (`CompetitionOpenMonths`, `Promo2OpenWeeks`).
3. **`03 - Missing Values Handling.ipynb`**  
   Domain-specific imputation: median for skewed numericals (`CompetitionDistance`, `CompetitionOpenMonths`), mode for competitor dates, and explicit zero/None values for non-Promo2 stores.
4. **`04 - Outliers Handling.ipynb`**  
   Fixes the invalid `1900` competitor opening year (`Store 815`) and checks IQR bounds on `Sales`, `Customers`, and `CompetitionDistance`, keeping genuine high-volume store days intact.
5. **`05 - Numerical Feature Scaling.ipynb`**  
   Applies `RobustScaler`, `MinMaxScaler`, and `StandardScaler` (fitted on the training period only) across 13 numerical features, keeping `Promo2` placeholders at `0`.
6. **`06 - Numerical Feature Transformation.ipynb`**  
   Applies Yeo-Johnson `PowerTransformer` (fitted on `Date < 2015-06-20` only) across the 5 skewed continuous features (`|skew| > 0.75`), bringing skewness close to zero without breaking on negative scaled values.
7. **`07 - Categorical Features Handling.ipynb`**  
   One-hot encodes `StoreType`, `Assortment`, `StateHoliday`, `PromoInterval`, and `DayOfWeek` (`22` binary columns) using `OneHotEncoder` fitted strictly before `2015-06-20`.
8. **`08 - Pipeline.ipynb`**  
   Time-splits the transformed dataset (`Date < 2015-06-20`), replaces raw `Store` IDs with train-only scaled `StoreMeanSales`, drops `Date`/`Customers`, validates integrity, and exports `train_ready.csv` and `test_ready.csv`.
9. **Machine Learning Modeling** *(next)*  
   Fit and compare `LinearRegression`, `DecisionTreeRegressor`, and `RandomForestRegressor` on `train_ready.csv` / `test_ready.csv` using RMSE, MAE, and $R^2$.

---

## Repository Structure

```
Retail-Store-Sales-Forecasting/
├── code/
│   ├── 01 - Data Exploration.ipynb
│   ├── 02 - Data Cleaning & Feature Engineering.ipynb
│   ├── 03 - Missing Values Handling.ipynb
│   ├── 04 - Outliers Handling.ipynb
│   ├── 05 - Numerical Feature Scaling.ipynb
│   ├── 06 - Numerical Feature Transformation.ipynb
│   ├── 07 - Categorical Features Handling.ipynb
│   ├── 08 - Pipeline.ipynb
│   └── ...
├── data/
│   ├── categorical_encoder.joblib # Fitted OneHotEncoder from NB07
│   ├── power_transformer.joblib   # Fitted PowerTransformer from NB06
│   ├── scalers.joblib             # Fitted scalers from NB05
│   ├── test_ready.csv             # Model-ready test split (tracked with Git LFS)
│   └── train_ready.csv            # Model-ready train split (tracked with Git LFS)
├── README.md
└── .gitignore
```

---

## Tech Stack

- **Python** (Pandas, NumPy)
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Data Versioning:** Git LFS
