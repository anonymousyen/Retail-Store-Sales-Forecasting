"""Shared data loading, preprocessing, and model inference utilities for the Streamlit dashboard."""

import calendar
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
CODE_DIR = ROOT_DIR / "code"
ML_DIR = ROOT_DIR / "ML codes"

VALID_DAYS = 42
CATEGORICAL_COLUMNS = [
    "StoreType",
    "Assortment",
    "StateHoliday",
    "PromoInterval",
    "DayOfWeek",
]


def eval_metrics(y_true, y_pred, clip_non_negative: bool = False) -> dict:
    """Compute regression and percentage accuracy metrics cleanly."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)
    if clip_non_negative:
        p_arr = np.clip(p_arr, 0.0, None)

    rmse = float(root_mean_squared_error(y_arr, p_arr))
    mae = float(mean_absolute_error(y_arr, p_arr))
    r2 = float(r2_score(y_arr, p_arr))
    mape = float(mean_absolute_percentage_error(y_arr, p_arr) * 100)
    rmspe = float(np.sqrt(np.mean(((y_arr - p_arr) / y_arr) ** 2)) * 100)
    within_20 = float((np.abs(y_arr - p_arr) / y_arr <= 0.20).mean() * 100)

    return {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2": round(r2, 4),
        "R2_pct": round(r2 * 100, 2),
        "MAPE_pct": round(mape, 2),
        "Accuracy_pct": round(100.0 - mape, 2),
        "RMSPE_pct": round(rmspe, 2),
        "Within_20pct": round(within_20, 2),
    }


@st.cache_resource(show_spinner="Loading trained ML models and saved preprocessors...")
def load_artifacts() -> dict:
    """Load saved preprocessors and the 3 trained regression models once per session."""
    return {
        "scalers": joblib.load(DATA_DIR / "scalers.joblib"),
        "encoder": joblib.load(DATA_DIR / "categorical_encoder.joblib"),
        "power_transformer": joblib.load(DATA_DIR / "power_transformer.joblib"),
        "models": {
            "Random Forest": joblib.load(MODELS_DIR / "random_forest.joblib"),
            "Decision Tree": joblib.load(MODELS_DIR / "decision_tree.joblib"),
            "Linear Regression": joblib.load(MODELS_DIR / "linear_regression.joblib"),
        },
    }


@st.cache_data(show_spinner="Loading Rossmann dataset and building store intelligence...")
def load_raw_and_store_catalog() -> dict:
    """Read raw data/train.csv, audit cleaning stats, build active EDA DataFrame & store catalog."""
    raw = pd.read_csv(DATA_DIR / "train.csv", dtype={"StateHoliday": "str"})
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.sort_values(["Store", "Date"]).reset_index(drop=True)

    raw_rows = len(raw)
    n_stores = int(raw["Store"].nunique())
    closed_rows = int((raw["Open"] == 0).sum())
    open_df = raw[raw["Open"] == 1]
    zero_suspicious_rows = int(((open_df["Sales"] == 0) | (open_df["Customers"] == 0)).sum())

    missing_df = (
        raw.isna()
        .sum()
        .to_frame("MissingRows")
        .assign(MissingPct=lambda d: (d["MissingRows"] / raw_rows * 100).round(2))
        .query("MissingRows > 0")
        .sort_values("MissingRows", ascending=False)
        .reset_index(names="Column")
    )
    year_1900_rows = int((raw["CompetitionOpenSinceYear"] == 1900).sum())

    days_per_store = raw.groupby("Store")["Date"].nunique()
    expected_days = days_per_store.max()
    incomplete_stores = set(int(s) for s in days_per_store[days_per_store < expected_days].index)

    act = raw[(raw["Open"] == 1) & (raw["Sales"] > 0) & (raw["Customers"] > 0)].copy()
    act = act.sort_values(["Store", "Date"]).reset_index(drop=True)

    cutoff = act["Date"].max() - pd.Timedelta(days=VALID_DAYS - 1)
    act["Split"] = np.where(act["Date"] < cutoff, "Train", "Test (42-Day Holdout)")
    act["Year"] = act["Date"].dt.year.astype("int16")
    act["Month"] = act["Date"].dt.month.astype("int8")
    act["SalesPerCustomer"] = (act["Sales"] / act["Customers"]).astype("float32")
    act["IncompleteHistory"] = act["Store"].isin(incomplete_stores).astype("int8")

    train_act = act[act["Date"] < cutoff]
    test_act = act[act["Date"] >= cutoff]

    # Pre-imputation & outlier stats matching scripts 03 & 04
    comp_m_raw = (
        (act["Year"].astype(float) - act["CompetitionOpenSinceYear"]) * 12
        + (act["Month"].astype(float) - act["CompetitionOpenSinceMonth"])
    ).clip(lower=0)
    med_comp_dist = float(act["CompetitionDistance"].median())
    med_comp_open_months = float(comp_m_raw.median())
    mode_comp_month = float(act["CompetitionOpenSinceMonth"].mode()[0])
    mode_comp_year = float(act["CompetitionOpenSinceYear"].mode()[0])

    valid_years = act.dropna(subset=["CompetitionOpenSinceYear"])
    valid_years = valid_years[valid_years["CompetitionOpenSinceYear"] != 1900].drop_duplicates("Store")
    replacement_1900_year = int(round(valid_years["CompetitionOpenSinceYear"].median()))

    # Train-only StoreMeanSales statistics matching script 08
    store_means_series = train_act.groupby("Store")["Sales"].mean()
    global_train_mean = float(train_act["Sales"].mean())
    sm_train_mapped = train_act["Store"].map(store_means_series)
    sm_scaler = StandardScaler().fit(sm_train_mapped.to_numpy().reshape(-1, 1))

    # Build store catalog (1,115 stores)
    store_static = (
        act.drop_duplicates("Store")
        .set_index("Store")[[
            "StoreType",
            "Assortment",
            "CompetitionDistance",
            "CompetitionOpenSinceMonth",
            "CompetitionOpenSinceYear",
            "Promo2",
            "Promo2SinceWeek",
            "Promo2SinceYear",
            "PromoInterval",
            "IncompleteHistory",
        ]]
    )
    store_agg = act.groupby("Store").agg(
        ActiveDays=("Sales", "count"),
        OverallMeanSales=("Sales", "mean"),
        TotalRevenue=("Sales", "sum"),
        MeanCustomers=("Customers", "mean"),
        MeanBasket=("SalesPerCustomer", "mean"),
        PromoShare=("Promo", "mean"),
    )
    store_catalog = store_static.join(store_agg)
    store_catalog["TrainMeanSales"] = store_catalog.index.map(store_means_series).fillna(global_train_mean)
    store_catalog = store_catalog.reset_index().sort_values("Store").reset_index(drop=True)

    # Lightweight compact copy for fast interactive EDA filtering
    eda_cols = [
        "Store", "Date", "DayOfWeek", "Sales", "Customers", "Promo",
        "StateHoliday", "SchoolHoliday", "StoreType", "Assortment",
        "CompetitionDistance", "Promo2", "Split", "Year", "Month", "SalesPerCustomer",
    ]
    eda_df = act[eda_cols].copy()
    for cat_c in ["StateHoliday", "StoreType", "Assortment", "Split"]:
        eda_df[cat_c] = eda_df[cat_c].astype("category")

    audit = {
        "raw_rows": raw_rows,
        "raw_cols": int(raw.shape[1]),
        "n_stores": n_stores,
        "closed_rows": closed_rows,
        "closed_pct": round(closed_rows / raw_rows * 100, 2),
        "zero_suspicious_rows": zero_suspicious_rows,
        "active_rows": int(len(act)),
        "train_rows": int(len(train_act)),
        "test_rows": int(len(test_act)),
        "date_min": act["Date"].min().strftime("%Y-%m-%d"),
        "date_max": act["Date"].max().strftime("%Y-%m-%d"),
        "cutoff_date": cutoff.strftime("%Y-%m-%d"),
        "incomplete_store_count": len(incomplete_stores),
        "incomplete_stores": incomplete_stores,
        "year_1900_rows": year_1900_rows,
        "replacement_1900_year": replacement_1900_year,
        "missing_df": missing_df,
        "global_train_mean": global_train_mean,
    }

    pipeline_stats = {
        "incomplete_stores": incomplete_stores,
        "med_comp_dist": med_comp_dist,
        "med_comp_open_months": med_comp_open_months,
        "mode_comp_month": mode_comp_month,
        "mode_comp_year": mode_comp_year,
        "replacement_1900_year": replacement_1900_year,
        "global_train_mean": global_train_mean,
        "store_means_dict": {int(k): float(v) for k, v in store_means_series.items()},
        "sm_scaler_mean": float(sm_scaler.mean_[0]),
        "sm_scaler_scale": float(sm_scaler.scale_[0]),
    }

    return {
        "audit": audit,
        "eda_df": eda_df,
        "store_catalog": store_catalog,
        "pipeline_stats": pipeline_stats,
    }


@st.cache_data(show_spinner="Evaluating all 3 ML models on the 40,282-row test holdout...")
def load_holdout_and_benchmarks() -> dict:
    """Load test_ready.csv, generate predictions from all 3 models, and load report artifacts."""
    raw_info = load_raw_and_store_catalog()
    artifacts = load_artifacts()
    eda_df = raw_info["eda_df"]
    global_train_mean = raw_info["audit"]["global_train_mean"]

    test_ready = pd.read_csv(DATA_DIR / "test_ready.csv")
    feature_cols = [c for c in test_ready.columns if c != "Sales"]
    X_test = test_ready[feature_cols]
    y_test = test_ready["Sales"].to_numpy(dtype=float)

    test_meta = eda_df[eda_df["Split"] == "Test (42-Day Holdout)"].reset_index(drop=True).copy()
    test_meta["Actual"] = y_test

    models = artifacts["models"]
    preds = {
        "Random Forest": np.asarray(models["Random Forest"].predict(X_test), dtype=float),
        "Decision Tree": np.asarray(models["Decision Tree"].predict(X_test), dtype=float),
        "Linear Regression": np.clip(np.asarray(models["Linear Regression"].predict(X_test), dtype=float), 0.0, None),
        "Baseline (Mean)": np.full(len(y_test), global_train_mean, dtype=float),
    }

    test_meta["Pred_RandomForest"] = preds["Random Forest"]
    test_meta["Pred_DecisionTree"] = preds["Decision Tree"]
    test_meta["Pred_LinearRegression"] = preds["Linear Regression"]

    # Unified test comparison computed live on exact same y_test across all 3 models + mean baseline
    live_rows = []
    for model_name in ["Baseline (Mean)", "Linear Regression", "Decision Tree", "Random Forest"]:
        m = eval_metrics(y_test, preds[model_name], clip_non_negative=False)
        live_rows.append({"Model": model_name, **m})
    live_benchmark_df = pd.DataFrame(live_rows)

    # Read exported CSVs for full Train vs Test archive
    rf_csv = pd.read_csv(REPORTS_DIR / "random_forest_metrics.csv").assign(Model="Random Forest")
    dt_csv = pd.read_csv(REPORTS_DIR / "decision_tree_metrics.csv").assign(Model="Decision Tree")
    lr_csv = pd.read_csv(REPORTS_DIR / "linear_regression_metrics.csv").rename(columns={"Unnamed: 0": "Dataset"})
    lr_csv["Model"] = "Linear Regression"
    saved_metrics_df = pd.concat([rf_csv, dt_csv, lr_csv], ignore_index=True)

    rf_fi = pd.read_csv(REPORTS_DIR / "random_forest_feature_importance.csv").rename(columns={"Unnamed: 0": "Feature"})
    dt_fi = pd.read_csv(REPORTS_DIR / "decision_tree_feature_importance.csv").rename(columns={"Unnamed: 0": "Feature"})
    lr_coefs = pd.read_csv(REPORTS_DIR / "linear_regression_coefficients.csv").rename(columns={"Unnamed: 0": "Feature"})

    # Compute skewness before vs after Yeo-Johnson on the 5 PowerTransformer features
    train_subset = eda_df[eda_df["Split"] == "Train"]
    raw_train_full = pd.read_csv(
        DATA_DIR / "train.csv",
        usecols=["Date", "Open", "Sales", "Customers", "CompetitionDistance", "CompetitionOpenSinceYear", "CompetitionOpenSinceMonth", "Promo2", "Promo2SinceWeek", "Promo2SinceYear", "Store"],
    )
    raw_train_full["Date"] = pd.to_datetime(raw_train_full["Date"])
    act_tmp = raw_train_full[(raw_train_full["Open"] == 1) & (raw_train_full["Sales"] > 0) & (raw_train_full["Customers"] > 0)].copy()
    act_tmp = act_tmp[act_tmp["Date"] < pd.to_datetime(raw_info["audit"]["cutoff_date"])]
    stats = raw_info["pipeline_stats"]
    act_tmp["CompetitionDistance"] = act_tmp["CompetitionDistance"].fillna(stats["med_comp_dist"])
    act_tmp["CompetitionOpenSinceMonth"] = act_tmp["CompetitionOpenSinceMonth"].fillna(stats["mode_comp_month"])
    act_tmp["CompetitionOpenSinceYear"] = act_tmp["CompetitionOpenSinceYear"].fillna(stats["mode_comp_year"])
    act_tmp.loc[act_tmp["CompetitionOpenSinceYear"] == 1900, "CompetitionOpenSinceYear"] = stats["replacement_1900_year"]
    act_tmp["CompetitionOpenMonths"] = (
        (act_tmp["Date"].dt.year - act_tmp["CompetitionOpenSinceYear"]) * 12
        + (act_tmp["Date"].dt.month - act_tmp["CompetitionOpenSinceMonth"])
    ).clip(lower=0)
    act_tmp["Promo2OpenWeeks"] = np.where(
        act_tmp["Promo2"] == 0,
        0.0,
        ((act_tmp["Date"].dt.year - act_tmp["Promo2SinceYear"]) * 52 + (act_tmp["Date"].dt.isocalendar().week.astype(int) - act_tmp["Promo2SinceWeek"])).clip(lower=0),
    )

    scalers = artifacts["scalers"]
    pt = artifacts["power_transformer"]
    robust_cols = scalers["robust"]["columns"]
    scaled_block = pd.DataFrame(scalers["robust"]["scaler"].transform(act_tmp[robust_cols]), columns=robust_cols)
    pt_cols = list(pt.feature_names_in_)
    after_block = pd.DataFrame(pt.transform(scaled_block[pt_cols]), columns=pt_cols)

    skew_df = pd.DataFrame({
        "Feature": pt_cols,
        "SkewBefore": [round(float(scaled_block[c].skew()), 3) for c in pt_cols],
        "SkewAfter": [round(float(after_block[c].skew()), 3) for c in pt_cols],
        "Lambda": [round(float(lmb), 3) for lmb in pt.lambdas_],
    })

    return {
        "feature_cols": feature_cols,
        "test_meta": test_meta,
        "live_benchmark_df": live_benchmark_df,
        "saved_metrics_df": saved_metrics_df,
        "rf_fi": rf_fi,
        "dt_fi": dt_fi,
        "lr_coefs": lr_coefs,
        "skew_df": skew_df,
    }


def transform_scenario_rows(
    rows: list[dict],
    artifacts: dict,
    stats: dict,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Run exact saved 02-08 preprocessing transformations on one or more raw scenario dicts."""
    df = pd.DataFrame(rows)
    dt = pd.to_datetime(df["Date"]).dt

    df["Year"] = dt.year
    df["Month"] = dt.month
    df["Day"] = dt.day
    df["WeekOfYear"] = dt.isocalendar().week.astype(int)
    df["Quarter"] = dt.quarter
    df["DayOfWeek"] = dt.dayofweek + 1  # 1=Mon .. 7=Sun matching Rossmann
    df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype(int)
    df["IsMonthStart"] = dt.is_month_start.astype(int)
    df["IsMonthEnd"] = dt.is_month_end.astype(int)
    df["IncompleteHistory"] = df["Store"].isin(stats["incomplete_stores"]).astype(int)
    df["IsStateHoliday"] = (df["StateHoliday"].astype(str) != "0").astype(int)

    if "Customers" not in df.columns:
        df["Customers"] = 0.0

    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(stats["med_comp_dist"]).astype("float64")
    df["CompetitionOpenSinceMonth"] = df["CompetitionOpenSinceMonth"].fillna(stats["mode_comp_month"]).astype("float64")
    df["CompetitionOpenSinceYear"] = df["CompetitionOpenSinceYear"].fillna(stats["mode_comp_year"]).astype("float64")
    df.loc[df["CompetitionOpenSinceYear"] == 1900, "CompetitionOpenSinceYear"] = float(stats["replacement_1900_year"])

    df["CompetitionOpenMonths"] = (
        (df["Year"] - df["CompetitionOpenSinceYear"]) * 12
        + (df["Month"] - df["CompetitionOpenSinceMonth"])
    ).clip(lower=0).astype("float64")

    df["Promo2SinceWeek"] = pd.to_numeric(df["Promo2SinceWeek"], errors="coerce").fillna(0.0).astype("float64")
    df["Promo2SinceYear"] = pd.to_numeric(df["Promo2SinceYear"], errors="coerce").fillna(0.0).astype("float64")
    df["Promo2OpenWeeks"] = 0.0
    df["IsPromo2Month"] = 0

    no_p2 = df["Promo2"] == 0
    df.loc[no_p2, ["Promo2SinceWeek", "Promo2SinceYear", "Promo2OpenWeeks"]] = 0.0
    df.loc[no_p2, "PromoInterval"] = "None"
    df.loc[no_p2, "IsPromo2Month"] = 0

    has_p2 = ~no_p2
    if has_p2.any():
        p2_weeks = (df.loc[has_p2, "Year"] - df.loc[has_p2, "Promo2SinceYear"]) * 52 + (
            df.loc[has_p2, "WeekOfYear"] - df.loc[has_p2, "Promo2SinceWeek"]
        )
        df.loc[has_p2, "Promo2OpenWeeks"] = p2_weeks.clip(lower=0).astype("float64")
        is_p2_month = []
        for idx in df.index[has_p2]:
            intervals = str(df.loc[idx, "PromoInterval"]).replace("Sept", "Sep").split(",")
            m_abbr = calendar.month_abbr[int(df.loc[idx, "Month"])]
            w_val = float(p2_weeks.loc[idx])
            is_p2_month.append(int((m_abbr in intervals) and (w_val >= 0)))
        df.loc[has_p2, "IsPromo2Month"] = is_p2_month

    scalers = artifacts["scalers"]
    for grp in ("robust", "minmax", "standard", "promo2_standard"):
        cols = scalers[grp]["columns"]
        df[cols] = df[cols].astype("float64")

    df[scalers["robust"]["columns"]] = scalers["robust"]["scaler"].transform(df[scalers["robust"]["columns"]])
    df[scalers["minmax"]["columns"]] = scalers["minmax"]["scaler"].transform(df[scalers["minmax"]["columns"]])
    df[scalers["standard"]["columns"]] = scalers["standard"]["scaler"].transform(df[scalers["standard"]["columns"]])
    if has_p2.any():
        df.loc[has_p2, scalers["promo2_standard"]["columns"]] = scalers["promo2_standard"]["scaler"].transform(
            df.loc[has_p2, scalers["promo2_standard"]["columns"]]
        )

    cats = df[CATEGORICAL_COLUMNS].astype("string")
    cats["PromoInterval"] = cats["PromoInterval"].fillna("None")
    enc_arr = artifacts["encoder"].transform(cats)
    enc_df = pd.DataFrame(
        enc_arr,
        columns=artifacts["encoder"].get_feature_names_out(CATEGORICAL_COLUMNS),
        index=df.index,
    )
    df = pd.concat([df.drop(columns=CATEGORICAL_COLUMNS), enc_df], axis=1)

    pt_cols = list(artifacts["power_transformer"].feature_names_in_)
    df[pt_cols] = artifacts["power_transformer"].transform(df[pt_cols])

    raw_means = np.array([
        r.get("CustomStoreMeanSales", stats["store_means_dict"].get(int(r["Store"]), stats["global_train_mean"]))
        for r in rows
    ])
    df["StoreMeanSales"] = (raw_means - stats["sm_scaler_mean"]) / stats["sm_scaler_scale"]

    return df[feature_cols]
