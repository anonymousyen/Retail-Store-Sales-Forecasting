"""Linear Regression (OLS + Regularization + Interactions) for Rossmann Store Sales Forecasting."""

from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

RANDOM_STATE = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

# Drop one reference category per one-hot group plus exact linear combinations
# (IsWeekend = DayOfWeek_6 + DayOfWeek_7; IsStateHoliday = 1 - StateHoliday_0; Promo2 = 1 - PromoInterval_None)
# so OLS weights are uniquely identifiable without changing predictions.
REDUNDANT_BASE_COLS = (
    "StoreType_a",
    "Assortment_a",
    "StateHoliday_0",
    "PromoInterval_None",
    "DayOfWeek_1",
    "IsWeekend",
    "IsStateHoliday",
    "Promo2",
)


def prepare_full_rank_base(df: pd.DataFrame) -> pd.DataFrame:
    """Drop redundant OHE reference columns and exact linear combinations."""
    cols_to_drop = [c for c in REDUNDANT_BASE_COLS if c in df.columns]
    return df.drop(columns=cols_to_drop).copy()


def build_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build full-rank interaction features capturing promo/weekday/store heterogeneity."""
    out = prepare_full_rank_base(df)

    # Non-reference weekday and store-type indicators (references: DayOfWeek_1, StoreType_a)
    dow_cols = sorted(c for c in out.columns if c.startswith("DayOfWeek_"))
    stype_cols = sorted(c for c in out.columns if c.startswith("StoreType_"))

    for col in dow_cols:
        promo_dow = df["Promo"] * df[col]
        # Rossmann promotions do not run on weekends (DayOfWeek 6/7); skip all-zero columns
        if promo_dow.any():
            out[f"Promo_x_{col}"] = promo_dow
        out[f"StoreMeanSales_x_{col}"] = df["StoreMeanSales"] * df[col]

    for col in stype_cols:
        promo_stype = df["Promo"] * df[col]
        if promo_stype.any():
            out[f"Promo_x_{col}"] = promo_stype

    out["StoreMeanSales_x_Promo"] = df["StoreMeanSales"] * df["Promo"]
    if "IsStateHoliday" in df.columns:
        out["StoreMeanSales_x_IsStateHoliday"] = df["StoreMeanSales"] * df["IsStateHoliday"]
    return out


def eval_metrics(y_true, y_pred) -> dict:
    """Compute regression and percentage accuracy metrics with non-negative sales clipping."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    rmse = float(np.sqrt(mean_squared_error(y_arr, p_arr)))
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


def evaluate_fit(
    label: str,
    estimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Fit an estimator and evaluate both Train and Test splits."""
    t0 = time.time()
    estimator.fit(X_train, y_train)
    elapsed = time.time() - t0
    pred_train = np.clip(estimator.predict(X_train), 0.0, None)
    pred_test = np.clip(estimator.predict(X_test), 0.0, None)
    train_scores = {"Model": label, "Split": "Train", "FitSec": round(elapsed, 2), **eval_metrics(y_train, pred_train)}
    test_scores = {"Model": label, "Split": "Test", "FitSec": round(elapsed, 2), **eval_metrics(y_test, pred_test)}
    return {"train": train_scores, "test": test_scores}, pred_train, pred_test


def save_diagnostics(
    y_test: pd.Series,
    pred_test: np.ndarray,
    coefs: pd.Series,
    test_comparison: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create and save a 2x2 diagnostic figure (predictions, residuals, coefs, model comparison)."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # 1. Actual vs Predicted (clipped test sample)
    sample_n = min(5000, len(y_test))
    sample_idx = np.random.default_rng(RANDOM_STATE).choice(len(y_test), size=sample_n, replace=False)
    axes[0, 0].scatter(y_test.iloc[sample_idx], pred_test[sample_idx], s=8, alpha=0.3, color="#2563EB")
    lims = [0, max(y_test.max(), pred_test.max())]
    axes[0, 0].plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
    axes[0, 0].set_title("Actual vs Predicted Sales (OLS + Interactions)")
    axes[0, 0].set_xlabel("Actual Sales (€)")
    axes[0, 0].set_ylabel("Predicted Sales (€)")
    axes[0, 0].legend()

    # 2. Clipped residual distribution (consistent with evaluated predictions)
    residuals = y_test.to_numpy(dtype=float) - pred_test
    axes[0, 1].hist(residuals, bins=60, range=(-6000, 6000), color="#0EA5E9", edgecolor="white")
    axes[0, 1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[0, 1].set_title(f"Test Residual Distribution (Mean: {residuals.mean():.1f}€)")
    axes[0, 1].set_xlabel("Actual - Clipped Predicted Sales (€)")
    axes[0, 1].set_ylabel("Count")

    # 3. Top 15 identifiable coefficients from full-rank interaction OLS
    top_coefs = coefs.head(15).iloc[::-1]
    colors = ["#16A34A" if v > 0 else "#DC2626" for v in top_coefs.values]
    axes[1, 0].barh(top_coefs.index, top_coefs.values, color=colors)
    axes[1, 0].axvline(0, color="#64748B", lw=0.8)
    axes[1, 0].set_title("Top 15 Coefficients (Full-Rank Interaction OLS)")
    axes[1, 0].set_xlabel("Coefficient Magnitude")

    # 4. Test RMSE across candidate models
    plot_df = test_comparison.sort_values("RMSE", ascending=False)
    axes[1, 1].barh(plot_df["Model"], plot_df["RMSE"], color="#7C3AED")
    axes[1, 1].set_title("Test RMSE Comparison (Lower is Better)")
    axes[1, 1].set_xlabel("Test RMSE (€)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load model-ready datasets (StoreMeanSales already computed on Train split only in 08_pipeline.py)
    train_df = pd.read_csv(DATA_DIR / "train_ready.csv")
    test_df = pd.read_csv(DATA_DIR / "test_ready.csv")

    X_train_raw, y_train = train_df.drop(columns=["Sales"]), train_df["Sales"]
    X_test_raw, y_test = test_df.drop(columns=["Sales"]), test_df["Sales"]
    print(f"Loaded Train: {X_train_raw.shape} | Test: {X_test_raw.shape}")

    assert list(X_train_raw.columns) == list(X_test_raw.columns), "Train/Test columns do not match."
    assert X_train_raw.isna().sum().sum() == 0 and X_test_raw.isna().sum().sum() == 0, "Missing feature values found."
    assert X_train_raw.select_dtypes(exclude="number").empty, "Non-numeric feature columns found."

    # 2. Full-rank base & interaction feature matrices
    X_train_base = prepare_full_rank_base(X_train_raw)
    X_test_base = prepare_full_rank_base(X_test_raw)
    X_train_int = build_interaction_features(X_train_raw)
    X_test_int = build_interaction_features(X_test_raw)
    print(f"Feature progression: Raw {X_train_raw.shape[1]} -> Full-Rank Base {X_train_base.shape[1]} -> Full-Rank Interactions {X_train_int.shape[1]}")

    all_rows = []

    # 3. Mean baseline (zero-learning reference)
    mean_pred = np.full(len(y_test), y_train.mean())
    all_rows.append({"Model": "Baseline (Train Mean)", "Split": "Test", "FitSec": 0.0, **eval_metrics(y_test, mean_pred)})

    # 4. Base OLS + Regularization sweep
    base_candidates = [
        ("Linear Regression (Base OLS)", LinearRegression()),
        ("Ridge (Base, alpha=1)", Ridge(alpha=1.0)),
        ("Ridge (Base, alpha=10)", Ridge(alpha=10.0)),
        ("Lasso (Base, alpha=1)", Lasso(alpha=1.0, max_iter=5000)),
    ]
    for name, est in base_candidates:
        scores, _, _ = evaluate_fit(name, est, X_train_base, y_train, X_test_base, y_test)
        all_rows.extend([scores["train"], scores["test"]])

    # 5. Interaction OLS + Regularization check (evaluated on BOTH Train and Test)
    lr_int = LinearRegression()
    int_candidates = [
        ("Linear Regression + Interactions", lr_int),
        ("Ridge + Interactions (alpha=1)", Ridge(alpha=1.0)),
        ("Ridge + Interactions (alpha=10)", Ridge(alpha=10.0)),
        ("Lasso + Interactions (alpha=1)", Lasso(alpha=1.0, max_iter=5000)),
    ]
    pred_test_best = None
    for name, est in int_candidates:
        scores, _, pred_te = evaluate_fit(name, est, X_train_int, y_train, X_test_int, y_test)
        all_rows.extend([scores["train"], scores["test"]])
        if est is lr_int:
            pred_test_best = pred_te

    metrics_df = pd.DataFrame(all_rows)
    test_summary = metrics_df[metrics_df["Split"] == "Test"].drop(columns=["Split"]).reset_index(drop=True)
    int_train_test = metrics_df[metrics_df["Model"] == "Linear Regression + Interactions"].reset_index(drop=True)

    print("\nTest Set Model Comparison:")
    print(test_summary.to_string(index=False))

    print("\nFinal Model (OLS + Interactions) Train vs Test:")
    print(int_train_test.to_string(index=False))

    # 6. Export coefficients, metrics, model, and diagnostic figure
    coefs = pd.Series(lr_int.coef_, index=X_train_int.columns).sort_values(key=abs, ascending=False)
    print("\nTop 10 Coefficients (Full-Rank OLS + Interactions):")
    print(coefs.head(10).round(2))

    model_path = MODELS_DIR / "linear_regression.joblib"
    metrics_path = REPORTS_DIR / "linear_regression_metrics.csv"
    coefs_path = REPORTS_DIR / "linear_regression_coefficients.csv"
    fig_path = REPORTS_DIR / "linear_regression_diagnostics.png"

    joblib.dump(lr_int, model_path, compress=3)
    metrics_df.to_csv(metrics_path, index=False)
    coefs.to_csv(coefs_path, header=["coefficient"])
    save_diagnostics(y_test, pred_test_best, coefs, test_summary, fig_path)

    print(f"\nSaved model       -> {model_path}")
    print(f"Saved metrics     -> {metrics_path}")
    print(f"Saved coefs       -> {coefs_path}")
    print(f"Saved diagnostics -> {fig_path}")


if __name__ == "__main__":
    main()
