"""09 - Rossmann Store Sales Prediction: Linear Regression (faithful conversion of original notebook)."""

from pathlib import Path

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

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

pd.set_option("display.max_columns", 50)
plt.rcParams["figure.figsize"] = (7, 4)


def evaluate(y_true, y_pred):
    """Evaluate regression predictions (clipped >= 0) with standard & percentage metrics."""
    y_pred = np.clip(y_pred, 0, None)  # sales cannot be negative
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    rmspe = np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2)) * 100
    within_20 = (np.abs(y_true - y_pred) / y_true <= 0.20).mean() * 100
    return {
        "RMSE": round(float(rmse), 3),
        "MAE": round(float(mae), 3),
        "R2": round(float(r2), 4),
        "R2_pct": round(float(r2 * 100), 2),
        "MAPE_pct": round(float(mape), 2),
        "Accuracy_pct": round(float(100.0 - mape), 2),
        "RMSPE_pct": round(float(rmspe), 2),
        "Within_20pct": round(float(within_20), 2),
    }


def add_interactions(df):
    """Create interaction features between Promo / StoreMeanSales and calendar or store groups."""
    df = df.copy()
    dow = [c for c in df.columns if c.startswith("DayOfWeek_")]
    stype = [c for c in df.columns if c.startswith("StoreType_")]
    for c in dow:
        df[f"Promo_x_{c}"] = df["Promo"] * df[c]
        df[f"StoreMeanSales_x_{c}"] = df["StoreMeanSales"] * df[c]
    for c in stype:
        df[f"Promo_x_{c}"] = df["Promo"] * df[c]
    for c in ["Promo", "IsWeekend", "IsStateHoliday"]:
        df[f"StoreMeanSales_x_{c}"] = df["StoreMeanSales"] * df[c]
    return df


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Setup and loading the data (local repo paths replacing Colab drive mount)
    train_ready = pd.read_csv(DATA_DIR / "train_ready.csv")
    test_ready = pd.read_csv(DATA_DIR / "test_ready.csv")

    X_train, y_train = train_ready.drop(columns=["Sales"]), train_ready["Sales"]
    X_test, y_test = test_ready.drop(columns=["Sales"]), test_ready["Sales"]
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    # 2. Quick data check
    print("Missing values (train):", int(X_train.isna().sum().sum()))
    print("Missing values (test): ", int(X_test.isna().sum().sum()))
    print("Same columns in train and test:", list(X_train.columns) == list(X_test.columns))
    print("Non-numeric columns:", list(X_train.select_dtypes(exclude="number").columns))
    print(y_train.describe().round(1))

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    y_train.hist(bins=60, ax=ax[0])
    ax[0].set_title("Distribution of Sales (train)")
    y_test.hist(bins=60, ax=ax[1], color="tab:orange")
    ax[1].set_title("Distribution of Sales (test)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "linear_regression_sales_dist.png", dpi=140)
    plt.close(fig)

    # 3. Baseline model
    results = {}
    results["Baseline (mean)"] = evaluate(y_test, np.full(len(y_test), y_train.mean()))
    print("\nBaseline:")
    print(pd.DataFrame(results).T.to_string())

    # 4. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    pred_train = lr.predict(X_train)
    pred_test = lr.predict(X_test)

    # 5. Evaluation
    results["Linear Regression"] = evaluate(y_test, pred_test)

    comparison = pd.DataFrame({
        "Train": evaluate(y_train, pred_train),
        "Test": evaluate(y_test, pred_test),
    }).T
    print("\nLinear Regression (Train vs Test):")
    print(comparison.to_string())
    print("\nRunning Comparison:")
    print(pd.DataFrame(results).T.to_string())

    # Clipped predictions used consistently in both scatter and residual plots
    pred_test_clipped = np.clip(pred_test, 0, None)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    idx = np.random.RandomState(42).choice(len(y_test), 5000, replace=False)
    ax[0].scatter(y_test.iloc[idx], pred_test_clipped[idx], s=4, alpha=0.4)
    lims = [0, y_test.max()]
    ax[0].plot(lims, lims, "r--", label="Perfect prediction")
    ax[0].set_xlabel("Actual Sales")
    ax[0].set_ylabel("Predicted Sales")
    ax[0].set_title("Actual vs Predicted (test)")
    ax[0].legend()

    residuals = y_test - pred_test_clipped
    ax[1].hist(residuals, bins=60)
    ax[1].axvline(0, color="r", linestyle="--")
    ax[1].set_xlabel("Residual (actual - clipped predicted)")
    ax[1].set_title("Residual distribution (test)")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "linear_regression_diagnostics.png", dpi=140)
    plt.close(fig)

    # 6. Interpreting the coefficients
    coefs = pd.Series(lr.coef_, index=X_train.columns).sort_values(key=abs, ascending=False)
    top = coefs.head(15)[::-1]

    fig = plt.figure(figsize=(7, 5))
    plt.barh(top.index, top.values, color=["tab:green" if v > 0 else "tab:red" for v in top.values])
    plt.title("Top 15 coefficients (Linear Regression)")
    plt.xlabel("Coefficient")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "linear_regression_top_coefficients.png", dpi=140)
    plt.close(fig)

    # 7. Regularization (Ridge and Lasso)
    reg_rows = []
    for name, Model, alphas in [
        ("Ridge", Ridge, [0.1, 1, 10, 100, 1000]),
        ("Lasso", Lasso, [0.1, 1, 10]),
    ]:
        for a in alphas:
            m = Model(alpha=a, **({"max_iter": 5000} if name == "Lasso" else {})).fit(X_train, y_train)
            reg_rows.append({"Model": f"{name} (alpha={a})", **evaluate(y_test, m.predict(X_test))})

    reg_df = pd.DataFrame(reg_rows).set_index("Model")
    print("\nRegularization Sweep (Ridge & Lasso on base features):")
    print(reg_df.to_string())

    # 8. Improving the model with interaction features
    X_train_int = add_interactions(X_train)
    X_test_int = add_interactions(X_test)
    print(f"\nFeatures: {X_train.shape[1]} -> {X_train_int.shape[1]}")

    lr_int = LinearRegression().fit(X_train_int, y_train)
    pred_train_int = lr_int.predict(X_train_int)
    pred_test_int = lr_int.predict(X_test_int)

    int_comparison = pd.DataFrame({
        "Train": evaluate(y_train, pred_train_int),
        "Test": evaluate(y_test, pred_test_int),
    }).T
    print("\nLinear Regression + interactions (Train vs Test):")
    print(int_comparison.to_string())

    results["Linear Regression + interactions"] = evaluate(y_test, pred_test_int)

    # 9. Final comparison and conclusions
    # Note: StoreMeanSales was computed from train data only inside 08_pipeline.py (no target leakage).
    final = pd.DataFrame(results).T
    print("\nFinal Model Comparison (Test Set):")
    print(final.to_string())

    ax = final[["RMSE", "MAE"]].plot(kind="bar", figsize=(8, 4), rot=15)
    ax.set_title("Test error by model (lower is better)")
    ax.set_ylabel("Error (Sales units)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "linear_regression_comparison.png", dpi=140)
    plt.close(ax.get_figure())

    # Save model & CSV outputs for repo parity
    int_coefs = pd.Series(lr_int.coef_, index=X_train_int.columns).sort_values(key=abs, ascending=False)
    model_path = MODELS_DIR / "linear_regression.joblib"
    metrics_path = REPORTS_DIR / "linear_regression_metrics.csv"
    coefs_path = REPORTS_DIR / "linear_regression_coefficients.csv"

    joblib.dump(lr_int, model_path, compress=3)
    final.reset_index(names="Model").to_csv(metrics_path, index=False)
    int_coefs.to_csv(coefs_path, header=["coefficient"])

    print(f"\nSaved model   -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved coefs   -> {coefs_path}")


if __name__ == "__main__":
    main()
