"""Random Forest Regressor for Rossmann Store Sales Forecasting."""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"


def eval_metrics(y_true, y_pred) -> dict:
    """Compute regression and percentage accuracy metrics."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)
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


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load model-ready train and test CSVs
    train_df = pd.read_csv(DATA_DIR / "train_ready.csv")
    test_df = pd.read_csv(DATA_DIR / "test_ready.csv")

    X_train, y_train = train_df.drop(columns=["Sales"]), train_df["Sales"]
    X_test, y_test = test_df.drop(columns=["Sales"]), test_df["Sales"]

    # 2. Train Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=50,
        max_depth=14,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)

    # 3. Evaluate on train and unseen test splits
    train_preds = rf.predict(X_train)
    test_preds = rf.predict(X_test)
    train_scores = eval_metrics(y_train, train_preds)
    test_scores = eval_metrics(y_test, test_preds)

    comparison = pd.DataFrame([
        {"Dataset": "Train", **train_scores},
        {"Dataset": "Test", **test_scores},
    ])
    print("\nTrain vs Test Evaluation:")
    print(comparison.to_string(index=False))

    # 4. Save model artifact, metrics, and feature importances
    importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)

    model_path = MODELS_DIR / "random_forest.joblib"
    metrics_path = REPORTS_DIR / "random_forest_metrics.csv"
    fi_path = REPORTS_DIR / "random_forest_feature_importance.csv"
    fig_path = REPORTS_DIR / "random_forest_diagnostics.png"

    joblib.dump(rf, model_path, compress=3)
    comparison.to_csv(metrics_path, index=False)
    importances.to_csv(fi_path, header=["importance"])

    print(f"\nSaved model   -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved import. -> {fi_path}")

    # 5. Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sample_idx = y_test.sample(min(5000, len(y_test)), random_state=42).index
    pos = y_test.index.get_indexer(sample_idx)
    axes[0, 0].scatter(y_test.iloc[pos], test_preds[pos], alpha=0.25, s=12, color="steelblue")
    lim = [0, max(y_test.max(), test_preds.max())]
    axes[0, 0].plot(lim, lim, "r--", lw=1.5, label="Perfect prediction")
    axes[0, 0].set_title(f"Actual vs. Predicted Sales (Test R² = {test_scores['R2_pct']:.2f}%)")
    axes[0, 0].set_xlabel("Actual Sales (€)")
    axes[0, 0].set_ylabel("Predicted Sales (€)")
    axes[0, 0].legend()

    errors = test_preds - y_test
    axes[0, 1].hist(errors, bins=60, range=(-6000, 6000), color="seagreen", edgecolor="white")
    axes[0, 1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[0, 1].set_title("Prediction Error Distribution (Test)")
    axes[0, 1].set_xlabel("Predicted - Actual (€)")
    axes[0, 1].set_ylabel("Count")

    importances.head(12).sort_values().plot(kind="barh", ax=axes[1, 0], color="darkorange")
    axes[1, 0].set_title("Top 12 Feature Importances (Random Forest)")
    axes[1, 0].set_xlabel("Importance")

    pct_err = (np.abs(y_test - test_preds) / y_test) * 100
    axes[1, 1].hist(pct_err.clip(upper=60), bins=50, color="mediumpurple", edgecolor="white")
    axes[1, 1].axvline(20, color="red", linestyle="--", lw=1.5, label="20% threshold")
    axes[1, 1].set_title(f"Absolute % Error Distribution (Median: {pct_err.median():.1f}%)")
    axes[1, 1].set_xlabel("Absolute Error (%) [clipped at 60%]")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(fig_path, dpi=140)
    plt.close(fig)
    print(f"Saved plots   -> {fig_path}")


if __name__ == "__main__":
    main()
