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


def main():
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

    train_rmse = root_mean_squared_error(y_train, train_preds)
    train_r2 = r2_score(y_train, train_preds)
    test_rmse = root_mean_squared_error(y_test, test_preds)
    test_mae = mean_absolute_error(y_test, test_preds)
    test_r2 = r2_score(y_test, test_preds)

    mape = mean_absolute_percentage_error(y_test, test_preds) * 100
    rmspe = np.sqrt(np.mean(((y_test - test_preds) / y_test) ** 2)) * 100
    within_20 = (np.abs(y_test - test_preds) / y_test <= 0.20).mean() * 100

    print(f"Train RMSE : {train_rmse:.2f} | R2: {train_r2:.4f} ({train_r2 * 100:.2f}%)")
    print(f"Test  RMSE : {test_rmse:.2f} | MAE: {test_mae:.2f} | R2: {test_r2:.4f} ({test_r2 * 100:.2f}%)")
    print(f"Test  MAPE : {mape:.2f}% | Accuracy (100 - MAPE): {100 - mape:.2f}%")
    print(f"Test  RMSPE: {rmspe:.2f}% | Within +-20%: {within_20:.2f}%")

    # 4. Save model artifact
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(rf, model_path, compress=3)
    print(f"Saved model -> {model_path}")

    # 5. Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sample_idx = y_test.sample(min(5000, len(y_test)), random_state=42).index
    pos = y_test.index.get_indexer(sample_idx)
    axes[0, 0].scatter(y_test.iloc[pos], test_preds[pos], alpha=0.25, s=12, color="steelblue")
    lim = [0, max(y_test.max(), test_preds.max())]
    axes[0, 0].plot(lim, lim, "r--", lw=1.5, label="Perfect prediction")
    axes[0, 0].set_title("Actual vs. Predicted Sales (Test Sample)")
    axes[0, 0].set_xlabel("Actual Sales (€)")
    axes[0, 0].set_ylabel("Predicted Sales (€)")
    axes[0, 0].legend()

    errors = test_preds - y_test
    axes[0, 1].hist(errors, bins=60, range=(-6000, 6000), color="seagreen", edgecolor="white")
    axes[0, 1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[0, 1].set_title("Prediction Error Distribution (Test)")
    axes[0, 1].set_xlabel("Predicted - Actual (€)")
    axes[0, 1].set_ylabel("Count")

    importances = pd.Series(rf.feature_importances_, index=X_train.columns).nlargest(12)
    importances.sort_values().plot(kind="barh", ax=axes[1, 0], color="darkorange")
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
    plt.show()


if __name__ == "__main__":
    main()
