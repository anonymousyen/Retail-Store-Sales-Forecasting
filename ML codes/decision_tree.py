"""Decision Tree Regressor for Rossmann Store Sales Forecasting."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.tree import DecisionTreeRegressor


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"


def eval_metrics(y_true, y_pred) -> dict:
    """Calculate regression evaluation metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    rmspe = np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2)) * 100
    within_20 = (np.abs(y_true - y_pred) / y_true <= 0.20).mean() * 100

    return {
        "RMSE": round(float(rmse), 2),
        "MAE": round(float(mae), 2),
        "R2": round(float(r2), 4),
        "R2_pct": round(float(r2 * 100), 2),
        "MAPE_pct": round(float(mape), 2),
        "Accuracy_pct": round(float(100 - mape), 2),
        "RMSPE_pct": round(float(rmspe), 2),
        "Within_20pct": round(float(within_20), 2),
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load prepared training and testing data
    train_df = pd.read_csv(DATA_DIR / "train_ready.csv")
    test_df = pd.read_csv(DATA_DIR / "test_ready.csv")

    X_train = train_df.drop(columns=["Sales"])
    y_train = train_df["Sales"]
    X_test = test_df.drop(columns=["Sales"])
    y_test = test_df["Sales"]

    # 2. Create and train the Decision Tree model
    model = DecisionTreeRegressor(
        max_depth=14,
        min_samples_leaf=10,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # 3. Make predictions
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    # 4. Evaluate the model
    train_scores = eval_metrics(y_train, train_preds)
    test_scores = eval_metrics(y_test, test_preds)

    comparison = pd.DataFrame([
        {"Dataset": "Train", **train_scores},
        {"Dataset": "Test", **test_scores},
    ])

    print("\nTrain vs Test Evaluation:")
    print(comparison.to_string(index=False))
    print(f"\nTree depth: {model.get_depth()}")
    print(f"Number of leaves: {model.get_n_leaves()}")

    # 5. Calculate feature importance
    importances = pd.Series(
        model.feature_importances_,
        index=X_train.columns,
    ).sort_values(ascending=False)

    # 6. Save model and evaluation results
    model_path = MODELS_DIR / "decision_tree.joblib"
    metrics_path = REPORTS_DIR / "decision_tree_metrics.csv"
    importance_path = REPORTS_DIR / "decision_tree_feature_importance.csv"
    figure_path = REPORTS_DIR / "decision_tree_diagnostics.png"

    joblib.dump(model, model_path, compress=3)
    comparison.to_csv(metrics_path, index=False)
    importances.to_csv(importance_path, header=["importance"])

    print(f"\nSaved model   -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved import. -> {importance_path}")

    # 7. Create diagnostic plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sample_idx = y_test.sample(min(5000, len(y_test)), random_state=42).index
    positions = y_test.index.get_indexer(sample_idx)

    axes[0, 0].scatter(
        y_test.iloc[positions],
        test_preds[positions],
        alpha=0.25,
        s=12,
        color="steelblue",
    )
    limits = [0, max(y_test.max(), test_preds.max())]
    axes[0, 0].plot(limits, limits, "r--", lw=1.5, label="Perfect prediction")
    axes[0, 0].set_title(
        f"Actual vs. Predicted Sales (Test R² = {test_scores['R2_pct']:.2f}%)"
    )
    axes[0, 0].set_xlabel("Actual Sales (€)")
    axes[0, 0].set_ylabel("Predicted Sales (€)")
    axes[0, 0].legend()

    errors = test_preds - y_test
    axes[0, 1].hist(errors, bins=60, range=(-6000, 6000), color="seagreen")
    axes[0, 1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[0, 1].set_title("Prediction Error Distribution (Test)")
    axes[0, 1].set_xlabel("Predicted - Actual (€)")
    axes[0, 1].set_ylabel("Count")

    importances.head(12).sort_values().plot(
        kind="barh",
        ax=axes[1, 0],
        color="darkorange",
    )
    axes[1, 0].set_title("Top 12 Feature Importances (Decision Tree)")
    axes[1, 0].set_xlabel("Importance")

    percentage_errors = (np.abs(y_test - test_preds) / y_test) * 100
    axes[1, 1].hist(
        percentage_errors.clip(upper=60),
        bins=50,
        color="mediumpurple",
    )
    axes[1, 1].axvline(
        20,
        color="red",
        linestyle="--",
        lw=1.5,
        label="20% threshold",
    )
    axes[1, 1].set_title(
        f"Absolute % Error Distribution (Median: {percentage_errors.median():.1f}%)"
    )
    axes[1, 1].set_xlabel("Absolute Error (%) [clipped at 60%]")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(figure_path, dpi=140)
    plt.close(fig)

    print(f"Saved plots   -> {figure_path}")


if __name__ == "__main__":
    main()
