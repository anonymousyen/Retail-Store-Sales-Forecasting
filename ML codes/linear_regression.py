
"""Rossmann Store Sales Prediction - Linear Regression."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

plt.rcParams["figure.figsize"] = (7, 4)


# 1. Evaluate model performance
def evaluate(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        "RMSE": round(rmse, 3),
        "MAE": round(mae, 3),
        "R2": round(r2, 4),
        "R2_pct": round(r2 * 100, 2),
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Load data
    train_data = pd.read_csv(DATA_DIR / "train_ready.csv")
    test_data = pd.read_csv(DATA_DIR / "test_ready.csv")

    X_train = train_data.drop(columns=["Sales"])
    y_train = train_data["Sales"]

    X_test = test_data.drop(columns=["Sales"])
    y_test = test_data["Sales"]

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    # 3. Check data
    print("\nMissing values in train:", X_train.isna().sum().sum())
    print("Missing values in test:", X_test.isna().sum().sum())
    print("Same columns:", list(X_train.columns) == list(X_test.columns))

    # 4. Sales distribution plot
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))

    y_train.hist(bins=60, ax=ax[0])
    ax[0].set_title("Sales Distribution - Train")

    y_test.hist(bins=60, ax=ax[1])
    ax[1].set_title("Sales Distribution - Test")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "linear_regression_sales_dist.png")
    plt.close()

    # 5. Train Linear Regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 6. Make predictions
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    # 7. Evaluate model
    train_metrics = evaluate(y_train, train_predictions)
    test_metrics = evaluate(y_test, test_predictions)

    comparison = pd.DataFrame(
        [train_metrics, test_metrics],
        index=["Train", "Test"]
    )

    print("\nLinear Regression Results:")
    print(comparison.to_string())

    print(
        f"\nModel Quality (Test R2): "
        f"{test_metrics['R2_pct']}%"
    )

    # 8. Actual vs Predicted and Residuals plots
    test_predictions_clipped = np.clip(test_predictions, 0, None)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    sample_size = min(5000, len(y_test))
    indices = np.random.RandomState(42).choice(
        len(y_test),
        sample_size,
        replace=False
    )

    ax[0].scatter(
        y_test.iloc[indices],
        test_predictions_clipped[indices],
        s=4,
        alpha=0.4
    )

    limits = [0, y_test.max()]
    ax[0].plot(limits, limits, "r--", label="Perfect Prediction")
    ax[0].set_xlabel("Actual Sales")
    ax[0].set_ylabel("Predicted Sales")
    ax[0].set_title("Actual vs Predicted")
    ax[0].legend()

    residuals = y_test - test_predictions_clipped

    ax[1].hist(residuals, bins=60)
    ax[1].axvline(0, color="r", linestyle="--")
    ax[1].set_xlabel("Residual")
    ax[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "linear_regression_diagnostics.png")
    plt.close()

    # 9. Feature coefficients plot
    coefficients = pd.Series(
        model.coef_,
        index=X_train.columns
    ).sort_values(key=abs, ascending=False)

    top_coefficients = coefficients.head(15)[::-1]

    plt.figure(figsize=(7, 5))

    plt.barh(
        top_coefficients.index,
        top_coefficients.values
    )

    plt.title("Top 15 Feature Coefficients")
    plt.xlabel("Coefficient")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "linear_regression_top_coefficients.png"
    )
    plt.close()

    # 10. Save model and results
    model_path = MODELS_DIR / "linear_regression.joblib"
    metrics_path = REPORTS_DIR / "linear_regression_metrics.csv"
    coefficients_path = REPORTS_DIR / "linear_regression_coefficients.csv"

    joblib.dump(model, model_path, compress=3)

    comparison.to_csv(metrics_path)
    coefficients.to_csv(
        coefficients_path,
        header=["coefficient"]
    )

    print("\nFiles saved successfully:")
    print("Model:", model_path)
    print("Metrics:", metrics_path)
    print("Coefficients:", coefficients_path)


if __name__ == "__main__":
    main()
