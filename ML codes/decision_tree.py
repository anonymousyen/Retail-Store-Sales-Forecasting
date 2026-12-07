"""Decision Tree Regressor for Rossmann Store Sales Forecasting."""

from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"


def build_time_cv_folds(X_train: pd.DataFrame, n_folds: int = 3, block_weeks: int = 6):
    """Reconstruct dates from scaled Year/Month/Day only to form expanding time CV folds."""
    years = dict(zip(sorted(X_train["Year"].unique()), [2013, 2014, 2015]))
    dates = pd.to_datetime(
        dict(
            year=X_train["Year"].map(years),
            month=(X_train["Month"] * 11).round().astype(int) + 1,
            day=(X_train["Day"] * 30).round().astype(int) + 1,
        )
    )
    end = dates.max()
    folds = []
    for k in range(n_folds, 0, -1):
        v_end = end - pd.Timedelta(weeks=block_weeks * (k - 1))
        v_start = v_end - pd.Timedelta(weeks=block_weeks) + pd.Timedelta(days=1)
        tr_idx = np.where(dates < v_start)[0]
        va_idx = np.where((dates >= v_start) & (dates <= v_end))[0]
        folds.append((tr_idx, va_idx))
        print(f"CV fold: val {v_start.date()} -> {v_end.date()} | train={len(tr_idx):,} val={len(va_idx):,}")
    return folds


def eval_metrics(y_true, y_pred) -> dict:
    """Compute regression and percentage accuracy metrics."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)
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


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load prepared train and test sets
    train_ready = pd.read_csv(DATA_DIR / "train_ready.csv")
    test_ready = pd.read_csv(DATA_DIR / "test_ready.csv")

    X_train, y_train = train_ready.drop(columns=["Sales"]), train_ready["Sales"]
    X_test, y_test = test_ready.drop(columns=["Sales"]), test_ready["Sales"]
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    # 2. Data integrity validation
    assert list(X_train.columns) == list(X_test.columns), "Train/Test feature columns do not match."
    assert X_train.isna().sum().sum() == 0 and X_test.isna().sum().sum() == 0, "Missing feature values found."
    assert y_train.notna().all() and y_test.notna().all(), "Missing values found in Sales."

    # 3. Time-based hyperparameter tuning (drop absolute_error for speed & squared-error alignment)
    cv_folds = build_time_cv_folds(X_train)
    param_distributions = {
        "max_depth": [8, 10, 12, 14, 16],
        "min_samples_split": randint(2, 31),
        "min_samples_leaf": randint(10, 51),
        "max_features": [None, "sqrt", 0.7, 0.9],
        "criterion": ["squared_error"],
    }

    search = RandomizedSearchCV(
        estimator=DecisionTreeRegressor(random_state=RANDOM_STATE),
        param_distributions=param_distributions,
        n_iter=15,
        scoring="neg_root_mean_squared_error",
        cv=cv_folds,
        random_state=RANDOM_STATE,
        n_jobs=6,
        pre_dispatch="2*n_jobs",
        verbose=1,
        refit=False,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    print(f"\nSearch time: {time.time() - t0:.1f}s")
    print("Best parameters:", search.best_params_)
    print(f"Best CV RMSE: {-search.best_score_:,.2f}")

    # 4. Fit final tuned model on complete training data
    best_model = DecisionTreeRegressor(**search.best_params_, random_state=RANDOM_STATE)
    best_model.fit(X_train, y_train)
    print(f"Final tree depth: {best_model.get_depth()} | Leaves: {best_model.get_n_leaves():,}")

    # 5. Evaluate train vs unseen test holdout
    train_pred = best_model.predict(X_train)
    test_pred = best_model.predict(X_test)
    train_scores = eval_metrics(y_train, train_pred)
    test_scores = eval_metrics(y_test, test_pred)

    comparison = pd.DataFrame([
        {"Dataset": "Train", **train_scores},
        {"Dataset": "Test", **test_scores},
    ])
    print("\nTrain vs Test Evaluation:")
    print(comparison.to_string(index=False))

    # 6. Feature importance + save artifacts
    feature_importance = pd.Series(
        best_model.feature_importances_, index=X_train.columns
    ).sort_values(ascending=False)

    print("\nTop 10 Features:")
    print(feature_importance.head(10).round(4))

    model_path = MODELS_DIR / "decision_tree.joblib"
    joblib.dump(best_model, model_path, compress=3)
    comparison.to_csv(REPORTS_DIR / "decision_tree_metrics.csv", index=False)
    feature_importance.to_csv(REPORTS_DIR / "decision_tree_feature_importance.csv", header=["importance"])

    print(f"\nSaved model   -> {model_path}")
    print(f"Saved metrics -> {REPORTS_DIR / 'decision_tree_metrics.csv'}")

    # 7. Diagnostic visualizations
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    feature_importance.head(15).sort_values().plot(kind="barh", ax=axes[0], color="#3B6EA5")
    axes[0].set_title("Top 15 Feature Importances — Decision Tree")
    axes[0].set_xlabel("Importance")

    sample_size = min(3000, len(y_test))
    sample_idx = np.random.default_rng(RANDOM_STATE).choice(len(y_test), size=sample_size, replace=False)
    axes[1].scatter(y_test.iloc[sample_idx], test_pred[sample_idx], alpha=0.3, s=14, color="steelblue")
    lim = [0, max(y_test.max(), test_pred.max())]
    axes[1].plot(lim, lim, "r--", lw=1.5, label="Perfect prediction")
    axes[1].set_title(f"Actual vs Predicted Sales (Test R² = {test_scores['R2_pct']:.2f}%)")
    axes[1].set_xlabel("Actual Sales (€)")
    axes[1].set_ylabel("Predicted Sales (€)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "decision_tree_diagnostics.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
