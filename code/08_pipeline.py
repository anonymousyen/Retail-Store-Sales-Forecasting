"""08 - Full Preprocessing Pipeline for Rossmann Store Sales Forecasting."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from pipeline_loader import load_stage_data

VALID_DAYS = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_transformed.csv"
TRAIN_OUT = ROOT_DIR / "data" / "train_ready.csv"
TEST_OUT = ROOT_DIR / "data" / "test_ready.csv"


def main():
    # Load transformed dataset if present on disk, or compute upstream steps in memory from train.csv
    df = load_stage_data(
        DATA_PATH,
        "06_numerical_feature_transformation.py",
        {"low_memory": False},
    )
    df["Date"] = pd.to_datetime(df["Date"])
    print(f"Loaded shape: {df.shape} | Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")

    # 2. Time-based train / test split (last 42 days >= 2015-06-20)
    cutoff = df["Date"].max() - pd.Timedelta(days=VALID_DAYS - 1)
    train = df[df["Date"] < cutoff].copy()
    test = df[df["Date"] >= cutoff].copy()
    print(f"Train: {train['Date'].min().date()} -> {train['Date'].max().date()} ({len(train):,} rows)")
    print(f"Test : {test['Date'].min().date()} -> {test['Date'].max().date()} ({len(test):,} rows)")

    # 3. Replace raw Store ID with train-only scaled StoreMeanSales
    store_means = train.groupby("Store")["Sales"].mean()
    global_mean = train["Sales"].mean()

    train["StoreMeanSales"] = train["Store"].map(store_means)
    test["StoreMeanSales"] = test["Store"].map(store_means).fillna(global_mean)

    sc = StandardScaler()
    train["StoreMeanSales"] = sc.fit_transform(train[["StoreMeanSales"]])
    test["StoreMeanSales"] = sc.transform(test[["StoreMeanSales"]])

    # 4. Drop non-model / leakage columns (Date, Store ID, Customers)
    unused_cols = ["Date", "Store", "Customers"]
    train_ready = train.drop(columns=unused_cols)
    test_ready = test.drop(columns=unused_cols)

    X_train, y_train = train_ready.drop(columns=["Sales"]), train_ready["Sales"]
    X_test, y_test = test_ready.drop(columns=["Sales"]), test_ready["Sales"]

    # 5. Validate & export CSVs
    assert X_train.isna().sum().sum() == 0 and X_test.isna().sum().sum() == 0
    assert list(X_train.columns) == list(X_test.columns)
    assert np.isfinite(X_train.to_numpy()).all() and np.isfinite(X_test.to_numpy()).all()
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)

    print(f"X_train: {X_train.shape} | y_train: {y_train.shape}")
    print(f"X_test : {X_test.shape}  | y_test : {y_test.shape}")

    train_ready.to_csv(TRAIN_OUT, index=False)
    test_ready.to_csv(TEST_OUT, index=False)

    assert pd.read_csv(TRAIN_OUT, nrows=5).shape[1] == train_ready.shape[1]
    assert pd.read_csv(TEST_OUT, nrows=5).shape[1] == test_ready.shape[1]

    print(f"Saved -> {TRAIN_OUT} ({len(train_ready):,} rows, {train_ready.shape[1]} cols)")
    print(f"Saved -> {TEST_OUT}  ({len(test_ready):,} rows, {test_ready.shape[1]} cols)")


if __name__ == "__main__":
    main()
