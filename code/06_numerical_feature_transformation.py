"""06 - Numerical Feature Transformation for Rossmann Store Sales Forecasting."""

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

warnings.filterwarnings("ignore")
plt.rcParams["figure.figsize"] = (15, 6)

VALID_DAYS = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_after_categorical.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_transformed.csv"
TRANSFORMER_PATH = ROOT_DIR / "data" / "power_transformer.joblib"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found - run 07_categorical_features_handling.py first")

    # 1. Load data
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"])
    print("Shape:", df.shape, "| Missing values:", int(df.isna().sum().sum()))
    assert df.isna().sum().sum() == 0, "Unexpected missing values in input"

    # 2. Split by time and choose skewed continuous columns (|skew| > 0.75 on train)
    cutoff = df["Date"].max() - pd.Timedelta(days=VALID_DAYS - 1)
    is_train = df["Date"] < cutoff
    train = df[is_train]
    print(f"Cutoff: {cutoff.date()} | train rows: {is_train.sum():,} | val rows: {(~is_train).sum():,}")

    exclude = [
        "Sales", "Store", "Year", "Month", "Day", "WeekOfYear", "Quarter",
        "CompetitionOpenSinceMonth", "Promo2SinceWeek", "Promo2SinceYear",
    ]
    numeric = train.select_dtypes("number").columns
    binary = [c for c in numeric if set(train[c].unique()) <= {0, 1}]
    candidates = [c for c in numeric if c not in exclude + binary]

    skew = train[candidates].skew()
    skewed = skew[skew.abs() > 0.75].index.tolist()
    print("\nSkewness (train):")
    print(skew.round(3).to_string())
    print("\nColumns to transform:", skewed)

    # 3. Fit Yeo-Johnson PowerTransformer on training rows only, then transform all rows
    pt = PowerTransformer(method="yeo-johnson", standardize=True).fit(train[skewed])
    out = df.copy()
    out[skewed] = pt.transform(df[skewed])

    print("\nLambda learned from train:")
    print(pd.Series(pt.lambdas_, index=skewed).round(3).to_string())

    # 4. Validate skew reduction and before/after plots
    tr = out[is_train]
    result = pd.DataFrame({"skew before": train[skewed].skew(), "skew after": tr[skewed].skew()})
    print("\nSkew comparison:")
    print(result.round(3).to_string())

    assert out.shape == df.shape and list(out.columns) == list(df.columns), "shape/columns changed"
    assert out.drop(columns=skewed).equals(df.drop(columns=skewed)), "untouched column changed"
    assert np.isfinite(out[skewed]).all().all(), "NaN / inf found"
    assert (result["skew after"].abs() < result["skew before"].abs()).all(), "skew did not drop"

    fig, axes = plt.subplots(2, len(skewed), figsize=(4 * len(skewed), 6))
    for j, c in enumerate(skewed):
        axes[0, j].hist(train[c], bins=60)
        axes[0, j].set_title(f"{c}\nbefore")
        axes[1, j].hist(tr[c], bins=60, color="seagreen")
        axes[1, j].set_title("after")
    plt.tight_layout()
    plt.show()

    # 5. Save and verify
    out.to_csv(OUTPUT_PATH, index=False)
    joblib.dump(pt, TRANSFORMER_PATH)

    check = pd.read_csv(OUTPUT_PATH, low_memory=False)
    assert check.shape == out.shape
    assert list(check.columns) == list(out.columns)
    assert np.allclose(check[skewed].to_numpy(), out[skewed].to_numpy())

    print(f"\nSaved -> {OUTPUT_PATH} ({len(out):,} rows, {out.shape[1]} cols)")
    print(f"Saved -> {TRANSFORMER_PATH}")


if __name__ == "__main__":
    main()
