"""06 - Numerical Feature Transformation for Rossmann Store Sales Forecasting."""

from pathlib import Path
import warnings

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from pipeline_loader import load_stage_data

warnings.filterwarnings("ignore")
plt.rcParams["figure.figsize"] = (15, 6)

VALID_DAYS = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_after_categorical.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_transformed.csv"
TRANSFORMER_PATH = ROOT_DIR / "data" / "power_transformer.joblib"


def fit_and_transform(
    df: pd.DataFrame, verbose: bool = False
) -> tuple[pd.DataFrame, PowerTransformer, list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit Yeo-Johnson PowerTransformer on skewed continuous columns using training rows only."""
    work_df = df.copy()
    work_df["Date"] = pd.to_datetime(work_df["Date"])
    if verbose:
        print("Shape:", work_df.shape, "| Missing values:", int(work_df.isna().sum().sum()))
    assert work_df.isna().sum().sum() == 0, "Unexpected missing values in input"

    cutoff = work_df["Date"].max() - pd.Timedelta(days=VALID_DAYS - 1)
    is_train = work_df["Date"] < cutoff
    train = work_df[is_train]
    if verbose:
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
    if verbose:
        print("\nSkewness (train):")
        print(skew.round(3).to_string())
        print("\nColumns to transform:", skewed)

    pt = PowerTransformer(method="yeo-johnson", standardize=True).fit(train[skewed])
    out = work_df.copy()
    out[skewed] = pt.transform(work_df[skewed])

    if verbose:
        print("\nLambda learned from train:")
        print(pd.Series(pt.lambdas_, index=skewed).round(3).to_string())

    tr = out[is_train]
    result = pd.DataFrame({"skew before": train[skewed].skew(), "skew after": tr[skewed].skew()})
    if verbose:
        print("\nSkew comparison:")
        print(result.round(3).to_string())

    assert out.shape == work_df.shape and list(out.columns) == list(work_df.columns), "shape/columns changed"
    assert out.drop(columns=skewed).equals(work_df.drop(columns=skewed)), "untouched column changed"
    assert np.isfinite(out[skewed]).all().all(), "NaN / inf found"
    assert (result["skew after"].abs() < result["skew before"].abs()).all(), "skew did not drop"

    return out, pt, skewed, train, tr


def prepare_data() -> pd.DataFrame:
    """Load categorical output (or build upstream steps in memory) and transform skewed columns."""
    df = load_stage_data(
        DATA_PATH,
        "07_categorical_features_handling.py",
        {"low_memory": False},
    )
    out, *_ = fit_and_transform(df, verbose=False)
    return out


def main():
    df = load_stage_data(
        DATA_PATH,
        "07_categorical_features_handling.py",
        {"low_memory": False},
    )
    out, pt, skewed, train, tr = fit_and_transform(df, verbose=True)

    fig, axes = plt.subplots(2, len(skewed), figsize=(4 * len(skewed), 6))
    for j, c in enumerate(skewed):
        axes[0, j].hist(train[c], bins=60)
        axes[0, j].set_title(f"{c}\nbefore")
        axes[1, j].hist(tr[c], bins=60, color="seagreen")
        axes[1, j].set_title("after")
    plt.tight_layout()
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)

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
