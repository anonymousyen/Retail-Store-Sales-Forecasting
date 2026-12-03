"""05 - Numerical Feature Scaling for Rossmann Store Sales Forecasting."""

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 5)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

RANDOM_STATE = 42
VALID_DAYS = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_after_outliers.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_scaled.csv"
SCALERS_PATH = ROOT_DIR / "data" / "scalers.joblib"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found - run 04_outliers_handling.py first")

    df = pd.read_csv(DATA_PATH, keep_default_na=False, dtype={"StateHoliday": "str"}, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"])
    print(f"Loaded shape: {df.shape} | Missing: {int(df.isna().sum().sum())}")
    assert df.isna().sum().sum() == 0
    assert not df.duplicated(["Store", "Date"]).any()

    # 1. Identify numeric columns to scale
    target = "Sales"
    id_cols = ["Store"]
    cat_as_num = ["DayOfWeek"]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    binary_cols = [c for c in numeric_cols if set(df[c].unique()) <= {0, 1}]
    to_scale = [c for c in numeric_cols if c not in binary_cols + id_cols + cat_as_num + [target]]

    # 2. Time-based split (last 42 days = validation) to prevent leakage
    cutoff = df["Date"].max() - pd.Timedelta(days=VALID_DAYS - 1)
    is_train = df["Date"] < cutoff
    train = df[is_train]
    print(f"Train: {train['Date'].min().date()} -> {train['Date'].max().date()} ({len(train):,} rows)")

    # 3. Group definitions
    robust_cols = ["Customers", "CompetitionDistance", "CompetitionOpenSinceYear", "CompetitionOpenMonths", "Promo2OpenWeeks"]
    minmax_cols = ["Month", "Day", "WeekOfYear", "Quarter", "CompetitionOpenSinceMonth"]
    standard_cols = ["Year"]
    promo2_cols = ["Promo2SinceWeek", "Promo2SinceYear"]
    assert sorted(robust_cols + minmax_cols + standard_cols + promo2_cols) == sorted(to_scale)

    promo2_mask = df["Promo2"] == 1
    assert (df.loc[~promo2_mask, promo2_cols] == 0).all().all()
    assert (df.loc[promo2_mask, promo2_cols] > 0).all().all()

    # 4. Fit scalers on training split only
    robust_scaler = RobustScaler().fit(train[robust_cols])
    minmax_scaler = MinMaxScaler().fit(train[minmax_cols])
    standard_scaler = StandardScaler().fit(train[standard_cols])
    promo2_scaler = StandardScaler().fit(train.loc[train["Promo2"] == 1, promo2_cols])

    # 5. Transform all rows (non-Promo2 placeholder rows stay 0.0)
    scaled_df = df.copy()
    scaled_df[robust_cols] = robust_scaler.transform(df[robust_cols])
    scaled_df[minmax_cols] = minmax_scaler.transform(df[minmax_cols])
    scaled_df[standard_cols] = standard_scaler.transform(df[standard_cols])
    scaled_df[promo2_cols] = 0.0
    scaled_df.loc[promo2_mask, promo2_cols] = promo2_scaler.transform(df.loc[promo2_mask, promo2_cols])

    # 6. Automatic validation checks
    tr = scaled_df[is_train]
    va = scaled_df[~is_train]
    p2_tr = tr[tr["Promo2"] == 1]

    restored = scaled_df.copy()
    restored[robust_cols] = robust_scaler.inverse_transform(scaled_df[robust_cols])
    restored[minmax_cols] = minmax_scaler.inverse_transform(scaled_df[minmax_cols])
    restored[standard_cols] = standard_scaler.inverse_transform(scaled_df[standard_cols])
    restored.loc[promo2_mask, promo2_cols] = promo2_scaler.inverse_transform(scaled_df.loc[promo2_mask, promo2_cols])
    max_err = (restored[to_scale] - df[to_scale]).abs().max().max()

    untouched = [c for c in df.columns if c not in to_scale]
    iqr_tr = tr[robust_cols].quantile(0.75) - tr[robust_cols].quantile(0.25)

    checks = {
        "Shape & columns preserved": scaled_df.shape == df.shape and list(scaled_df.columns) == list(df.columns),
        "Untouched cols unchanged": scaled_df[untouched].equals(df[untouched]),
        "Finite values only": bool(np.isfinite(scaled_df[to_scale]).all().all()),
        "MinMax train [0, 1]": bool(np.allclose(tr[minmax_cols].min(), 0) and np.allclose(tr[minmax_cols].max(), 1)),
        "MinMax val inside [0, 1]": bool(va[minmax_cols].ge(0).all().all() and va[minmax_cols].le(1).all().all()),
        "Standard Year mean 0 std 1": bool(np.allclose(tr[standard_cols].mean(), 0) and np.allclose(tr[standard_cols].std(ddof=0), 1)),
        "Robust median 0 IQR 1": bool(np.allclose(tr[robust_cols].median(), 0) and np.allclose(iqr_tr, 1)),
        "Promo2 train mean 0 std 1": bool(np.allclose(p2_tr[promo2_cols].mean(), 0) and np.allclose(p2_tr[promo2_cols].std(ddof=0), 1)),
        "Non-Promo2 rows == 0": bool((scaled_df.loc[~promo2_mask, promo2_cols] == 0).all().all()),
        "Round-trip reversible": bool(max_err < 1e-6),
    }
    print(pd.Series(checks, name="passed").map({True: "PASS", False: "FAIL"}))
    assert all(checks.values()), "Scaling validation check failed"

    # 7. Save scaled CSV and scalers artifact
    scaled_df.to_csv(OUTPUT_PATH, index=False)
    joblib.dump({
        "robust": {"columns": robust_cols, "scaler": robust_scaler},
        "minmax": {"columns": minmax_cols, "scaler": minmax_scaler},
        "standard": {"columns": standard_cols, "scaler": standard_scaler},
        "promo2_standard": {
            "columns": promo2_cols,
            "scaler": promo2_scaler,
            "note": "fitted on Promo2 == 1 rows only; rows with Promo2 == 0 are set to 0",
        },
        "fitted_on": f"rows with Date < {cutoff.date()} ({len(train):,} rows)",
    }, SCALERS_PATH)

    print(f"Saved -> {OUTPUT_PATH} | {OUTPUT_PATH.stat().st_size:,} bytes")
    print(f"Saved -> {SCALERS_PATH}")


if __name__ == "__main__":
    main()
