"""05 - Numerical Feature Scaling for Rossmann Store Sales Forecasting."""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from pipeline_loader import load_stage_data

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

VALID_DAYS = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_after_outliers.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_scaled.csv"
SCALERS_PATH = ROOT_DIR / "data" / "scalers.joblib"


def fit_and_transform(df: pd.DataFrame, verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    """Fit scalers on pre-cutoff training rows and scale all numeric feature groups."""
    work_df = df.copy()
    work_df["Date"] = pd.to_datetime(work_df["Date"])
    if verbose:
        print(f"Loaded shape: {work_df.shape} | Missing: {int(work_df.isna().sum().sum())}")
    assert work_df.isna().sum().sum() == 0
    assert not work_df.duplicated(["Store", "Date"]).any()

    target = "Sales"
    id_cols = ["Store"]
    cat_as_num = ["DayOfWeek"]
    numeric_cols = work_df.select_dtypes(include="number").columns.tolist()
    binary_cols = [c for c in numeric_cols if set(work_df[c].unique()) <= {0, 1}]
    to_scale = [c for c in numeric_cols if c not in binary_cols + id_cols + cat_as_num + [target]]

    cutoff = work_df["Date"].max() - pd.Timedelta(days=VALID_DAYS - 1)
    is_train = work_df["Date"] < cutoff
    train = work_df[is_train]
    if verbose:
        print(f"Train: {train['Date'].min().date()} -> {train['Date'].max().date()} ({len(train):,} rows)")

    robust_cols = ["Customers", "CompetitionDistance", "CompetitionOpenSinceYear", "CompetitionOpenMonths", "Promo2OpenWeeks"]
    minmax_cols = ["Month", "Day", "WeekOfYear", "Quarter", "CompetitionOpenSinceMonth"]
    standard_cols = ["Year"]
    promo2_cols = ["Promo2SinceWeek", "Promo2SinceYear"]
    assert sorted(robust_cols + minmax_cols + standard_cols + promo2_cols) == sorted(to_scale)

    promo2_mask = work_df["Promo2"] == 1
    assert (work_df.loc[~promo2_mask, promo2_cols] == 0).all().all()
    assert (work_df.loc[promo2_mask, promo2_cols] > 0).all().all()

    robust_scaler = RobustScaler().fit(train[robust_cols])
    minmax_scaler = MinMaxScaler().fit(train[minmax_cols])
    standard_scaler = StandardScaler().fit(train[standard_cols])
    promo2_scaler = StandardScaler().fit(train.loc[train["Promo2"] == 1, promo2_cols])

    scaled_df = work_df.copy()
    scaled_df[robust_cols] = robust_scaler.transform(work_df[robust_cols])
    scaled_df[minmax_cols] = minmax_scaler.transform(work_df[minmax_cols])
    scaled_df[standard_cols] = standard_scaler.transform(work_df[standard_cols])
    scaled_df[promo2_cols] = 0.0
    scaled_df.loc[promo2_mask, promo2_cols] = promo2_scaler.transform(work_df.loc[promo2_mask, promo2_cols])

    tr = scaled_df[is_train]
    va = scaled_df[~is_train]
    p2_tr = tr[tr["Promo2"] == 1]

    restored = scaled_df.copy()
    restored[robust_cols] = robust_scaler.inverse_transform(scaled_df[robust_cols])
    restored[minmax_cols] = minmax_scaler.inverse_transform(scaled_df[minmax_cols])
    restored[standard_cols] = standard_scaler.inverse_transform(scaled_df[standard_cols])
    restored.loc[promo2_mask, promo2_cols] = promo2_scaler.inverse_transform(scaled_df.loc[promo2_mask, promo2_cols])
    max_err = (restored[to_scale] - work_df[to_scale]).abs().max().max()

    untouched = [c for c in work_df.columns if c not in to_scale]
    iqr_tr = tr[robust_cols].quantile(0.75) - tr[robust_cols].quantile(0.25)

    checks = {
        "Shape & columns preserved": scaled_df.shape == work_df.shape and list(scaled_df.columns) == list(work_df.columns),
        "Untouched cols unchanged": scaled_df[untouched].equals(work_df[untouched]),
        "Finite values only": bool(np.isfinite(scaled_df[to_scale]).all().all()),
        "MinMax train [0, 1]": bool(np.allclose(tr[minmax_cols].min(), 0) and np.allclose(tr[minmax_cols].max(), 1)),
        "MinMax val inside [0, 1]": bool(va[minmax_cols].ge(0).all().all() and va[minmax_cols].le(1).all().all()),
        "Standard Year mean 0 std 1": bool(np.allclose(tr[standard_cols].mean(), 0) and np.allclose(tr[standard_cols].std(ddof=0), 1)),
        "Robust median 0 IQR 1": bool(np.allclose(tr[robust_cols].median(), 0) and np.allclose(iqr_tr, 1)),
        "Promo2 train mean 0 std 1": bool(np.allclose(p2_tr[promo2_cols].mean(), 0) and np.allclose(p2_tr[promo2_cols].std(ddof=0), 1)),
        "Non-Promo2 rows == 0": bool((scaled_df.loc[~promo2_mask, promo2_cols] == 0).all().all()),
        "Round-trip reversible": bool(max_err < 1e-6),
    }
    if verbose:
        print(pd.Series(checks, name="passed").map({True: "PASS", False: "FAIL"}))
    assert all(checks.values()), "Scaling validation check failed"

    bundle = {
        "robust": {"columns": robust_cols, "scaler": robust_scaler},
        "minmax": {"columns": minmax_cols, "scaler": minmax_scaler},
        "standard": {"columns": standard_cols, "scaler": standard_scaler},
        "promo2_standard": {
            "columns": promo2_cols,
            "scaler": promo2_scaler,
            "note": "fitted on Promo2 == 1 rows only; rows with Promo2 == 0 are set to 0",
        },
        "fitted_on": f"rows with Date < {cutoff.date()} ({len(train):,} rows)",
    }
    return scaled_df, bundle


def prepare_data() -> pd.DataFrame:
    """Load outlier-fixed input (or build upstream in memory) and return scaled DataFrame."""
    df = load_stage_data(
        DATA_PATH,
        "04_outliers_handling.py",
        {"keep_default_na": False, "dtype": {"StateHoliday": "str"}, "low_memory": False},
    )
    scaled_df, _ = fit_and_transform(df, verbose=False)
    return scaled_df


def main():
    df = load_stage_data(
        DATA_PATH,
        "04_outliers_handling.py",
        {"keep_default_na": False, "dtype": {"StateHoliday": "str"}, "low_memory": False},
    )
    scaled_df, bundle = fit_and_transform(df, verbose=True)
    scaled_df.to_csv(OUTPUT_PATH, index=False)
    joblib.dump(bundle, SCALERS_PATH)
    print(f"Saved -> {OUTPUT_PATH} | {OUTPUT_PATH.stat().st_size:,} bytes")
    print(f"Saved -> {SCALERS_PATH}")


if __name__ == "__main__":
    main()
