"""02 - Data Cleaning & Feature Engineering for Rossmann Store Sales Forecasting."""

import calendar
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train.csv"
STORE_PATH = ROOT_DIR / "data" / "store.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_cleaned.csv"


def transform(raw_df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Clean raw Rossmann rows and engineer calendar/competition/promo features."""
    clean_df = raw_df.copy()
    clean_df["Date"] = pd.to_datetime(clean_df["Date"])
    clean_df = clean_df.sort_values(["Store", "Date"]).reset_index(drop=True)
    if verbose:
        print("Raw shape:", clean_df.shape)

    # Drop closed days (Open = 0)
    rows_raw = len(clean_df)
    days_per_store = clean_df.groupby("Store")["Date"].nunique()
    closed = clean_df["Open"] == 0
    if verbose:
        print(f"Closed days: {closed.sum():,} ({closed.mean():.1%})")
    clean_df = clean_df[~closed].reset_index(drop=True)

    # Drop suspicious open days with Sales == 0 or Customers == 0
    zero_mask = (clean_df["Sales"] == 0) | (clean_df["Customers"] == 0)
    before = len(clean_df)
    clean_df = clean_df[~zero_mask].reset_index(drop=True)
    if verbose:
        print(f"Dropped {before - len(clean_df)} suspicious rows -> {len(clean_df):,} rows left")

    # Flag stores with incomplete history
    expected_days = days_per_store.max()
    incomplete_stores = days_per_store[days_per_store < expected_days].index
    clean_df["IncompleteHistory"] = clean_df["Store"].isin(incomplete_stores).astype(int)
    if verbose:
        print("Stores with incomplete history:", len(incomplete_stores))

    # Date features
    dt = clean_df["Date"].dt
    clean_df["Year"] = dt.year
    clean_df["Month"] = dt.month
    clean_df["Day"] = dt.day
    clean_df["WeekOfYear"] = dt.isocalendar().week.astype(int)
    clean_df["Quarter"] = dt.quarter
    clean_df["IsWeekend"] = (clean_df["DayOfWeek"] >= 6).astype(int)
    clean_df["IsMonthStart"] = dt.is_month_start.astype(int)
    clean_df["IsMonthEnd"] = dt.is_month_end.astype(int)

    # Engineered domain features (NaNs intentionally left for step 03)
    clean_df["IsStateHoliday"] = (clean_df["StateHoliday"] != "0").astype(int)

    comp_months = (
        (clean_df["Year"] - clean_df["CompetitionOpenSinceYear"]) * 12
        + (clean_df["Month"] - clean_df["CompetitionOpenSinceMonth"])
    )
    clean_df["CompetitionOpenMonths"] = comp_months.clip(lower=0)

    promo2_weeks = (
        (clean_df["Year"] - clean_df["Promo2SinceYear"]) * 52
        + (clean_df["WeekOfYear"] - clean_df["Promo2SinceWeek"])
    )
    clean_df["Promo2OpenWeeks"] = promo2_weeks.clip(lower=0)

    intervals = clean_df["PromoInterval"].str.replace("Sept", "Sep")
    month_names = clean_df["Month"].map(lambda m: calendar.month_abbr[m])
    in_interval = [isinstance(s, str) and m in s.split(",") for m, s in zip(month_names, intervals)]
    clean_df["IsPromo2Month"] = (pd.Series(in_interval, index=clean_df.index) & (promo2_weeks >= 0)).astype(int)

    clean_df = clean_df.drop(columns=["Open"])
    if verbose:
        print(f"Rows: {rows_raw:,} -> {len(clean_df):,} | Columns: {clean_df.shape[1]}")
    return clean_df


def prepare_data(verbose: bool = False) -> pd.DataFrame:
    """Load data/train.csv and return cleaned dataset in memory."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found")
    raw_df = pd.read_csv(DATA_PATH, dtype={"StateHoliday": "str"})
    if "StoreType" not in raw_df.columns and STORE_PATH.exists():
        raw_df = raw_df.merge(pd.read_csv(STORE_PATH), on="Store", how="left")
    return transform(raw_df, verbose=verbose)


def main():
    clean_df = prepare_data(verbose=True)
    clean_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
