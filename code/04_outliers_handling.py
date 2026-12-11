"""04 - Outliers Handling for Rossmann Store Sales Forecasting."""

from pathlib import Path
import pandas as pd

from pipeline_loader import load_stage_data

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_no_missing.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_after_outliers.csv"


def transform(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Fix the 1900 competitor opening year placeholder and check IQR bounds."""
    affected_mask = df["CompetitionOpenSinceYear"].eq(1900)
    if verbose:
        affected = df.loc[affected_mask, ["Store", "Date", "CompetitionOpenSinceYear", "CompetitionOpenMonths"]]
        print(f"Affected rows (year == 1900): {len(affected)} across {affected['Store'].nunique()} store(s)")

    outliers_df = df.copy()
    valid_years = (
        outliers_df.loc[~affected_mask, ["Store", "CompetitionOpenSinceYear"]]
        .dropna(subset=["CompetitionOpenSinceYear"])
        .drop_duplicates(subset="Store")
    )
    replacement_year = int(round(valid_years["CompetitionOpenSinceYear"].median()))
    outliers_df.loc[affected_mask, "CompetitionOpenSinceYear"] = replacement_year

    affected_rows = outliers_df.loc[affected_mask]
    months_since_open = (
        (affected_rows["Year"] - replacement_year) * 12
        + affected_rows["Month"]
        - affected_rows["CompetitionOpenSinceMonth"]
    )
    outliers_df.loc[affected_mask, "CompetitionOpenMonths"] = months_since_open.clip(lower=0)

    if verbose:
        print(
            f"Replacement year: {replacement_year} | "
            f"Remaining 1900 values: {outliers_df['CompetitionOpenSinceYear'].eq(1900).sum()}"
        )
        checks = [
            ("Sales", outliers_df["Sales"], "store-days"),
            ("Customers", outliers_df["Customers"], "store-days"),
            ("CompetitionDistance", outliers_df.drop_duplicates("Store")["CompetitionDistance"], "stores"),
        ]
        summary = []
        for column, values, unit in checks:
            values = values.dropna()
            q1, q3 = values.quantile([0.25, 0.75])
            upper_limit = q3 + 1.5 * (q3 - q1)
            above_limit = values.gt(upper_limit)
            summary.append({
                "Feature": column,
                "Unit": unit,
                "Upper IQR limit": upper_limit,
                "Above limit": int(above_limit.sum()),
                "Above limit (%)": above_limit.mean() * 100,
                "Max": values.max(),
            })
        print("\nIQR check summary (kept untouched):")
        print(pd.DataFrame(summary).round(2).to_string(index=False))

    checked_columns = ["Sales", "Customers", "CompetitionDistance"]
    assert len(outliers_df) == len(df), "Row count changed."
    assert outliers_df[checked_columns].equals(df[checked_columns])
    assert not outliers_df["CompetitionOpenSinceYear"].eq(1900).any()
    assert outliers_df.isna().sum().sum() == 0, "Unexpected missing values introduced."
    return outliers_df


def prepare_data() -> pd.DataFrame:
    """Load imputed input (or compute upstream steps in memory) and handle outliers."""
    df = load_stage_data(
        DATA_PATH,
        "03_missing_values_handling.py",
        {"keep_default_na": False, "dtype": {"StateHoliday": "str"}, "low_memory": False},
    )
    return transform(df, verbose=False)


def main():
    df = load_stage_data(
        DATA_PATH,
        "03_missing_values_handling.py",
        {"keep_default_na": False, "dtype": {"StateHoliday": "str"}, "low_memory": False},
    )
    print(f"Loaded shape: {df.shape}")
    outliers_df = transform(df, verbose=True)
    outliers_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nRows saved: {len(outliers_df):,} -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
