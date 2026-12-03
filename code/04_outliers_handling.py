"""04 - Outliers Handling for Rossmann Store Sales Forecasting."""

from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_no_missing.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_after_outliers.csv"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found - run 03_missing_values_handling.py first")

    # Preserve "None" in PromoInterval as literal string
    df = pd.read_csv(
        DATA_PATH,
        keep_default_na=False,
        dtype={"StateHoliday": "str"},
        low_memory=False,
    )
    print(f"Loaded shape: {df.shape}")

    # 1. Inspect placeholder year 1900 in CompetitionOpenSinceYear
    affected = df.loc[
        df["CompetitionOpenSinceYear"].eq(1900),
        ["Store", "Date", "CompetitionOpenSinceYear", "CompetitionOpenMonths"],
    ]
    print(f"Affected rows (year == 1900): {len(affected)} across {affected['Store'].nunique()} store(s)")

    # 2. Replace 1900 with valid store-level median year and recompute CompetitionOpenMonths
    outliers_df = df.copy()
    affected_mask = outliers_df["CompetitionOpenSinceYear"].eq(1900)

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

    print(f"Replacement year: {replacement_year} | Remaining 1900 values: {outliers_df['CompetitionOpenSinceYear'].eq(1900).sum()}")

    # 3. Inspect IQR upper fences (kept untouched as genuine business extremes)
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

    # 4. Validate & Save
    checked_columns = ["Sales", "Customers", "CompetitionDistance"]
    assert len(outliers_df) == len(df), "Row count changed."
    assert outliers_df[checked_columns].equals(df[checked_columns])
    assert not outliers_df["CompetitionOpenSinceYear"].eq(1900).any()
    assert outliers_df.isna().sum().sum() == 0, "Unexpected missing values introduced."

    outliers_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nRows saved: {len(outliers_df):,} -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
