"""03 - Missing Values Handling for Rossmann Store Sales Forecasting."""

from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_cleaned.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_no_missing.csv"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found - run 02_data_cleaning_feature_engineering.py first")

    df = pd.read_csv(DATA_PATH, dtype={"StateHoliday": "str"}, low_memory=False)
    print(f"Loaded shape: {df.shape}")
    print("\nMissing before:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # 1. CompetitionDistance: right-skewed -> median
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median())

    # 2 & 3. Competition opening month/year -> mode
    df["CompetitionOpenSinceMonth"] = df["CompetitionOpenSinceMonth"].fillna(df["CompetitionOpenSinceMonth"].mode()[0])
    df["CompetitionOpenSinceYear"] = df["CompetitionOpenSinceYear"].fillna(df["CompetitionOpenSinceYear"].mode()[0])

    # 4. Promo2 columns: inapplicable when Promo2 == 0 -> 0 / "None"
    no_promo2 = df["Promo2"] == 0
    df.loc[no_promo2, "Promo2SinceWeek"] = 0
    df.loc[no_promo2, "Promo2SinceYear"] = 0
    df.loc[no_promo2, "Promo2OpenWeeks"] = 0
    df.loc[no_promo2, "PromoInterval"] = "None"

    # 5. CompetitionOpenMonths: right-skewed -> median
    df["CompetitionOpenMonths"] = df["CompetitionOpenMonths"].fillna(df["CompetitionOpenMonths"].median())

    remaining = int(df.isnull().sum().sum())
    print(f"\nTotal missing values after: {remaining}")
    assert remaining == 0, "Still has missing values!"

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved -> {OUTPUT_PATH} | shape: {df.shape}")


if __name__ == "__main__":
    main()
