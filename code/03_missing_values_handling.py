"""03 - Missing Values Handling for Rossmann Store Sales Forecasting."""

from pathlib import Path
import pandas as pd

from pipeline_loader import load_stage_data

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_cleaned.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_no_missing.csv"


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing competition and Promo2 fields using domain rules."""
    out = df.copy()
    out["CompetitionDistance"] = out["CompetitionDistance"].fillna(out["CompetitionDistance"].median())
    out["CompetitionOpenSinceMonth"] = out["CompetitionOpenSinceMonth"].fillna(out["CompetitionOpenSinceMonth"].mode()[0])
    out["CompetitionOpenSinceYear"] = out["CompetitionOpenSinceYear"].fillna(out["CompetitionOpenSinceYear"].mode()[0])

    no_promo2 = out["Promo2"] == 0
    out.loc[no_promo2, "Promo2SinceWeek"] = 0
    out.loc[no_promo2, "Promo2SinceYear"] = 0
    out.loc[no_promo2, "Promo2OpenWeeks"] = 0
    out.loc[no_promo2, "PromoInterval"] = "None"

    out["CompetitionOpenMonths"] = out["CompetitionOpenMonths"].fillna(out["CompetitionOpenMonths"].median())
    assert int(out.isnull().sum().sum()) == 0, "Still has missing values!"
    return out


def prepare_data() -> pd.DataFrame:
    """Load cleaned input (or compute from train.csv in memory) and impute missing values."""
    df = load_stage_data(
        DATA_PATH,
        "02_data_cleaning_feature_engineering.py",
        {"dtype": {"StateHoliday": "str"}, "low_memory": False},
    )
    return transform(df)


def main():
    raw_input = load_stage_data(
        DATA_PATH,
        "02_data_cleaning_feature_engineering.py",
        {"dtype": {"StateHoliday": "str"}, "low_memory": False},
    )
    print(f"Loaded shape: {raw_input.shape}")
    print("\nMissing before:")
    print(raw_input.isnull().sum()[raw_input.isnull().sum() > 0])

    out = transform(raw_input)
    print(f"\nTotal missing values after: {int(out.isnull().sum().sum())}")

    out.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved -> {OUTPUT_PATH} | shape: {out.shape}")


if __name__ == "__main__":
    main()
