"""07 - Categorical Features Handling for Rossmann Store Sales Forecasting."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

VALID_DAYS = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train_scaled.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "train_after_categorical.csv"
ENCODER_PATH = ROOT_DIR / "data" / "categorical_encoder.joblib"

CATEGORICAL_COLUMNS = [
    "StoreType",
    "Assortment",
    "StateHoliday",
    "PromoInterval",
    "DayOfWeek",
]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found - run 05_numerical_feature_scaling.py first")

    # 1. Load scaled data (keep "None" string in PromoInterval intact)
    df = pd.read_csv(
        DATA_PATH,
        keep_default_na=False,
        na_values=[""],
        dtype={"StateHoliday": "string"},
        low_memory=False,
    )
    print(f"Rows loaded: {len(df):,} | Columns: {df.shape[1]}")
    assert df.isna().sum().sum() == 0, "Unexpected missing values in input"

    # 2. Inspect distinct categories
    for column in CATEGORICAL_COLUMNS:
        counts = df[column].value_counts(dropna=False)
        print(f"\n{column} | Unique values: {len(counts)}")
        print(counts.to_frame("Rows"))

    # 3. Fit OneHotEncoder strictly on the training period (cutoff 2015-06-20)
    dates = pd.to_datetime(df["Date"])
    cutoff = dates.max() - pd.Timedelta(days=VALID_DAYS - 1)
    train_mask = dates < cutoff

    categories = df[CATEGORICAL_COLUMNS].astype("string")
    categories["PromoInterval"] = categories["PromoInterval"].fillna("None")

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype="uint8")
    encoder.fit(categories.loc[train_mask])

    encoded = pd.DataFrame(
        encoder.transform(categories),
        columns=encoder.get_feature_names_out(CATEGORICAL_COLUMNS),
        index=df.index,
    )

    categorical_df = pd.concat([df.drop(columns=CATEGORICAL_COLUMNS), encoded], axis=1)
    print(f"\nTrain cutoff: {cutoff.date()} ({train_mask.sum():,} train / {(~train_mask).sum():,} val rows)")
    print("One-hot columns added:", encoded.shape[1])

    # 4. Validate & Save
    assert len(categorical_df) == len(df), "Row count changed."
    assert categorical_df["Sales"].equals(df["Sales"]), "Sales changed."
    assert not categorical_df.columns.duplicated().any(), "Duplicate column names."
    assert categorical_df.isna().sum().sum() == 0, "Missing values introduced."

    for column, known_categories in zip(CATEGORICAL_COLUMNS, encoder.categories_):
        unseen = ~categories[column].isin(known_categories)
        print(f"{column}: {unseen.sum():,} rows with unseen categories")

    categorical_df.to_csv(OUTPUT_PATH, index=False)
    joblib.dump(encoder, ENCODER_PATH)
    print(f"\nSaved -> {OUTPUT_PATH} ({len(categorical_df):,} rows, {categorical_df.shape[1]} cols)")
    print(f"Saved -> {ENCODER_PATH}")


if __name__ == "__main__":
    main()
