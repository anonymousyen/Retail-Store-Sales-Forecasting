"""01 - Data Exploration (EDA) for Rossmann Store Sales Forecasting."""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 5)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train.csv"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found")

    # 1. Load the data (StateHoliday mixes 0 and letters a/b/c -> read as text)
    df = pd.read_csv(DATA_PATH, dtype={"StateHoliday": "str"})
    df["Date"] = pd.to_datetime(df["Date"])

    print(f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")
    print(df.head())
    print(df.tail())
    df.info()

    print("Date range      :", df["Date"].min().date(), "->", df["Date"].max().date())
    print("Days in range   :", (df["Date"].max() - df["Date"].min()).days + 1)
    print("Number of stores:", df["Store"].nunique())
    print(f"Memory usage    : {df.memory_usage(deep=True).sum() / 1e6:,.1f} MB")

    # 2. Quick date features for exploration
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    print(df.dtypes.to_frame("dtype").T)

    # 3. Missing values
    missing = (
        df.isna().sum().to_frame("missing_count")
        .assign(missing_pct=lambda t: t["missing_count"] / len(df) * 100)
        .query("missing_count > 0")
        .sort_values("missing_count", ascending=False)
    )
    print("\nMissing values:")
    print(missing)

    ax = missing["missing_pct"].plot.barh(color="tomato")
    ax.invert_yaxis()
    ax.set_xlabel("% of rows missing")
    ax.set_title("Missing values per column")
    plt.tight_layout()
    plt.show()

    promo2_cols = ["Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]
    print(
        "Rows with Promo2 == 0 where ALL Promo2 columns are NaN:",
        f"{df.loc[df['Promo2'] == 0, promo2_cols].isna().all(axis=1).mean():.1%}",
    )
    print(
        "Rows with Promo2 == 1 that still miss Promo2 info:",
        df.loc[df["Promo2"] == 1, promo2_cols].isna().any(axis=1).sum(),
    )
    print("Stores with missing CompetitionDistance:", df.loc[df["CompetitionDistance"].isna(), "Store"].nunique())
    print("Stores with missing CompetitionOpenSince info:", df.loc[df["CompetitionOpenSinceYear"].isna(), "Store"].nunique())

    # 4. Duplicates & sanity checks
    print("\nFully duplicated rows        :", df.duplicated().sum())
    print("Duplicated (Store, Date) keys:", df.duplicated(["Store", "Date"]).sum())
    checks = {
        "Closed days (Open = 0) with Sales > 0": ((df["Open"] == 0) & (df["Sales"] > 0)).sum(),
        "Open days (Open = 1) with Sales == 0": ((df["Open"] == 1) & (df["Sales"] == 0)).sum(),
        "Open days with Customers == 0": ((df["Open"] == 1) & (df["Customers"] == 0)).sum(),
        "Negative Sales": (df["Sales"] < 0).sum(),
        "Negative Customers": (df["Customers"] < 0).sum(),
    }
    print(pd.Series(checks, name="rows").to_frame())

    expected_days = (df["Date"].max() - df["Date"].min()).days + 1
    rows_per_store = df.groupby("Store").size()
    print("\nDays in the period:", expected_days)
    print(rows_per_store.value_counts().rename_axis("rows per store").to_frame("number of stores"))

    # 5. Descriptive statistics
    num_cols = [
        "Sales", "Customers", "CompetitionDistance", "CompetitionOpenSinceMonth",
        "CompetitionOpenSinceYear", "Promo2SinceWeek", "Promo2SinceYear",
    ]
    print(df[num_cols].describe().T)

    open_df = df[df["Open"] == 1].copy()
    print(f"\nOpen days: {len(open_df):,} of {len(df):,} rows ({len(open_df) / len(df):.1%})")

    for col in ["StateHoliday", "StoreType", "Assortment", "PromoInterval"]:
        print(f"--- {col} ---")
        print(df[col].value_counts(dropna=False, normalize=True).mul(100).round(2).astype(str) + " %")

    # 6. Univariate distributions
    stores = df.drop_duplicates("Store").set_index("Store")
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    sns.histplot(open_df["Sales"], bins=60, kde=True, ax=axes[0, 0])
    axes[0, 0].set_title("Sales (open days)")
    sns.histplot(open_df["Customers"], bins=60, kde=True, ax=axes[0, 1])
    axes[0, 1].set_title("Customers (open days)")
    sns.histplot(np.log1p(open_df["Sales"]), bins=60, kde=True, ax=axes[0, 2])
    axes[0, 2].set_title("log(1 + Sales)")
    sns.boxplot(x=open_df["Sales"], ax=axes[1, 0])
    axes[1, 0].set_title("Sales - boxplot")
    sns.boxplot(x=open_df["Customers"], ax=axes[1, 1])
    axes[1, 1].set_title("Customers - boxplot")
    sns.histplot(stores["CompetitionDistance"].dropna(), bins=50, kde=True, ax=axes[1, 2])
    axes[1, 2].set_title("CompetitionDistance (one value per store)")
    plt.tight_layout()
    plt.show()

    shape = pd.DataFrame({
        "skewness": [open_df["Sales"].skew(), open_df["Customers"].skew(), stores["CompetitionDistance"].skew()],
        "kurtosis": [open_df["Sales"].kurt(), open_df["Customers"].kurt(), stores["CompetitionDistance"].kurt()],
    }, index=["Sales", "Customers", "CompetitionDistance"])
    print(shape)

    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    plots = [
        (stores, "StoreType"), (stores, "Assortment"), (stores, "Promo2"),
        (df, "Promo"), (df, "SchoolHoliday"), (df, "DayOfWeek"),
    ]
    for ax, (data, col) in zip(axes.ravel(), plots):
        sns.countplot(data=data, x=col, ax=ax)
        scope = "stores" if data is stores else "rows"
        ax.set_title(f"{col} (count of {scope})")
    plt.tight_layout()
    plt.show()

    # 7. Features vs Sales
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, col in zip(axes.ravel(), ["Promo", "DayOfWeek", "StoreType", "Assortment", "StateHoliday", "SchoolHoliday"]):
        g = open_df.groupby(col)["Sales"].mean().reset_index()
        sns.barplot(data=g, x=col, y="Sales", ax=ax)
        ax.set_title(f"Average Sales by {col}")
    plt.tight_layout()
    plt.show()

    promo = open_df.groupby("Promo")["Sales"].mean()
    print(f"Promo effect: {promo[0]:,.0f} -> {promo[1]:,.0f} ({promo[1] / promo[0] - 1:+.1%})")

    sample = open_df.sample(20_000, random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    sns.scatterplot(data=sample, x="Customers", y="Sales", hue="Promo", alpha=0.35, s=12, ax=axes[0])
    axes[0].set_title("Sales vs Customers (20k random open days)")
    spc = open_df[open_df["Customers"] > 0].assign(SalesPerCustomer=lambda t: t["Sales"] / t["Customers"])
    sns.barplot(data=spc.groupby("StoreType")["SalesPerCustomer"].mean().reset_index(), x="StoreType", y="SalesPerCustomer", ax=axes[1])
    axes[1].set_title("Average sales per customer by StoreType")
    plt.tight_layout()
    plt.show()
    print("Correlation Sales ~ Customers:", round(open_df["Sales"].corr(open_df["Customers"]), 3))

    # 8. Sales over time & correlation
    daily = df.groupby("Date")["Sales"].sum()
    fig, ax = plt.subplots(figsize=(15, 5))
    daily.plot(ax=ax, alpha=0.35, label="Daily total sales")
    daily.rolling(7).mean().plot(ax=ax, color="crimson", label="7-day average")
    ax.set_title("Total sales of all stores per day")
    ax.legend()
    plt.tight_layout()
    plt.show()

    corr_cols = ["Sales", "Customers", "Promo", "SchoolHoliday", "DayOfWeek", "Month", "Year", "CompetitionDistance", "Promo2"]
    corr = open_df[corr_cols].corr()
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Pearson correlation (open days)")
    plt.tight_layout()
    plt.show()
    print(corr["Sales"].drop("Sales").sort_values(key=abs, ascending=False).to_frame("corr with Sales"))


if __name__ == "__main__":
    main()
