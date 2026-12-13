
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "artifacts" / "data" / "weekly_category_demand.csv"

OUTPUT_DIR = ROOT / "artifacts" / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "weekly_category_demand_cleaned.csv"


def preprocess_demand_data():

    print("\nLoading weekly demand dataset...")

    df = pd.read_csv(INPUT_FILE)

    df["week_start"] = pd.to_datetime(df["week_start"])

    df["product_category"] = df["product_category"].astype(str)

    numeric_columns = [
        "total_orders",
        "units_sold",
        "total_revenue"
    ]

    df[numeric_columns] = df[numeric_columns].apply(
        pd.to_numeric,
        errors="raise"
    )

    # Check duplicate category-week combinations
    duplicates = df.duplicated(
        subset=["week_start", "product_category"]
    ).sum()

    if duplicates > 0:
        raise ValueError(
            f"Found {duplicates} duplicate category-week records"
        )

    # Build complete weekly calendar
    all_weeks = pd.date_range(
        start=df["week_start"].min(),
        end=df["week_start"].max(),
        freq="W-MON"
    )

    categories = sorted(df["product_category"].unique())

    complete_index = pd.MultiIndex.from_product(
        [categories, all_weeks],
        names=["product_category", "week_start"]
    )

    # Reindex every category to every week
    df = (
        df.set_index(["product_category", "week_start"])
        .reindex(complete_index)
        .reset_index()
    )

    # Missing sales weeks represent zero recorded sales
    df[numeric_columns] = df[numeric_columns].fillna(0)

    df["units_sold"] = df["units_sold"].astype(int)
    df["total_orders"] = df["total_orders"].astype(int)

    df = df.sort_values(
        ["product_category", "week_start"]
    ).reset_index(drop=True)

    # Validation
    expected_rows = len(categories) * len(all_weeks)

    print("\n========== PREPROCESSING REPORT ==========")

    print("Original records:", 4389)
    print("Processed records:", len(df))
    print("Expected records:", expected_rows)
    print("Unique categories:", df["product_category"].nunique())
    print("Weekly periods:", len(all_weeks))

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:", df.duplicated(
        subset=["product_category", "week_start"]
    ).sum())

    print("\nTotal units sold:", df["units_sold"].sum())
    print("Total revenue:", round(df["total_revenue"].sum(), 2))

    print("\nSample:")
    print(df.head(10).to_string(index=False))

    if len(df) != expected_rows:
        raise ValueError("Unexpected number of processed rows")

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nCleaned dataset saved:")
    print(OUTPUT_FILE)

    return df


if __name__ == "__main__":
    preprocess_demand_data()
