
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "artifacts" / "data" / "weekly_category_demand_cleaned.csv"

OUTPUT_FILE = ROOT / "artifacts" / "data" / "weekly_category_demand_features.csv"


def create_features():

    df = pd.read_csv(INPUT_FILE)

    df["week_start"] = pd.to_datetime(df["week_start"])

    df = df.sort_values(
        ["product_category", "week_start"]
    ).reset_index(drop=True)

    grouped = df.groupby("product_category", sort=False)

    # Lag features
    for lag in [1, 2, 4, 8, 12]:
        df[f"lag_{lag}"] = grouped["units_sold"].shift(lag)

    # Rolling statistics using only past observations
    for window in [4, 8]:
        df[f"rolling_mean_{window}"] = (
            df.groupby("product_category")["units_sold"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=window
                ).mean()
            )
        )

        df[f"rolling_std_{window}"] = (
            df.groupby("product_category")["units_sold"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=window
                ).std()
            )
        )

    # Calendar features
    df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)
    df["month"] = df["week_start"].dt.month
    df["quarter"] = df["week_start"].dt.quarter
    df["year"] = df["week_start"].dt.year

    # Cyclical seasonality
    import numpy as np

    df["week_sin"] = np.sin(
        2 * np.pi * df["week_of_year"] / 52.18
    )

    df["week_cos"] = np.cos(
        2 * np.pi * df["week_of_year"] / 52.18
    )

    # Remove rows without sufficient historical observations
    df = df.dropna().reset_index(drop=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== FEATURE ENGINEERING ==========")
    print("Dataset shape:", df.shape)
    print("Categories:", df["product_category"].nunique())
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate records:", df.duplicated(
        ["product_category", "week_start"]
    ).sum())

    print("\nFeatures:")
    print(df.columns.tolist())

    print("\nSample:")
    print(df.head().to_string(index=False))

    print("\nSaved:", OUTPUT_FILE)

    return df


if __name__ == "__main__":
    create_features()
