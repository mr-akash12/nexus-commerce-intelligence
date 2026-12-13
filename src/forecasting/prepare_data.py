
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "artifacts" / "data" /
    "weekly_category_demand_features.csv"
)

OUTPUT_DIR = ROOT / "artifacts" / "data" / "forecasting_splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "units_sold"

FEATURES = [
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "lag_12",
    "rolling_mean_4",
    "rolling_std_4",
    "rolling_mean_8",
    "rolling_std_8",
    "week_of_year",
    "month",
    "quarter",
    "year",
    "week_sin",
    "week_cos"
]


def prepare_data():

    df = pd.read_csv(INPUT_FILE)
    df["week_start"] = pd.to_datetime(df["week_start"])

    df = df.sort_values(
        ["week_start", "product_category"]
    ).reset_index(drop=True)

    # Global chronological split boundaries
    train_end = pd.Timestamp("2017-12-31")
    validation_end = pd.Timestamp("2018-04-29")

    train = df[df["week_start"] <= train_end].copy()

    validation = df[
        (df["week_start"] > train_end) &
        (df["week_start"] <= validation_end)
    ].copy()

    test = df[
        df["week_start"] > validation_end
    ].copy()

    # Validate dates
    assert train["week_start"].max() < validation["week_start"].min()
    assert validation["week_start"].max() < test["week_start"].min()

    # Validate features and target
    for name, data in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:
        if data.empty:
            raise ValueError(f"{name} split is empty")

        if data[FEATURES + [TARGET]].isnull().any().any():
            raise ValueError(f"Missing values in {name}")

    # Save splits
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("\n========== FORECAST DATA SPLIT ==========")

    for name, data in [
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test)
    ]:
        print(f"\n{name}")
        print("Records:", len(data))
        print("Categories:", data["product_category"].nunique())
        print("Date range:",
              data["week_start"].min(),
              "to",
              data["week_start"].max())
        print("Total units:", data[TARGET].sum())

    print("\nFeature count:", len(FEATURES))
    print("Train, validation and test saved successfully.")

    return train, validation, test


if __name__ == "__main__":
    prepare_data()
