
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "delivery_delay"
    / "delivery_delay_raw.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "delivery_delay"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "delivery_delay_features.csv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("=" * 65)
    print("NEXUS 2.0 - DELIVERY DELAY FEATURE ENGINEERING")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("\nRaw dataset shape:", df.shape)

    return df


# ============================================================
# 3. DATE FEATURE ENGINEERING
# ============================================================

def create_date_features(df):

    print("\n1. DATE FEATURE ENGINEERING")
    print("-" * 50)

    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"],
        errors="coerce"
    )

    df["order_approved_at"] = pd.to_datetime(
        df["order_approved_at"],
        errors="coerce"
    )

    df["order_estimated_delivery_date"] = pd.to_datetime(
        df["order_estimated_delivery_date"],
        errors="coerce"
    )

    purchase_date = df["order_purchase_timestamp"]

    # Calendar features
    df["purchase_day"] = purchase_date.dt.day

    df["purchase_week"] = (
        purchase_date.dt.isocalendar().week.astype("float64")
    )

    df["purchase_quarter"] = purchase_date.dt.quarter

    # Cyclical encoding: hour
    df["purchase_hour_sin"] = np.sin(
        2 * np.pi * df["purchase_hour"] / 24
    )

    df["purchase_hour_cos"] = np.cos(
        2 * np.pi * df["purchase_hour"] / 24
    )

    # Cyclical encoding: day of week
    df["purchase_dow_sin"] = np.sin(
        2 * np.pi * df["purchase_day_of_week"] / 7
    )

    df["purchase_dow_cos"] = np.cos(
        2 * np.pi * df["purchase_day_of_week"] / 7
    )

    # Cyclical encoding: month
    df["purchase_month_sin"] = np.sin(
        2 * np.pi * (df["purchase_month"] - 1) / 12
    )

    df["purchase_month_cos"] = np.cos(
        2 * np.pi * (df["purchase_month"] - 1) / 12
    )

    # Estimated delivery lead time known at prediction time
    df["estimated_delivery_days"] = (
        df["order_estimated_delivery_date"]
        - purchase_date
    ).dt.total_seconds() / 86400

    print("Date and cyclical features created.")


# ============================================================
# 4. APPROVAL DELAY FEATURES
# ============================================================

def create_approval_features(df):

    print("\n2. APPROVAL DELAY FEATURES")
    print("-" * 50)

    # Approval delay is available after order approval.
    # Keep the raw feature for audit and log-transform it.

    df["approval_delay_hours"] = pd.to_numeric(
        df["approval_delay_hours"],
        errors="coerce"
    )

    df.loc[
        df["approval_delay_hours"] < 0,
        "approval_delay_hours"
    ] = np.nan

    df["approval_delay_log"] = np.log1p(
        df["approval_delay_hours"]
    )

    print("Approval delay log transformation created.")


# ============================================================
# 5. ORDER VALUE FEATURES
# ============================================================

def create_order_features(df):

    print("\n3. ORDER VALUE FEATURES")
    print("-" * 50)

    numerical_columns = [
        "item_count",
        "seller_count",
        "total_product_value",
        "total_freight_value",
        "average_item_price",
        "category_count",
        "average_product_weight"
    ]

    for column in numerical_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Missing product weights are imputed using
    # the training-set median later during preprocessing.
    # Do not calculate the median on the complete dataset.

    # Log transformations for skewed numerical features
    log_columns = [
        "total_product_value",
        "total_freight_value",
        "average_item_price",
        "average_product_weight"
    ]

    for column in log_columns:

        invalid = df[column] < 0

        if invalid.any():
            raise ValueError(
                f"Negative values found in {column}."
            )

        df[f"{column}_log"] = np.log1p(
            df[column]
        )

    # Order complexity
    df["multi_item_order"] = (
        df["item_count"] > 1
    ).astype(int)

    df["multi_seller_order"] = (
        df["seller_count"] > 1
    ).astype(int)

    print("Order value and complexity features created.")


# ============================================================
# 6. CATEGORICAL FEATURES
# ============================================================

def prepare_categorical_features(df):

    print("\n4. CATEGORICAL FEATURE PREPARATION")
    print("-" * 50)

    categorical_columns = [
        "customer_state",
        "customer_city",
        "seller_state",
        "seller_city"
    ]

    for column in categorical_columns:

        df[column] = (
            df[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        df.loc[
            df[column].isin(["", "nan", "none"]),
            column
        ] = "unknown"

    print("Categorical features prepared.")


# ============================================================
# 7. REMOVE UNUSED AND POST-OUTCOME COLUMNS
# ============================================================

def select_model_features(df):

    print("\n5. MODEL FEATURE SELECTION")
    print("-" * 50)

    # IDs and original timestamps are retained for auditing
    # and chronological splitting, not model input.

    audit_columns = [
        "order_id",
        "customer_id",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date"
    ]

    # Keep only selected model features.
    # Never include actual delivery timestamps or delivery hours.

    model_features = [
        "purchase_hour_sin",
        "purchase_hour_cos",
        "purchase_dow_sin",
        "purchase_dow_cos",
        "purchase_month_sin",
        "purchase_month_cos",
        "purchase_day",
        "purchase_week",
        "purchase_quarter",
        "estimated_delivery_days",
        "approval_delay_log",
        "item_count",
        "seller_count",
        "total_product_value_log",
        "total_freight_value_log",
        "average_item_price_log",
        "category_count",
        "average_product_weight_log",
        "multi_item_order",
        "multi_seller_order",
        "customer_state",
        "customer_city",
        "seller_state",
        "seller_city"
    ]

    required_columns = (
        audit_columns + model_features + ["target"]
    )

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    output_df = df[required_columns].copy()

    print("Audit columns:", len(audit_columns))
    print("Model features:", len(model_features))
    print("Target column: 1")
    print("Total output columns:", output_df.shape[1])

    return output_df


# ============================================================
# 8. DATA VALIDATION
# ============================================================

def validate_dataset(df):

    print("\n6. DATASET VALIDATION")
    print("-" * 50)

    print("Dataset shape:", df.shape)

    print(
        "Duplicate orders:",
        df["order_id"].duplicated().sum()
    )

    print("\nTarget distribution:")

    print(
        df["target"].value_counts().sort_index()
    )

    print("\nMissing values:")

    print(
        df.isnull().sum()[
            df.isnull().sum() > 0
        ]
    )

    if df["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs detected.")

    if df["target"].isnull().any():
        raise ValueError("Missing target values detected.")

    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError("Invalid target labels detected.")

    if (
        df["estimated_delivery_days"].isna().any()
        or (df["estimated_delivery_days"] < 0).any()
    ):
        raise ValueError(
            "Invalid estimated delivery lead times detected."
        )

    print("\nValidation completed.")


# ============================================================
# 9. SAVE DATASET
# ============================================================

def save_dataset(df):

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nDATASET SAVED")
    print("-" * 50)

    print("Output file:", OUTPUT_FILE)

    print("Final shape:", df.shape)


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    df = load_data()

    create_date_features(df)

    create_approval_features(df)

    create_order_features(df)

    prepare_categorical_features(df)

    df = select_model_features(df)

    validate_dataset(df)

    save_dataset(df)

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    main()
