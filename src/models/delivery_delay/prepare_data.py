
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "delivery_delay"
    / "delivery_delay_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "delivery_delay"
    / "prepared"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

NUMERICAL_FEATURES = [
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
    "multi_seller_order"
]

CATEGORICAL_FEATURES = [
    "customer_state",
    "customer_city",
    "seller_state",
    "seller_city"
]

AUDIT_COLUMNS = [
    "order_id",
    "customer_id",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_estimated_delivery_date"
]

TARGET_COLUMN = "target"

MODEL_FEATURES = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    print("=" * 65)
    print("NEXUS 2.0 - DELIVERY DELAY DATA PREPARATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"],
        errors="coerce"
    )

    print("\nRaw dataset shape:", df.shape)

    return df


# ============================================================
# 4. DATA VALIDATION
# ============================================================

def validate_data(df):

    print("\n1. DATA VALIDATION")
    print("-" * 50)

    required_columns = (
        AUDIT_COLUMNS + MODEL_FEATURES + [TARGET_COLUMN]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs detected.")

    if df[TARGET_COLUMN].isnull().any():
        raise ValueError("Missing target values detected.")

    if df["order_purchase_timestamp"].isnull().any():
        raise ValueError("Missing purchase timestamps detected.")

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Invalid target labels detected.")

    print("Required columns: valid")
    print("Duplicate orders: 0")
    print("Target labels: valid")
    print("Purchase timestamps: valid")


# ============================================================
# 5. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def chronological_split(df):

    print("\n2. CHRONOLOGICAL DATA SPLITTING")
    print("-" * 50)

    df = df.sort_values(
        "order_purchase_timestamp",
        kind="mergesort"
    ).reset_index(drop=True)

    total_records = len(df)

    train_end = int(total_records * 0.70)

    validation_end = int(total_records * 0.85)

    train_df = df.iloc[:train_end].copy()

    validation_df = df.iloc[
        train_end:validation_end
    ].copy()

    test_df = df.iloc[validation_end:].copy()

    splits = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df
    }

    for name, split_df in splits.items():

        print(f"\n{name.upper()}")

        print("Records:", len(split_df))

        print(
            "Start date:",
            split_df["order_purchase_timestamp"].min()
        )

        print(
            "End date:",
            split_df["order_purchase_timestamp"].max()
        )

        print(
            "Late orders:",
            int(split_df[TARGET_COLUMN].sum())
        )

        print(
            "Late rate:",
            round(split_df[TARGET_COLUMN].mean() * 100, 2),
            "%"
        )

    # Confirm chronological boundaries
    if not (
        train_df["order_purchase_timestamp"].max()
        <= validation_df["order_purchase_timestamp"].min()
    ):
        raise ValueError("Train/validation date overlap detected.")

    if not (
        validation_df["order_purchase_timestamp"].max()
        <= test_df["order_purchase_timestamp"].min()
    ):
        raise ValueError("Validation/test date overlap detected.")

    return train_df, validation_df, test_df


# ============================================================
# 6. BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor():

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


# ============================================================
# 7. FIT ON TRAIN AND TRANSFORM ALL SPLITS
# ============================================================

def preprocess_data(
    train_df,
    validation_df,
    test_df
):

    print("\n3. PREPROCESSING")
    print("-" * 50)

    preprocessor = build_preprocessor()

    X_train = train_df[MODEL_FEATURES]
    X_validation = validation_df[MODEL_FEATURES]
    X_test = test_df[MODEL_FEATURES]

    y_train = train_df[TARGET_COLUMN].astype(int)
    y_validation = validation_df[TARGET_COLUMN].astype(int)
    y_test = test_df[TARGET_COLUMN].astype(int)

    # Fit ONLY on training data
    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    # Transform validation and test without refitting
    X_validation_processed = preprocessor.transform(
        X_validation
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print("Preprocessing fitted on training data only.")

    print("Training matrix:", X_train_processed.shape)

    print("Validation matrix:", X_validation_processed.shape)

    print("Test matrix:", X_test_processed.shape)

    return (
        preprocessor,
        X_train_processed,
        X_validation_processed,
        X_test_processed,
        y_train,
        y_validation,
        y_test
    )


# ============================================================
# 8. SAVE PREPARED DATA
# ============================================================

def save_prepared_data(
    train_df,
    validation_df,
    test_df,
    preprocessor,
    X_train,
    X_validation,
    X_test,
    y_train,
    y_validation,
    y_test
):

    print("\n4. SAVING PREPARED DATA")
    print("-" * 50)

    splits = {
        "train": (train_df, X_train, y_train),
        "validation": (
            validation_df,
            X_validation,
            y_validation
        ),
        "test": (test_df, X_test, y_test)
    }

    for name, (source_df, X, y) in splits.items():

        # Save sparse feature matrix
        save_npz(
            OUTPUT_DIR / f"X_{name}.npz",
            X
        )

        # Save target
        y.to_frame(name=TARGET_COLUMN).to_csv(
            OUTPUT_DIR / f"y_{name}.csv",
            index=False
        )

        # Save audit information separately
        source_df[AUDIT_COLUMNS].to_csv(
            OUTPUT_DIR / f"{name}_audit.csv",
            index=False
        )

        print(
            f"{name}: X={X.shape}, y={y.shape}"
        )

    # Save fitted preprocessing pipeline
    joblib.dump(
        preprocessor,
        OUTPUT_DIR / "preprocessor.joblib"
    )

    # Save feature names
    feature_names = (
        preprocessor.get_feature_names_out().tolist()
    )

    with open(
        OUTPUT_DIR / "feature_names.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            feature_names,
            file,
            indent=4
        )

    # Save split metadata
    metadata = {
        "total_records": len(train_df)
        + len(validation_df)
        + len(test_df),

        "train_records": len(train_df),
        "validation_records": len(validation_df),
        "test_records": len(test_df),

        "train_late_orders": int(y_train.sum()),
        "validation_late_orders": int(y_validation.sum()),
        "test_late_orders": int(y_test.sum()),

        "train_start": str(
            train_df["order_purchase_timestamp"].min()
        ),

        "train_end": str(
            train_df["order_purchase_timestamp"].max()
        ),

        "validation_start": str(
            validation_df["order_purchase_timestamp"].min()
        ),

        "validation_end": str(
            validation_df["order_purchase_timestamp"].max()
        ),

        "test_start": str(
            test_df["order_purchase_timestamp"].min()
        ),

        "test_end": str(
            test_df["order_purchase_timestamp"].max()
        ),

        "numerical_features": len(NUMERICAL_FEATURES),
        "categorical_features": len(CATEGORICAL_FEATURES),
        "encoded_features": len(feature_names),

        "preprocessing_fit": "training_only"
    }

    with open(
        OUTPUT_DIR / "split_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nSaved preprocessor, feature names and metadata.")


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    df = load_data()

    validate_data(df)

    train_df, validation_df, test_df = (
        chronological_split(df)
    )

    (
        preprocessor,
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    ) = preprocess_data(
        train_df,
        validation_df,
        test_df
    )

    save_prepared_data(
        train_df,
        validation_df,
        test_df,
        preprocessor,
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )

    print("\n" + "=" * 65)
    print("DATA PREPARATION COMPLETED SUCCESSFULLY!")
    print("=" * 65)

    print("\nOutput folder:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
