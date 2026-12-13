
import pandas as pd

from data_loader import load_training_data


# ============================================================
# NEXUS 2.0
# STEP 15 / 17: ML DATA PREPARATION
# Chronological split with 90-day outcome separation
# ============================================================

FEATURES = [
    "orders_30d",
    "orders_90d",
    "orders_180d",
    "days_since_last_order",
    "historical_revenue_180d",
    "average_order_value_180d"
]

TARGET = "target"


def prepare_dataset():

    print("=" * 65)
    print("NEXUS 2.0 - ML DATA PREPARATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------------

    df = load_training_data()

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"]
    )

    print("\nOriginal dataset:", df.shape)

    # --------------------------------------------------------
    # 2. Validate required columns
    # --------------------------------------------------------

    required_columns = (
        FEATURES + [TARGET, "snapshot_date", "customer_key"]
    )

    missing_columns = (
        set(required_columns) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # 3. Missing value validation
    # --------------------------------------------------------

    missing_values = df[required_columns].isnull().sum()

    print("\nMISSING VALUE CHECK")
    print(missing_values)

    if missing_values.any():
        raise ValueError(
            "Missing values detected. Investigate before training."
        )

    # --------------------------------------------------------
    # 4. Duplicate snapshot validation
    # --------------------------------------------------------

    duplicates = df.duplicated(
        subset=["snapshot_date", "customer_key"]
    ).sum()

    print("\nDuplicate customer snapshots:", duplicates)

    if duplicates > 0:
        raise ValueError(
            "Duplicate customer snapshots found."
        )

    # --------------------------------------------------------
    # 5. Target validation
    # --------------------------------------------------------

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only binary values 0 and 1."
        )

    print("\nTARGET DISTRIBUTION")
    print(df[TARGET].value_counts())
    print(
        "Positive rate:",
        round(df[TARGET].mean() * 100, 3),
        "%"
    )

    # --------------------------------------------------------
    # 6. Feature validation
    # --------------------------------------------------------

    if (df[FEATURES] < 0).any().any():
        raise ValueError(
            "Negative values detected in features."
        )

    frequency_valid = (
        (df["orders_30d"] <= df["orders_90d"]).all()
        and
        (df["orders_90d"] <= df["orders_180d"]).all()
    )

    if not frequency_valid:
        raise ValueError(
            "Purchase frequency consistency failed."
        )

    print("\nFEATURE VALIDATION PASSED")

    # --------------------------------------------------------
    # 7. Corrected chronological split
    # --------------------------------------------------------

    train = df[
        df["snapshot_date"] <= pd.Timestamp("2017-12-03")
    ].copy()

    validation = df[
        df["snapshot_date"] == pd.Timestamp("2018-03-03")
    ].copy()

    test = df[
        df["snapshot_date"] == pd.Timestamp("2018-07-03")
    ].copy()

    splits = {
        "TRAIN": train,
        "VALIDATION": validation,
        "TEST": test
    }

    print("\n" + "=" * 65)
    print("CHRONOLOGICAL SPLIT RESULTS")
    print("=" * 65)

    for name, data in splits.items():

        if data.empty:
            raise ValueError(
                f"{name} split is empty."
            )

        positives = int(data[TARGET].sum())
        negatives = int(len(data) - positives)

        print(f"\n{name}")
        print("-" * 45)

        print("Records:", len(data))
        print(
            "Unique customers:",
            data["customer_key"].nunique()
        )

        print("Positive:", positives)
        print("Negative:", negatives)

        print(
            "Positive rate:",
            round(data[TARGET].mean() * 100, 3),
            "%"
        )

        print(
            "Snapshot date:",
            data["snapshot_date"].min().date()
        )

        if positives == 0 or negatives == 0:
            raise ValueError(
                f"{name} split does not contain both target classes."
            )

    # --------------------------------------------------------
    # 8. Temporal separation validation
    # --------------------------------------------------------

    train_last_date = train["snapshot_date"].max()
    validation_date = validation["snapshot_date"].min()
    test_date = test["snapshot_date"].min()

    if (
        validation_date - train_last_date
    ).days < 90:
        raise ValueError(
            "Training and validation outcome windows overlap."
        )

    if (
        test_date - validation_date
    ).days < 90:
        raise ValueError(
            "Validation and test outcome windows overlap."
        )

    print("\nTEMPORAL SEPARATION CHECK PASSED")

    print(
        "Training last snapshot:",
        train_last_date.date()
    )

    print(
        "Validation snapshot:",
        validation_date.date()
    )

    print(
        "Test snapshot:",
        test_date.date()
    )

    # --------------------------------------------------------
    # 9. Prepare X and y
    # --------------------------------------------------------

    X_train = train[FEATURES].copy()
    y_train = train[TARGET].copy()

    X_val = validation[FEATURES].copy()
    y_val = validation[TARGET].copy()

    X_test = test[FEATURES].copy()
    y_test = test[TARGET].copy()

    # --------------------------------------------------------
    # 10. Final dataset information
    # --------------------------------------------------------

    print("\nFEATURES")
    print(FEATURES)

    print("\nTRAINING FEATURE SHAPE:", X_train.shape)
    print("VALIDATION FEATURE SHAPE:", X_val.shape)
    print("TEST FEATURE SHAPE:", X_test.shape)

    print(
        "\nCustomer ID and snapshot date excluded from model inputs."
    )

    print("\nDATA PREPARATION COMPLETED")

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    )


if __name__ == "__main__":
    prepare_dataset()
