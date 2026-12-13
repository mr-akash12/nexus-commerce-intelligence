
import numpy as np
import pandas as pd

from pathlib import Path

from data_loader import load_training_data


# ============================================================
# NEXUS 2.0
# STEP 21: ADVANCED FEATURE ENGINEERING
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "features" / "repeat_purchase"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


BASE_FEATURES = [
    "orders_30d",
    "orders_90d",
    "orders_180d",
    "days_since_last_order",
    "historical_revenue_180d",
    "average_order_value_180d"
]


def create_features():

    print("=" * 65)
    print("NEXUS 2.0 - ADVANCED FEATURE ENGINEERING")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load historical training dataset
    # --------------------------------------------------------

    df = load_training_data()

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"]
    )

    print("\nOriginal dataset shape:", df.shape)

    # --------------------------------------------------------
    # 2. Validate input columns
    # --------------------------------------------------------

    required_columns = (
        BASE_FEATURES
        + ["snapshot_date", "customer_key", "target"]
    )

    missing_columns = (
        set(required_columns) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values detected in source data."
        )

    # --------------------------------------------------------
    # 3. Purchase frequency ratios
    # --------------------------------------------------------

    df["purchase_frequency_ratio"] = (
        df["orders_30d"] /
        (df["orders_180d"] + 1)
    )

    df["recent_purchase_intensity"] = (
        df["orders_90d"] /
        (df["orders_180d"] + 1)
    )

    # --------------------------------------------------------
    # 4. Recency-based features
    # --------------------------------------------------------

    df["purchase_recency_score"] = (
        1 / (1 + df["days_since_last_order"])
    )

    df["recent_activity_flag"] = (
        df["days_since_last_order"] <= 30
    ).astype(int)

    # --------------------------------------------------------
    # 5. Historical purchase behaviour
    # --------------------------------------------------------

    df["repeat_history_flag"] = (
        df["orders_180d"] >= 2
    ).astype(int)

    df["customer_activity_score"] = (
        df["orders_30d"] * 3
        + df["orders_90d"] * 2
        + df["orders_180d"]
    )

    # --------------------------------------------------------
    # 6. Revenue behaviour
    # --------------------------------------------------------

    df["revenue_per_order"] = (
        df["historical_revenue_180d"] /
        df["orders_180d"].replace(0, np.nan)
    )

    df["revenue_per_order"] = (
        df["revenue_per_order"].fillna(0)
    )

    df["revenue_activity_ratio"] = (
        df["historical_revenue_180d"] /
        (df["average_order_value_180d"] + 1)
    )

    # --------------------------------------------------------
    # 7. Feature validation
    # --------------------------------------------------------

    engineered_features = [
        "purchase_frequency_ratio",
        "recent_purchase_intensity",
        "purchase_recency_score",
        "recent_activity_flag",
        "repeat_history_flag",
        "customer_activity_score",
        "revenue_per_order",
        "revenue_activity_ratio"
    ]

    print("\nENGINEERED FEATURES")
    for feature in engineered_features:
        print("-", feature)

    if df[engineered_features].isnull().any().any():
        raise ValueError(
            "Missing values found in engineered features."
        )

    if not np.isfinite(
        df[engineered_features].to_numpy()
    ).all():
        raise ValueError(
            "Infinite values detected in engineered features."
        )

    # --------------------------------------------------------
    # 8. Save engineered dataset
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR / "repeat_purchase_engineered.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    # --------------------------------------------------------
    # 9. Save feature summary
    # --------------------------------------------------------

    feature_summary = df[
        BASE_FEATURES + engineered_features
    ].describe().transpose()

    feature_summary.to_csv(
        OUTPUT_DIR / "engineered_feature_summary.csv"
    )

    # --------------------------------------------------------
    # 10. Final output
    # --------------------------------------------------------

    print("\nORIGINAL FEATURES:", len(BASE_FEATURES))
    print("NEW FEATURES:", len(engineered_features))

    print(
        "TOTAL FEATURES:",
        len(BASE_FEATURES) + len(engineered_features)
    )

    print("\nENGINEERED DATASET SHAPE:", df.shape)

    print("\nOUTPUT FILES SAVED")
    print(output_path)

    print("\nSTEP 21 COMPLETED")

    return df


if __name__ == "__main__":
    create_features()
