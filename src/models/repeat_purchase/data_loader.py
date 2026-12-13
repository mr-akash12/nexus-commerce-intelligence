
import os
import pandas as pd

from sqlalchemy import create_engine, text
from dotenv import load_dotenv


# ============================================================
# NEXUS 2.0
# REPEAT PURCHASE PREDICTION
# STEP 13: DATA LOADER
# ============================================================

# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL not found. Please check your .env file."
    )


# PostgreSQL connection
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)


def load_training_data():

    query = """
        SELECT
            snapshot_date,
            customer_key,
            orders_30d,
            orders_90d,
            orders_180d,
            days_since_last_order,
            historical_revenue_180d,
            average_order_value_180d,
            target
        FROM analytics.repeat_purchase_training_dataset
        ORDER BY snapshot_date, customer_key;
    """

    with engine.connect() as connection:
        df = pd.read_sql_query(
            text(query),
            connection
        )

    return df


def main():

    print("=" * 60)
    print("NEXUS 2.0 - REPEAT PURCHASE PREDICTION")
    print("POSTGRESQL DATA LOADER")
    print("=" * 60)

    print("\nConnecting to PostgreSQL...")

    df = load_training_data()

    print("\nDataset loaded successfully!")

    # Dataset dimensions
    print("\nDataset Shape:")
    print(df.shape)

    # Column information
    print("\nDataset Columns:")
    print(df.columns.tolist())

    # Data types
    print("\nData Types:")
    print(df.dtypes)

    # First five records
    print("\nFirst 5 Records:")
    print(df.head())

    # Missing values
    print("\nMissing Value Analysis:")
    print(df.isnull().sum())

    # Duplicate records
    print("\nDuplicate Records:")
    print(df.duplicated(
        subset=["snapshot_date", "customer_key"]
    ).sum())

    # Target distribution
    print("\nTarget Distribution:")
    print(df["target"].value_counts())

    print("\nTarget Percentage:")
    print(
        df["target"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nData loading completed successfully!")

    print("=" * 60)


if __name__ == "__main__":
    main()
