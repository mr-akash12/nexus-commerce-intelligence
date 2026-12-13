
import os
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL not found. Please check your .env file."
    )

# Convert SQLAlchemy URL to Psycopg-compatible URL
DATABASE_URL = DATABASE_URL.replace(
    "postgresql+psycopg://",
    "postgresql://",
    1
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "delivery_delay"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "delivery_delay_raw.csv"


# ============================================================
# 2. SQL QUERY
# ============================================================

QUERY = """
WITH order_features AS (

    SELECT
        foi.order_id,

        COUNT(*) AS item_count,

        COUNT(DISTINCT foi.seller_key) AS seller_count,

        SUM(foi.price) AS total_product_value,

        SUM(foi.freight_value) AS total_freight_value,

        AVG(foi.price) AS average_item_price,

        COUNT(DISTINCT dp.category_english) AS category_count,

        AVG(dp.product_weight_g) AS average_product_weight

    FROM mart.fact_order_items foi

    LEFT JOIN mart.dim_products dp
        ON foi.product_key = dp.product_key

    GROUP BY foi.order_id
),

seller_features AS (

    SELECT
        foi.order_id,

        MODE() WITHIN GROUP (
            ORDER BY ds.seller_state
        ) AS seller_state,

        MODE() WITHIN GROUP (
            ORDER BY ds.seller_city
        ) AS seller_city

    FROM mart.fact_order_items foi

    LEFT JOIN mart.dim_sellers ds
        ON foi.seller_key = ds.seller_key

    GROUP BY foi.order_id
)

SELECT

    fo.order_id,

    fo.customer_id,

    fo.order_purchase_timestamp,

    fo.order_approved_at,

    fo.order_estimated_delivery_date,

    EXTRACT(
        HOUR FROM fo.order_purchase_timestamp
    ) AS purchase_hour,

    EXTRACT(
        DOW FROM fo.order_purchase_timestamp
    ) AS purchase_day_of_week,

    EXTRACT(
        MONTH FROM fo.order_purchase_timestamp
    ) AS purchase_month,

    EXTRACT(
        EPOCH FROM (
            fo.order_approved_at -
            fo.order_purchase_timestamp
        )
    ) / 3600.0 AS approval_delay_hours,

    ofe.item_count,

    ofe.seller_count,

    ofe.total_product_value,

    ofe.total_freight_value,

    ofe.average_item_price,

    ofe.category_count,

    ofe.average_product_weight,

    ca.customer_state,

    ca.customer_city,

    sf.seller_state,

    sf.seller_city,

    CASE
        WHEN fo.order_delivered_customer_date >
             fo.order_estimated_delivery_date
        THEN 1
        ELSE 0
    END AS target

FROM mart.fact_orders fo

LEFT JOIN order_features ofe
    ON fo.order_id = ofe.order_id

LEFT JOIN mart.dim_customer_addresses ca
    ON fo.customer_id = ca.customer_id

LEFT JOIN seller_features sf
    ON fo.order_id = sf.order_id

WHERE fo.order_status = 'delivered'

    AND fo.order_delivered_customer_date IS NOT NULL

    AND fo.order_estimated_delivery_date IS NOT NULL

    AND fo.order_approved_at IS NOT NULL;
"""


# ============================================================
# 3. DATA EXTRACTION
# ============================================================

def load_data():

    print("=" * 60)
    print("NEXUS 2.0 - DELIVERY DELAY PREDICTION")
    print("=" * 60)

    print("\nConnecting to PostgreSQL...")

    with psycopg.connect(DATABASE_URL) as conn:

        df = pd.read_sql_query(QUERY, conn)

    print("\nData extraction successful!")

    # --------------------------------------------------------
    # 4. BASIC VALIDATION
    # --------------------------------------------------------

    print("\nDATASET INFORMATION")
    print("-" * 40)

    print("Dataset shape:", df.shape)

    print("Total records:", len(df))

    print(
        "Unique orders:",
        df["order_id"].nunique()
    )

    print(
        "Duplicate orders:",
        df["order_id"].duplicated().sum()
    )

    # --------------------------------------------------------
    # 5. TARGET DISTRIBUTION
    # --------------------------------------------------------

    print("\nTARGET DISTRIBUTION")
    print("-" * 40)

    target_counts = df["target"].value_counts().sort_index()

    print(target_counts)

    target_percentages = (
        df["target"].value_counts(normalize=True).sort_index() * 100
    )

    print("\nTarget percentages:")

    print(target_percentages.round(2))

    # --------------------------------------------------------
    # 6. MISSING VALUE CHECK
    # --------------------------------------------------------

    print("\nMISSING VALUES")
    print("-" * 40)

    print(df.isnull().sum())

    # --------------------------------------------------------
    # 7. DATE RANGE
    # --------------------------------------------------------

    print("\nPURCHASE DATE RANGE")
    print("-" * 40)

    print(
        "Start date:",
        df["order_purchase_timestamp"].min()
    )

    print(
        "End date:",
        df["order_purchase_timestamp"].max()
    )

    # --------------------------------------------------------
    # 8. DATA VALIDATION
    # --------------------------------------------------------

    if df["order_id"].duplicated().any():
        raise ValueError(
            "Duplicate order IDs detected!"
        )

    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError(
            "Invalid target labels detected!"
        )

    # --------------------------------------------------------
    # 9. SAVE DATASET
    # --------------------------------------------------------

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nDATASET SAVED")
    print("-" * 40)

    print("File:", OUTPUT_FILE)

    print("\nDelivery delay data loading completed!")

    print("=" * 60)


# ============================================================
# 10. MAIN
# ============================================================

if __name__ == "__main__":
    load_data()
