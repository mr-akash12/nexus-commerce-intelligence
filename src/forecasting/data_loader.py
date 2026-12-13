
import os
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

load_dotenv(ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in .env")

engine = create_engine(DATABASE_URL)

OUTPUT_DIR = ROOT / "artifacts" / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. SQL extraction
# --------------------------------------------------

QUERY = """
SELECT
    DATE_TRUNC(
        'week',
        fo.order_purchase_timestamp
    )::date AS week_start,

    COALESCE(
        dp.category_english,
        'unknown'
    ) AS product_category,

    COUNT(DISTINCT foi.order_id) AS total_orders,

    COUNT(*) AS units_sold,

    ROUND(
        SUM(foi.price)::numeric,
        2
    ) AS total_revenue

FROM mart.fact_order_items foi

JOIN mart.fact_orders fo
    ON foi.order_id = fo.order_id

LEFT JOIN mart.dim_products dp
    ON foi.product_key = dp.product_key

WHERE fo.order_purchase_timestamp IS NOT NULL

  AND fo.order_status NOT IN (
      'canceled',
      'unavailable'
  )

GROUP BY 1, 2

ORDER BY 1, 2;
"""


# --------------------------------------------------
# 3. Load demand data
# --------------------------------------------------

def load_demand_data():

    print("\nConnecting to PostgreSQL...")

    with engine.connect() as connection:
        df = pd.read_sql(text(QUERY), connection)

    df["week_start"] = pd.to_datetime(df["week_start"])

    print("\n========== DEMAND DATA LOADED ==========")

    print("Dataset shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDate range:")
    print(df["week_start"].min(), "to", df["week_start"].max())

    print("\nUnique categories:", df["product_category"].nunique())

    print(
        "\nUnknown category records:",
        df[df["product_category"] == "unknown"].shape[0]
    )

    print("\nTotal units sold:", df["units_sold"].sum())

    print("\nSample records:")
    print(df.head(10).to_string(index=False))

    print("\nLatest 10 records:")
    print(df.tail(10).to_string(index=False))

    output_file = OUTPUT_DIR / "weekly_category_demand.csv"

    df.to_csv(output_file, index=False)

    print("\nDataset saved:", output_file)

    return df


if __name__ == "__main__":
    load_demand_data()
