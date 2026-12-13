-- ============================================================
-- NEXUS 2.0
-- OPTIMIZED 90-DAY REPEAT PURCHASE TARGET
-- ============================================================

WITH snapshot_dates AS (
    SELECT generate_series(
        DATE '2017-03-03',
        DATE '2018-07-03',
        INTERVAL '1 month'
    )::date AS snapshot_date
),

eligible_customers AS (
    SELECT DISTINCT
        s.snapshot_date,
        o.customer_key
    FROM snapshot_dates s
    JOIN mart.fact_orders o
      ON o.order_purchase_timestamp >=
         s.snapshot_date - INTERVAL '180 days'
     AND o.order_purchase_timestamp < s.snapshot_date
),

future_purchases AS (
    SELECT DISTINCT
        e.snapshot_date,
        e.customer_key
    FROM eligible_customers e
    JOIN mart.fact_orders f
      ON f.customer_key = e.customer_key
     AND f.order_purchase_timestamp >= e.snapshot_date
     AND f.order_purchase_timestamp <
         e.snapshot_date + INTERVAL '90 days'
)

SELECT
    COUNT(*) AS total_customer_snapshots,

    COUNT(DISTINCT e.customer_key) AS unique_customers,

    COUNT(*) FILTER (
        WHERE f.customer_key IS NOT NULL
    ) AS positive_labels,

    COUNT(*) FILTER (
        WHERE f.customer_key IS NULL
    ) AS negative_labels,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE f.customer_key IS NOT NULL
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS positive_rate_percentage

FROM eligible_customers e
LEFT JOIN future_purchases f
  ON f.snapshot_date = e.snapshot_date
 AND f.customer_key = e.customer_key;

