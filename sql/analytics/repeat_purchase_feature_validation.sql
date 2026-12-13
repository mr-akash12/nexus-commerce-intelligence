-- NEXUS 2.0: STEP 9 - FEATURE VALIDATION

WITH snapshot_dates AS (
    SELECT generate_series(
        DATE '2017-03-03',
        DATE '2018-07-03',
        INTERVAL '1 month'
    )::date AS snapshot_date
),
order_revenue AS (
    SELECT order_id, SUM(price) AS revenue
    FROM mart.fact_order_items
    GROUP BY order_id
),
customer_history AS (
    SELECT
        s.snapshot_date,
        o.customer_key,
        o.order_id,
        o.order_purchase_timestamp,
        COALESCE(r.revenue, 0) AS revenue
    FROM snapshot_dates s
    JOIN mart.fact_orders o
      ON o.order_purchase_timestamp >= s.snapshot_date - INTERVAL '180 days'
     AND o.order_purchase_timestamp < s.snapshot_date
    LEFT JOIN order_revenue r ON r.order_id = o.order_id
),
features AS (
    SELECT
        snapshot_date,
        customer_key,
        COUNT(*) FILTER (
            WHERE order_purchase_timestamp >= snapshot_date - INTERVAL '30 days'
        ) AS orders_30d,
        COUNT(*) FILTER (
            WHERE order_purchase_timestamp >= snapshot_date - INTERVAL '90 days'
        ) AS orders_90d,
        COUNT(*) AS orders_180d,
        snapshot_date::date - MAX(order_purchase_timestamp::date)
            AS days_since_last_order,
        SUM(revenue) AS historical_revenue_180d,
        AVG(revenue) AS average_order_value_180d
    FROM customer_history
    GROUP BY snapshot_date, customer_key
)
SELECT
    COUNT(*) AS total_customer_snapshots,
    COUNT(DISTINCT customer_key) AS unique_customers,
    COUNT(*) FILTER (WHERE orders_30d > orders_90d)
        AS invalid_30d_frequency,
    COUNT(*) FILTER (WHERE orders_90d > orders_180d)
        AS invalid_90d_frequency,
    COUNT(*) FILTER (WHERE days_since_last_order < 0)
        AS invalid_recency,
    COUNT(*) FILTER (WHERE historical_revenue_180d < 0)
        AS negative_revenue,
    COUNT(*) FILTER (WHERE historical_revenue_180d IS NULL)
        AS missing_revenue
FROM features;
