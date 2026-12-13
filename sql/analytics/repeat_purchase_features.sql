-- ============================================================
-- NEXUS 2.0
-- REPEAT PURCHASE PREDICTION
-- STEP 8: CUSTOMER-LEVEL FEATURE ENGINEERING
-- ============================================================

WITH snapshot_dates AS (
    SELECT
        generate_series(
            DATE '2017-03-03',
            DATE '2018-07-03',
            INTERVAL '1 month'
        )::date AS snapshot_date
),

-- Aggregate item revenue at order level first
order_revenue AS (
    SELECT
        order_id,
        SUM(price) AS historical_revenue
    FROM mart.fact_order_items
    GROUP BY order_id
),

-- Historical orders available before each snapshot
customer_history AS (
    SELECT
        s.snapshot_date,
        o.customer_key,
        o.order_id,
        o.order_purchase_timestamp,
        COALESCE(r.historical_revenue, 0) AS order_revenue
    FROM snapshot_dates s
    JOIN mart.fact_orders o
        ON o.order_purchase_timestamp >=
           s.snapshot_date - INTERVAL '180 days'
       AND o.order_purchase_timestamp < s.snapshot_date
    LEFT JOIN order_revenue r
        ON r.order_id = o.order_id
),

-- Calculate customer-level features
customer_features AS (
    SELECT
        snapshot_date,
        customer_key,

        COUNT(*) FILTER (
            WHERE order_purchase_timestamp >=
                  snapshot_date - INTERVAL '30 days'
        ) AS orders_30d,

        COUNT(*) FILTER (
            WHERE order_purchase_timestamp >=
                  snapshot_date - INTERVAL '90 days'
        ) AS orders_90d,

        COUNT(*) AS orders_180d,

        snapshot_date::date -
            MAX(order_purchase_timestamp::date)
            AS days_since_last_order,

        SUM(order_revenue) AS historical_revenue_180d,

        AVG(order_revenue) AS average_order_value_180d

    FROM customer_history
    GROUP BY snapshot_date, customer_key
)

-- Preview first 20 customer-snapshot records
SELECT *
FROM customer_features
ORDER BY snapshot_date, customer_key
LIMIT 20;

