-- ============================================================
-- NEXUS 2.0
-- REPEAT PURCHASE PREDICTION
-- STEP 12: FINAL ML TRAINING DATASET
-- ============================================================

-- Aggregate revenue at order level to prevent join fanout
WITH order_revenue AS (
    SELECT
        order_id,
        SUM(price) AS order_revenue
    FROM mart.fact_order_items
    GROUP BY order_id
),

-- Generate the same monthly snapshots used for target labels
snapshot_dates AS (
    SELECT generate_series(
        DATE '2017-03-03',
        DATE '2018-07-03',
        INTERVAL '1 month'
    )::date AS snapshot_date
),

-- Collect historical orders only
customer_history AS (
    SELECT
        s.snapshot_date,
        o.customer_key,
        o.order_id,
        o.order_purchase_timestamp,
        COALESCE(r.order_revenue, 0) AS order_revenue
    FROM snapshot_dates s
    JOIN mart.fact_orders o
      ON o.order_purchase_timestamp >=
         s.snapshot_date - INTERVAL '180 days'
     AND o.order_purchase_timestamp < s.snapshot_date
    LEFT JOIN order_revenue r
      ON r.order_id = o.order_id
),

-- Calculate leakage-free customer features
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

        snapshot_date -
            MAX(order_purchase_timestamp::date)
            AS days_since_last_order,

        SUM(order_revenue) AS historical_revenue_180d,

        AVG(order_revenue) AS average_order_value_180d

    FROM customer_history
    GROUP BY snapshot_date, customer_key
)

-- Combine features with previously created target labels
SELECT
    f.snapshot_date,
    f.customer_key,
    f.orders_30d,
    f.orders_90d,
    f.orders_180d,
    f.days_since_last_order,
    f.historical_revenue_180d,
    f.average_order_value_180d,
    t.target

INTO analytics.repeat_purchase_training_dataset

FROM customer_features f
INNER JOIN analytics.repeat_purchase_targets t
    ON f.snapshot_date = t.snapshot_date
   AND f.customer_key = t.customer_key;




SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT customer_key) AS unique_customers,
    COUNT(*) FILTER (WHERE target = 1) AS positive_labels,
    COUNT(*) FILTER (WHERE target = 0) AS negative_labels,
    COUNT(*) FILTER (WHERE orders_30d > orders_90d)
        AS invalid_frequency,
    COUNT(*) FILTER (WHERE days_since_last_order < 0)
        AS invalid_recency,
    COUNT(*) FILTER (WHERE historical_revenue_180d < 0)
        AS negative_revenue
FROM analytics.repeat_purchase_training_dataset;