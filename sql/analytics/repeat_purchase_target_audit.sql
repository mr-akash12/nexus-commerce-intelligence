-- ============================================================
-- NEXUS 2.0
-- REPEAT PURCHASE PREDICTION
-- STEP 2: MONTHLY TRANSACTION ACTIVITY AUDIT
-- ============================================================

-- QUERY 1: Monthly order and customer activity

SELECT
    DATE_TRUNC('month', order_purchase_timestamp)::date AS month,
    COUNT(DISTINCT order_id) AS total_orders,
    COUNT(DISTINCT customer_key) AS unique_customers,
    COUNT(*) FILTER (
        WHERE order_purchase_timestamp IS NULL
    ) AS missing_dates
FROM mart.fact_orders
GROUP BY 1
ORDER BY 1;


-- QUERY 2: Monthly customer purchase frequency

WITH monthly_customer_orders AS (
    SELECT
        DATE_TRUNC('month', order_purchase_timestamp)::date AS month,
        customer_key,
        COUNT(DISTINCT order_id) AS orders_in_month
    FROM mart.fact_orders
    WHERE order_purchase_timestamp IS NOT NULL
    GROUP BY 1, 2
)
SELECT
    month,
    COUNT(*) AS active_customers,
    COUNT(*) FILTER (
        WHERE orders_in_month = 1
    ) AS customers_with_one_order,
    COUNT(*) FILTER (
        WHERE orders_in_month > 1
    ) AS customers_with_multiple_orders
FROM monthly_customer_orders
GROUP BY month
ORDER BY month;




SELECT
    COUNT(*) AS total_months,
    MIN(month) AS first_month,
    MAX(month) AS last_month,
    COUNT(*) FILTER (WHERE total_orders = 0) AS zero_order_months,
    COUNT(*) FILTER (WHERE total_orders < 100) AS low_activity_months,
    SUM(total_orders) AS total_orders
FROM (
    SELECT
        DATE_TRUNC('month', order_purchase_timestamp)::date AS month,
        COUNT(DISTINCT order_id) AS total_orders
    FROM mart.fact_orders
    GROUP BY 1
) monthly_activity;



SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
  AND table_name = 'fact_orders'
ORDER BY ordinal_position;




SELECT
    order_count,
    COUNT(*) AS customer_count
FROM (
    SELECT
        customer_key,
        COUNT(DISTINCT order_id) AS order_count
    FROM mart.fact_orders
    GROUP BY customer_key
) customer_history
GROUP BY order_count
ORDER BY order_count;



SELECT
    MIN(order_purchase_timestamp)::date AS first_purchase_date,
    MAX(order_purchase_timestamp)::date AS last_purchase_date,

    (MAX(order_purchase_timestamp)::date - INTERVAL '90 days')::date
        AS latest_possible_snapshot_date,

    (MIN(order_purchase_timestamp)::date + INTERVAL '180 days')::date
        AS earliest_possible_snapshot_date

FROM mart.fact_orders;