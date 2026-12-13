-- ============================================================
-- NEXUS 2.0
-- REPEAT PURCHASE PREDICTION
-- STEP 1: TRANSACTION DATA AUDIT
-- ============================================================

-- QUERY 1: Transaction date coverage

SELECT
    COUNT(*) AS total_orders,
    COUNT(DISTINCT customer_key) AS unique_customers,
    MIN(order_purchase_timestamp) AS first_purchase_date,
    MAX(order_purchase_timestamp) AS last_purchase_date,
    COUNT(*) FILTER (
        WHERE order_purchase_timestamp IS NULL
    ) AS missing_purchase_dates
FROM mart.fact_orders;


-- QUERY 2: One-time vs Repeat Customers

SELECT
    COUNT(*) AS total_customers,

    COUNT(*) FILTER (
        WHERE order_count = 1
    ) AS one_time_customers,

    COUNT(*) FILTER (
        WHERE order_count > 1
    ) AS repeat_customers

FROM (
    SELECT
        customer_key,
        COUNT(DISTINCT order_id) AS order_count
    FROM mart.fact_orders
    GROUP BY customer_key
) customer_orders;
