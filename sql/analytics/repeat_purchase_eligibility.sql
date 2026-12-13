-- ============================================================
-- NEXUS 2.0
-- REPEAT PURCHASE PREDICTION
-- STEP 7: CUSTOMER SNAPSHOT ELIGIBILITY AUDIT
-- ============================================================

WITH snapshot_dates AS (
    SELECT
        generate_series(
            DATE '2017-03-03',
            DATE '2018-07-19',
            INTERVAL '1 month'
        )::date AS snapshot_date
),

customer_eligibility AS (
    SELECT
        s.snapshot_date,
        COUNT(DISTINCT o.customer_key) AS eligible_customers,
        COUNT(DISTINCT o.order_id) AS historical_orders
    FROM snapshot_dates s
    LEFT JOIN mart.fact_orders o
        ON o.order_purchase_timestamp >=
           s.snapshot_date - INTERVAL '180 days'
       AND o.order_purchase_timestamp < s.snapshot_date
    GROUP BY s.snapshot_date
)

SELECT
    snapshot_date,
    eligible_customers,
    historical_orders
FROM customer_eligibility
ORDER BY snapshot_date;
