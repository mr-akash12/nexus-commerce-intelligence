-- ============================================================
-- NEXUS 2.0
-- STEP 11: PERMANENT REPEAT PURCHASE TARGET TABLE
-- ============================================================

CREATE TABLE analytics.repeat_purchase_targets AS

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
    e.snapshot_date,
    e.customer_key,

    CASE
        WHEN f.customer_key IS NOT NULL THEN 1
        ELSE 0
    END AS target

FROM eligible_customers e
LEFT JOIN future_purchases f
  ON f.snapshot_date = e.snapshot_date
 AND f.customer_key = e.customer_key;


