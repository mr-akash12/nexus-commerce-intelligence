-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- QUERY 1: OVERALL DELIVERY KPIs
-- ============================================================

SELECT
    COUNT(*) AS total_orders,

    COUNT(*) FILTER (
        WHERE order_status = 'delivered'
    ) AS delivered_orders,

    COUNT(*) FILTER (
        WHERE order_status = 'shipped'
    ) AS shipped_orders,

    COUNT(*) FILTER (
        WHERE order_status = 'canceled'
    ) AS cancelled_orders,

    COUNT(*) FILTER (
        WHERE order_status = 'unavailable'
    ) AS unavailable_orders,

    COUNT(*) FILTER (
        WHERE delivery_hours IS NOT NULL
    ) AS orders_with_delivery_time,

    ROUND(
        AVG(delivery_hours)::NUMERIC, 2
    ) AS avg_delivery_hours,

    ROUND(
        AVG(delivery_hours / 24.0)::NUMERIC, 2
    ) AS avg_delivery_days

FROM mart.fact_orders;

-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- SCHEMA CHECK: FACT ORDERS
-- ============================================================

SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
  AND table_name = 'fact_orders'
ORDER BY ordinal_position;



-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- QUERY 2: ON-TIME VS LATE DELIVERY ANALYSIS
-- PRIMARY DEFINITION: DELIVERY DAYS VS ESTIMATE
-- ============================================================

SELECT
    CASE
        WHEN delivery_days_vs_estimate > 0
            THEN 'Late'

        WHEN delivery_days_vs_estimate <= 0
            THEN 'On-Time'

        ELSE 'Unknown'
    END AS delivery_status,

    COUNT(*) AS total_orders,

    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (), 2
    ) AS delivery_percentage,

    ROUND(
        AVG(delivery_hours)::NUMERIC, 2
    ) AS avg_delivery_hours,

    ROUND(
        AVG(delivery_hours / 24.0)::NUMERIC, 2
    ) AS avg_delivery_days

FROM mart.fact_orders

WHERE order_status = 'delivered'

GROUP BY 1
ORDER BY total_orders DESC;
-- ============================================================
-- DELIVERY DATE LOGIC RECONCILIATION
-- ============================================================

SELECT
    COUNT(*) AS delivered_orders,

    COUNT(*) FILTER (
        WHERE delivery_days_vs_estimate > 0
    ) AS late_by_days,

    COUNT(*) FILTER (
        WHERE delivery_days_vs_estimate <= 0
    ) AS on_time_by_days,

    COUNT(*) FILTER (
        WHERE delivery_days_vs_estimate IS NULL
    ) AS missing_delivery_difference,

    COUNT(*) FILTER (
        WHERE order_delivered_customer_date >
              order_estimated_delivery_date
    ) AS late_by_timestamp

FROM mart.fact_orders
WHERE order_status = 'delivered';


-- DELIVERY MISMATCH INVESTIGATION

SELECT
    CASE
        WHEN order_delivered_customer_date >
             order_estimated_delivery_date
             AND delivery_days_vs_estimate <= 0
        THEN 'Timestamp Late / Days On-Time'

        WHEN order_delivered_customer_date <=
             order_estimated_delivery_date
             AND delivery_days_vs_estimate > 0
        THEN 'Timestamp On-Time / Days Late'

        WHEN delivery_days_vs_estimate IS NULL
        THEN 'Missing Delivery Difference'

        ELSE 'Other'
    END AS mismatch_type,

    COUNT(*) AS total_orders

FROM mart.fact_orders

WHERE order_status = 'delivered'

GROUP BY 1
ORDER BY total_orders DESC;




-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- QUERY 3: AVERAGE DELIVERY TIME ANALYSIS
-- ============================================================

SELECT
    COUNT(*) AS total_delivered_orders,

    ROUND(
        AVG(delivery_hours)::NUMERIC, 2
    ) AS avg_delivery_hours,

    ROUND(
        AVG(delivery_hours / 24.0)::NUMERIC, 2
    ) AS avg_delivery_days,

    ROUND(
        MIN(delivery_hours / 24.0)::NUMERIC, 2
    ) AS minimum_delivery_days,

    ROUND(
        MAX(delivery_hours / 24.0)::NUMERIC, 2
    ) AS maximum_delivery_days,

    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY delivery_hours / 24.0)::NUMERIC,
        2
    ) AS median_delivery_days

FROM mart.fact_orders
WHERE order_status = 'delivered'
  AND delivery_hours IS NOT NULL;



-- ============================================================
-- NEXUS 2.0
-- SCHEMA CHECK: CUSTOMER ADDRESS DIMENSION
-- ============================================================

SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
  AND table_name = 'dim_customer_addresses'
ORDER BY ordinal_position;




-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- QUERY 4: STATE-WISE DELIVERY PERFORMANCE
-- ============================================================

WITH state_delivery AS (
    SELECT
        a.customer_state,

        f.order_id,

        f.delivery_hours,

        f.delivery_days_vs_estimate

    FROM mart.fact_orders f

    LEFT JOIN mart.dim_customer_addresses a
        ON f.customer_id = a.customer_id

    WHERE f.order_status = 'delivered'
)

SELECT
    customer_state,

    COUNT(DISTINCT order_id) AS total_delivered_orders,

    COUNT(*) FILTER (
        WHERE delivery_days_vs_estimate > 0
    ) AS late_orders,

    COUNT(*) FILTER (
        WHERE delivery_days_vs_estimate <= 0
    ) AS on_time_orders,

    ROUND(
        COUNT(*) FILTER (
            WHERE delivery_days_vs_estimate > 0
        ) * 100.0 /
        NULLIF(
            COUNT(*) FILTER (
                WHERE delivery_days_vs_estimate IS NOT NULL
            ), 0
        ), 2
    ) AS late_delivery_percentage,

    ROUND(
        AVG(delivery_hours / 24.0)::NUMERIC, 2
    ) AS avg_delivery_days

FROM state_delivery

GROUP BY customer_state

ORDER BY late_delivery_percentage DESC NULLS LAST;



-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- QUERY 5: SELLER TABLE SCHEMA VALIDATION
-- ============================================================

SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
  AND table_name = 'dim_sellers'
ORDER BY ordinal_position;



-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- QUERY 5: SELLER-WISE DELIVERY PERFORMANCE
-- ============================================================

WITH seller_delivery AS (
    SELECT
        s.seller_id,
        s.seller_state,
        f.order_id,
        o.delivery_hours,
        o.delivery_days_vs_estimate

    FROM mart.fact_order_items f

    INNER JOIN mart.dim_sellers s
        ON f.seller_key = s.seller_key

    INNER JOIN mart.fact_orders o
        ON f.order_id = o.order_id

    WHERE o.order_status = 'delivered'
),

seller_summary AS (
    SELECT
        seller_id,
        seller_state,

        COUNT(DISTINCT order_id) AS total_orders,

        COUNT(DISTINCT order_id) FILTER (
            WHERE delivery_days_vs_estimate > 0
        ) AS late_orders,

        COUNT(DISTINCT order_id) FILTER (
            WHERE delivery_days_vs_estimate <= 0
        ) AS on_time_orders,

        AVG(delivery_hours) AS avg_delivery_hours

    FROM seller_delivery

    GROUP BY seller_id, seller_state
)

SELECT
    seller_id,
    seller_state,
    total_orders,
    late_orders,
    on_time_orders,

    ROUND(
        late_orders * 100.0 /
        NULLIF(late_orders + on_time_orders, 0), 2
    ) AS late_delivery_percentage,

    ROUND(
        avg_delivery_hours / 24.0, 2
    ) AS avg_delivery_days,

    DENSE_RANK() OVER (
        ORDER BY
            late_orders * 100.0 /
            NULLIF(late_orders + on_time_orders, 0) DESC
    ) AS late_delivery_rank

FROM seller_summary

ORDER BY late_delivery_percentage DESC NULLS LAST

LIMIT 20;




-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- QUERY 6: ESTIMATED VS ACTUAL DELIVERY
-- ============================================================

SELECT
    CASE
        WHEN delivery_days_vs_estimate < 0
            THEN 'Delivered Early'

        WHEN delivery_days_vs_estimate = 0
            THEN 'Delivered On Estimated Date'

        WHEN delivery_days_vs_estimate > 0
            THEN 'Delivered Late'

        ELSE 'Unknown'
    END AS delivery_performance,

    COUNT(*) AS total_orders,

    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (), 2
    ) AS order_percentage,

    ROUND(
        AVG(delivery_days_vs_estimate)::NUMERIC, 2
    ) AS avg_days_difference,

    ROUND(
        MIN(delivery_days_vs_estimate)::NUMERIC, 2
    ) AS minimum_days_difference,

    ROUND(
        MAX(delivery_days_vs_estimate)::NUMERIC, 2
    ) AS maximum_days_difference

FROM mart.fact_orders

WHERE order_status = 'delivered'

GROUP BY 1

ORDER BY total_orders DESC;




-- ============================================================
-- NEXUS 2.0
-- MODULE 4: OPERATIONS & DELIVERY ANALYTICS
-- QUERY 7: OPERATIONS FINAL VALIDATION
-- ============================================================

SELECT
    COUNT(*) AS total_orders,

    COUNT(DISTINCT order_id) AS unique_orders,

    COUNT(*) FILTER (
        WHERE order_status = 'delivered'
    ) AS delivered_orders,

    COUNT(*) FILTER (
        WHERE order_status = 'delivered'
          AND delivery_days_vs_estimate > 0
    ) AS late_orders,

    COUNT(*) FILTER (
        WHERE order_status = 'delivered'
          AND delivery_days_vs_estimate <= 0
    ) AS on_time_orders,

    COUNT(*) FILTER (
        WHERE order_status = 'delivered'
          AND delivery_days_vs_estimate IS NULL
    ) AS missing_delivery_difference,

    ROUND(
        AVG(delivery_hours)::NUMERIC, 2
    ) AS average_delivery_hours,

    ROUND(
        AVG(delivery_days_vs_estimate)::NUMERIC, 2
    ) AS average_delivery_difference

FROM mart.fact_orders;
