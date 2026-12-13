-- NEXUS 2.0
-- Category-Level Weekly Demand Dataset

WITH weekly_category_sales AS (
    SELECT
        DATE_TRUNC(
            'week',
            fo.order_purchase_timestamp
        )::date AS week_start,

        dp.category_english AS product_category,

        COUNT(DISTINCT fo.order_id) AS total_orders,

        COUNT(*) AS units_sold,

        SUM(foi.price) AS total_revenue

    FROM mart.fact_order_items foi

    JOIN mart.fact_orders fo
        ON foi.order_key = fo.order_key

    JOIN mart.dim_products dp
        ON foi.product_key = dp.product_key

    WHERE fo.order_purchase_timestamp IS NOT NULL
      AND dp.category_english IS NOT NULL

    GROUP BY 1, 2
)

SELECT *
FROM weekly_category_sales
ORDER BY week_start, product_category;


SELECT
    table_name,
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
  AND table_name IN (
      'fact_order_items',
      'fact_orders',
      'dim_products'
  )
ORDER BY table_name, ordinal_position;



SELECT
    MAX(order_purchase_timestamp) AS last_order_date,
    COUNT(*) AS total_orders,
    COUNT(*) FILTER (
        WHERE order_purchase_timestamp >= '2018-09-01'
    ) AS september_orders,
    COUNT(*) FILTER (
        WHERE order_purchase_timestamp >= '2018-10-01'
    ) AS october_orders
FROM mart.fact_orders;




SELECT
    DATE_TRUNC('week', fo.order_purchase_timestamp)::date AS week_start,
    COUNT(DISTINCT foi.order_id) AS total_orders,
    SUM(1) AS units_sold,
    ROUND(SUM(foi.price)::numeric, 2) AS revenue
FROM mart.fact_order_items foi
JOIN mart.fact_orders fo
    ON foi.order_id = fo.order_id
WHERE fo.order_purchase_timestamp >= '2018-08-01'
GROUP BY 1
ORDER BY 1;




SELECT
    COUNT(DISTINCT fo.order_id) AS total_orders,
    COUNT(DISTINCT foi.order_id) AS orders_with_items,
    COUNT(*) AS total_items,
    MAX(fo.order_purchase_timestamp) AS latest_item_order_date
FROM mart.fact_orders fo
LEFT JOIN mart.fact_order_items foi
    ON fo.order_id = foi.order_id
WHERE fo.order_purchase_timestamp >= '2018-09-01';





SELECT
    DATE_TRUNC('week', fo.order_purchase_timestamp)::date AS week_start,
    COUNT(DISTINCT fo.order_id) AS total_orders,
    COUNT(DISTINCT foi.order_id) AS orders_with_items,
    COUNT(foi.order_id) AS item_rows,
    SUM(foi.price) AS item_revenue
FROM mart.fact_orders fo
LEFT JOIN mart.fact_order_items foi
    ON fo.order_id = foi.order_id
WHERE fo.order_purchase_timestamp >= '2018-08-01'
GROUP BY 1
ORDER BY 1;




SELECT
    fo.order_id,
    fo.order_purchase_timestamp,
    fo.order_status,
    foi.order_item_id,
    foi.price,
    dp.category_english
FROM mart.fact_orders fo
LEFT JOIN mart.fact_order_items foi
    ON fo.order_id = foi.order_id
LEFT JOIN mart.dim_products dp
    ON foi.product_key = dp.product_key
WHERE fo.order_purchase_timestamp >= '2018-09-01'
ORDER BY fo.order_purchase_timestamp;




SELECT
    fo.order_status,
    COUNT(DISTINCT fo.order_id) AS total_orders,
    COUNT(DISTINCT foi.order_id) AS orders_with_items,
    COUNT(foi.order_id) AS total_items
FROM mart.fact_orders fo
LEFT JOIN mart.fact_order_items foi
    ON fo.order_id = foi.order_id
WHERE fo.order_purchase_timestamp >= '2018-09-01'
GROUP BY fo.order_status
ORDER BY total_orders DESC;




SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
  AND table_name = 'fact_orders'
ORDER BY ordinal_position;




SELECT
    COUNT(*) AS total_orders,

    COUNT(*) FILTER (
        WHERE order_delivered_customer_date IS NOT NULL
          AND order_estimated_delivery_date IS NOT NULL
    ) AS eligible_delivered_orders,

    COUNT(*) FILTER (
        WHERE order_delivered_customer_date > order_estimated_delivery_date
    ) AS late_orders,

    COUNT(*) FILTER (
        WHERE order_delivered_customer_date <= order_estimated_delivery_date
    ) AS on_time_orders,

    COUNT(*) FILTER (
        WHERE order_delivered_customer_date IS NULL
    ) AS not_delivered_orders,

    COUNT(*) FILTER (
        WHERE order_estimated_delivery_date IS NULL
    ) AS missing_estimated_date

FROM mart.fact_orders;




SELECT
    table_schema,
    table_name,
    column_name,
    data_type
FROM information_schema.columns
WHERE
    (table_schema = 'mart'
     AND table_name IN (
         'fact_order_items',
         'dim_customer_addresses',
         'dim_sellers',
         'dim_products'
     ))
ORDER BY table_name, ordinal_position;



SELECT column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
AND table_name = 'fact_order_items'
ORDER BY ordinal_position;



SELECT column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
AND table_name = 'dim_customer_addresses'
ORDER BY ordinal_position;



SELECT column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
AND table_name = 'dim_sellers'
ORDER BY ordinal_position;



SELECT column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
AND table_name = 'dim_products'
ORDER BY ordinal_position;


SELECT
    table_name,
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
  AND table_name IN ('fact_orders', 'fact_order_items')
ORDER BY table_name, ordinal_position;




SELECT
    d.year,
    d.month,
    d.month_name,
    SUM(i.price) AS monthly_revenue,
    SUM(i.freight_value) AS monthly_freight,
    COUNT(DISTINCT i.order_id) AS total_orders
FROM mart.fact_order_items i
JOIN mart.dim_date d
    ON i.purchase_date_key = d.date_key
GROUP BY d.year, d.month, d.month_name
ORDER BY d.year, d.month;




SELECT
    table_schema,
    table_name,
    column_name,
    data_type
FROM information_schema.columns
WHERE
    (table_schema = 'mart' AND table_name IN ('customer_rfm', 'dim_customers'))
    OR
    (table_schema = 'analytics' AND table_name = 'customer_segments')
ORDER BY table_schema, table_name, ordinal_position;





SELECT
    customer_segment,
    COUNT(*) AS customer_count,
    ROUND(
        COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
        2
    ) AS customer_percentage,
    ROUND(AVG(monetary)::numeric, 2) AS average_monetary,
    ROUND(AVG(recency_days)::numeric, 2) AS average_recency
FROM analytics.customer_segments
GROUP BY customer_segment
ORDER BY customer_count DESC;



SELECT
    table_name,
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'mart'
  AND table_name IN ('dim_products', 'fact_order_items')
ORDER BY table_name, ordinal_position;



SELECT
    COUNT(*) AS total_delivered_orders,

    COUNT(*) FILTER (
        WHERE order_delivered_customer_date
              <= order_estimated_delivery_date
    ) AS on_time_orders,

    COUNT(*) FILTER (
        WHERE order_delivered_customer_date
              > order_estimated_delivery_date
    ) AS late_orders,

    ROUND(
        AVG(delivery_hours)::numeric,
        2
    ) AS average_delivery_hours

FROM mart.fact_orders
WHERE order_delivered_customer_date IS NOT NULL
  AND order_estimated_delivery_date IS NOT NULL;