-- =====================================================
-- NEXUS 2.0
-- MODULE 2: SALES ANALYTICS
-- QUERY 1: OVERALL SALES KPIs
-- =====================================================

WITH order_sales AS (
    SELECT
        order_id,
        customer_key,
        SUM(price) AS product_revenue,
        SUM(freight_value) AS freight_revenue
    FROM mart.fact_order_items
    GROUP BY order_id, customer_key
)

SELECT
    COUNT(*) AS total_orders,
    COUNT(DISTINCT customer_key) AS total_customers,

    ROUND(SUM(product_revenue)::NUMERIC, 2)
        AS total_product_revenue,

    ROUND(SUM(freight_revenue)::NUMERIC, 2)
        AS total_freight,

    ROUND(
        SUM(product_revenue + freight_revenue)::NUMERIC, 2
    ) AS total_sales,

    ROUND(
        AVG(product_revenue + freight_revenue)::NUMERIC, 2
    ) AS average_order_value

FROM order_sales;

-- =====================================================
-- QUERY 2: MONTHLY SALES TRENDS
-- =====================================================

WITH monthly_sales AS (
    SELECT
        DATE_TRUNC('month', d.full_date)::DATE AS sales_month,
        COUNT(DISTINCT f.order_id) AS total_orders,
        SUM(f.price + f.freight_value) AS total_revenue
    FROM mart.fact_order_items f
    JOIN mart.dim_date d
        ON f.purchase_date_key = d.date_key
    GROUP BY 1
),

calendar_months AS (
    SELECT
        GENERATE_SERIES(
            (SELECT MIN(sales_month) FROM monthly_sales),
            (SELECT MAX(sales_month) FROM monthly_sales),
            INTERVAL '1 month'
        )::DATE AS sales_month
),

complete_monthly_sales AS (
    SELECT
        c.sales_month,
        COALESCE(m.total_orders, 0) AS total_orders,
        COALESCE(m.total_revenue, 0) AS total_revenue
    FROM calendar_months c
    LEFT JOIN monthly_sales m
        ON c.sales_month = m.sales_month
),

growth_calculation AS (
    SELECT
        *,
        LAG(total_revenue) OVER (
            ORDER BY sales_month
        ) AS previous_month_revenue
    FROM complete_monthly_sales
)

SELECT
    sales_month,
    total_orders,
    ROUND(total_revenue::NUMERIC, 2) AS total_revenue,
    CASE
        WHEN previous_month_revenue > 0
        THEN ROUND(
            (
                (total_revenue - previous_month_revenue)
                / previous_month_revenue * 100
            )::NUMERIC, 2
        )
        ELSE NULL
    END AS mom_growth_percentage
FROM growth_calculation
ORDER BY sales_month;



-- =====================================================
-- QUERY 3: WEEKLY SALES TRENDS
-- =====================================================

WITH weekly_sales AS (
    SELECT
        DATE_TRUNC('week', d.full_date)::DATE AS sales_week,
        COUNT(DISTINCT f.order_id) AS total_orders,
        SUM(f.price) AS product_revenue,
        SUM(f.freight_value) AS freight_revenue
    FROM mart.fact_order_items f
    JOIN mart.dim_date d
        ON f.purchase_date_key = d.date_key
    GROUP BY 1
),

weekly_summary AS (
    SELECT
        sales_week,
        total_orders,
        product_revenue + freight_revenue AS total_revenue
    FROM weekly_sales
),

weekly_growth AS (
    SELECT
        *,
        LAG(total_revenue) OVER (
            ORDER BY sales_week
        ) AS previous_week_revenue
    FROM weekly_summary
)

SELECT
    sales_week,
    total_orders,
    ROUND(total_revenue::NUMERIC, 2) AS total_revenue,
    CASE
        WHEN previous_week_revenue > 0
        THEN ROUND(
            (
                (total_revenue - previous_week_revenue)
                / previous_week_revenue * 100
            )::NUMERIC, 2
        )
        ELSE NULL
    END AS wow_growth_percentage
FROM weekly_growth
ORDER BY sales_week;




-- =====================================================
-- QUERY 4: PAYMENT METHOD ANALYSIS
-- =====================================================

SELECT
    payment_type,
    COUNT(DISTINCT order_id) AS total_orders,
    COUNT(*) AS payment_transactions,
    ROUND(SUM(payment_value)::NUMERIC, 2) AS total_payment_value,
    ROUND(
        SUM(payment_value)::NUMERIC * 100 /
        SUM(SUM(payment_value)) OVER (), 2
    ) AS payment_percentage,
    ROUND(AVG(payment_value)::NUMERIC, 2) AS avg_payment_value
FROM mart.fact_payments
GROUP BY payment_type
ORDER BY total_payment_value DESC;



-- =====================================================
-- QUERY 5: ORDER STATUS ANALYSIS
-- =====================================================

SELECT
    order_status,
    COUNT(DISTINCT order_id) AS total_orders,
    ROUND(
        COUNT(DISTINCT order_id) * 100.0 /
        SUM(COUNT(DISTINCT order_id)) OVER (), 2
    ) AS order_percentage
FROM mart.fact_orders
GROUP BY order_status
ORDER BY total_orders DESC;



-- =====================================================
-- QUERY 6: QUARTERLY SALES PERFORMANCE
-- =====================================================

WITH order_level_sales AS (
    SELECT
        f.order_id,
        f.purchase_date_key,
        SUM(f.price + f.freight_value) AS order_revenue
    FROM mart.fact_order_items f
    GROUP BY
        f.order_id,
        f.purchase_date_key
),

quarterly_sales AS (
    SELECT
        DATE_TRUNC('quarter', d.full_date)::DATE AS sales_quarter,
        COUNT(DISTINCT o.order_id) AS total_orders,
        SUM(o.order_revenue) AS total_revenue,
        AVG(o.order_revenue) AS average_order_value
    FROM order_level_sales o
    JOIN mart.dim_date d
        ON o.purchase_date_key = d.date_key
    GROUP BY 1
),

quarterly_growth AS (
    SELECT
        *,
        LAG(total_revenue) OVER (
            ORDER BY sales_quarter
        ) AS previous_quarter_revenue
    FROM quarterly_sales
)

SELECT
    sales_quarter,
    total_orders,
    ROUND(total_revenue::NUMERIC, 2) AS total_revenue,
    ROUND(average_order_value::NUMERIC, 2) AS average_order_value,
    CASE
        WHEN previous_quarter_revenue > 0
        THEN ROUND(
            (
                (total_revenue - previous_quarter_revenue)
                / previous_quarter_revenue * 100
            )::NUMERIC, 2
        )
        ELSE NULL
    END AS qoq_growth_percentage
FROM quarterly_growth
ORDER BY sales_quarter;




-- =====================================================
-- QUERY 7: SALES ANALYTICS FINAL VALIDATION
-- =====================================================

SELECT
    COUNT(*) AS total_order_item_records,
    COUNT(DISTINCT order_id) AS unique_orders,
    COUNT(*) FILTER (
        WHERE purchase_date_key IS NULL
    ) AS missing_purchase_dates,
    COUNT(*) FILTER (
        WHERE price IS NULL OR freight_value IS NULL
    ) AS missing_sales_values,
    ROUND(SUM(price)::NUMERIC, 2) AS total_product_revenue,
    ROUND(SUM(freight_value)::NUMERIC, 2) AS total_freight_revenue,
    ROUND(
        SUM(price + freight_value)::NUMERIC, 2
    ) AS total_sales_revenue
FROM mart.fact_order_items;