
-- ============================================================
-- NEXUS 2.0
-- MODULE 3: PRODUCT ANALYTICS
-- QUERY 1: CATEGORY-WISE REVENUE ANALYSIS
-- ============================================================

SELECT
    COALESCE(
        p.category_english,
        'Unknown / Untranslated'
    ) AS product_category,

    COUNT(DISTINCT f.order_id) AS total_orders,

    COUNT(DISTINCT f.product_key) AS unique_products,

    COUNT(*) AS total_order_items,

    ROUND(
        SUM(f.price)::NUMERIC, 2
    ) AS product_revenue,

    ROUND(
        SUM(f.freight_value)::NUMERIC, 2
    ) AS freight_revenue,

    ROUND(
        SUM(f.price + f.freight_value)::NUMERIC, 2
    ) AS total_revenue,

    ROUND(
        SUM(f.price)::NUMERIC * 100 /
        NULLIF(
            SUM(SUM(f.price)) OVER (), 0
        ), 2
    ) AS revenue_contribution_percentage

FROM mart.fact_order_items f

LEFT JOIN mart.dim_products p
    ON f.product_key = p.product_key

GROUP BY
    COALESCE(
        p.category_english,
        'Unknown / Untranslated'
    )

ORDER BY
    total_revenue DESC;





-- ============================================================
-- NEXUS 2.0
-- MODULE 3: PRODUCT ANALYTICS
-- QUERY 2: TOP 10 PRODUCTS BY REVENUE
-- ============================================================

SELECT
    f.product_key,

    COUNT(DISTINCT f.order_id) AS total_orders,

    COUNT(*) AS total_items_sold,

    ROUND(
        SUM(f.price)::NUMERIC, 2
    ) AS product_revenue,

    ROUND(
        SUM(f.freight_value)::NUMERIC, 2
    ) AS freight_revenue,

    ROUND(
        SUM(f.price + f.freight_value)::NUMERIC, 2
    ) AS total_revenue

FROM mart.fact_order_items f

GROUP BY
    f.product_key

ORDER BY
    product_revenue DESC

LIMIT 10;





-- ============================================================
-- NEXUS 2.0
-- MODULE 3: PRODUCT ANALYTICS
-- QUERY 3: BOTTOM 10 PRODUCTS BY REVENUE
-- ============================================================

SELECT
    f.product_key,

    COUNT(DISTINCT f.order_id) AS total_orders,

    COUNT(*) AS total_items_sold,

    ROUND(
        SUM(f.price)::NUMERIC, 2
    ) AS product_revenue,

    ROUND(
        SUM(f.freight_value)::NUMERIC, 2
    ) AS freight_revenue,

    ROUND(
        SUM(f.price + f.freight_value)::NUMERIC, 2
    ) AS total_revenue

FROM mart.fact_order_items f

GROUP BY
    f.product_key

ORDER BY
    product_revenue ASC,
    total_items_sold ASC

LIMIT 10;




-- ============================================================
-- NEXUS 2.0
-- MODULE 3: PRODUCT ANALYTICS
-- QUERY 4: CATEGORY-WISE ORDER VOLUME
-- ============================================================

SELECT
    COALESCE(
        p.category_english,
        'Unknown / Untranslated'
    ) AS product_category,

    COUNT(*) AS total_items_sold,

    COUNT(DISTINCT f.order_id) AS total_orders,

    COUNT(DISTINCT f.product_key) AS unique_products,

    COUNT(DISTINCT f.customer_key) AS unique_customers,

    ROUND(
        SUM(f.price)::NUMERIC, 2
    ) AS product_revenue,

    ROUND(
        AVG(f.price)::NUMERIC, 2
    ) AS average_item_price

FROM mart.fact_order_items f

LEFT JOIN mart.dim_products p
    ON f.product_key = p.product_key

GROUP BY
    COALESCE(
        p.category_english,
        'Unknown / Untranslated'
    )

ORDER BY
    total_items_sold DESC;



-- ============================================================
-- NEXUS 2.0
-- MODULE 3: PRODUCT ANALYTICS
-- QUERY 5: PRODUCT REVENUE CONTRIBUTION
-- ============================================================

WITH category_revenue AS (
    SELECT
        COALESCE(
            p.category_english,
            'Unknown / Untranslated'
        ) AS product_category,

        SUM(f.price) AS product_revenue,

        COUNT(*) AS total_items_sold,

        COUNT(DISTINCT f.order_id) AS total_orders

    FROM mart.fact_order_items f

    LEFT JOIN mart.dim_products p
        ON f.product_key = p.product_key

    GROUP BY 1
)

SELECT
    product_category,

    total_items_sold,

    total_orders,

    ROUND(
        product_revenue::NUMERIC, 2
    ) AS product_revenue,

    ROUND(
        product_revenue * 100.0 /
        NULLIF(SUM(product_revenue) OVER (), 0),
        2
    ) AS revenue_contribution_percentage,

    DENSE_RANK() OVER (
        ORDER BY product_revenue DESC
    ) AS revenue_rank

FROM category_revenue

ORDER BY product_revenue DESC;




-- ============================================================
-- NEXUS 2.0
-- MODULE 3: PRODUCT ANALYTICS
-- QUERY 6: CATEGORY PERFORMANCE RANKING
-- ============================================================

WITH category_performance AS (
    SELECT
        COALESCE(
            p.category_english,
            'Unknown / Untranslated'
        ) AS product_category,

        COUNT(*) AS total_items_sold,

        COUNT(DISTINCT f.order_id) AS total_orders,

        COUNT(DISTINCT f.product_key) AS unique_products,

        COUNT(DISTINCT f.customer_key) AS unique_customers,

        SUM(f.price) AS product_revenue,

        SUM(f.freight_value) AS freight_revenue

    FROM mart.fact_order_items f

    LEFT JOIN mart.dim_products p
        ON f.product_key = p.product_key

    GROUP BY 1
)

SELECT
    product_category,

    total_items_sold,

    total_orders,

    unique_products,

    unique_customers,

    ROUND(product_revenue::NUMERIC, 2)
        AS product_revenue,

    ROUND(freight_revenue::NUMERIC, 2)
        AS freight_revenue,

    ROUND(
        (product_revenue + freight_revenue)::NUMERIC, 2
    ) AS total_revenue,

    DENSE_RANK() OVER (
        ORDER BY product_revenue DESC
    ) AS revenue_rank,

    DENSE_RANK() OVER (
        ORDER BY total_items_sold DESC
    ) AS demand_rank

FROM category_performance

ORDER BY revenue_rank;





-- ============================================================
-- NEXUS 2.0
-- MODULE 3: PRODUCT ANALYTICS
-- QUERY 7: PRODUCT ANALYTICS FINAL VALIDATION
-- ============================================================

SELECT
    COUNT(*) AS total_order_item_records,

    COUNT(DISTINCT order_id) AS unique_orders,

    COUNT(DISTINCT product_key) AS unique_products,

    COUNT(DISTINCT customer_key) AS unique_customers,

    COUNT(*) FILTER (
        WHERE product_key IS NULL
    ) AS missing_product_keys,

    COUNT(*) FILTER (
        WHERE price IS NULL
    ) AS missing_product_prices,

    COUNT(*) FILTER (
        WHERE freight_value IS NULL
    ) AS missing_freight_values,

    ROUND(
        SUM(price)::NUMERIC, 2
    ) AS total_product_revenue,

    ROUND(
        SUM(freight_value)::NUMERIC, 2
    ) AS total_freight_revenue,

    ROUND(
        SUM(price + freight_value)::NUMERIC, 2
    ) AS total_revenue

FROM mart.fact_order_items;
