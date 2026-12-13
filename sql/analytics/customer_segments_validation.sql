-- =====================================================
-- NEXUS 2.0
-- CUSTOMER SEGMENTATION VALIDATION
-- =====================================================

-- 1. Total and unique customers
SELECT
    COUNT(*) AS total_customers,
    COUNT(DISTINCT customer_key) AS unique_customers
FROM analytics.customer_segments;

-- 2. Segment-wise customer distribution
SELECT
    customer_segment,
    COUNT(*) AS customers,
    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (), 2
    ) AS customer_percentage
FROM analytics.customer_segments
GROUP BY customer_segment
ORDER BY customers DESC;

-- 3. Segment-wise RFM profile
-- 3. Segment-wise RFM profile
SELECT
    customer_segment,
    ROUND(AVG(recency_days), 2) AS avg_recency,
    ROUND(AVG(frequency), 2) AS avg_frequency,
    ROUND(AVG(monetary)::NUMERIC, 2) AS avg_monetary,
    ROUND(SUM(monetary)::NUMERIC, 2) AS total_revenue
FROM analytics.customer_segments
GROUP BY customer_segment
ORDER BY total_revenue DESC;

-- 4. Missing values validation
SELECT
    COUNT(*) FILTER (WHERE customer_segment IS NULL) AS missing_segments,
    COUNT(*) FILTER (WHERE customer_key IS NULL) AS missing_customer_keys
FROM analytics.customer_segments;




SELECT
    COUNT(*) FILTER (WHERE customer_segment IS NULL) AS missing_segments,
    COUNT(*) FILTER (WHERE customer_key IS NULL) AS missing_customer_keys
FROM analytics.customer_segments;