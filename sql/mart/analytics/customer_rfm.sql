
/* ============================================================
   PROJECT       : NEXUS 2.0
   MODULE        : Customer RFM Analytics
   LAYER         : MART / ANALYTICS
   FILE          : customer_rfm.sql
   VERSION       : 1.0

   OBJECTIVE:
   Calculate customer-level Recency, Frequency and Monetary
   metrics for customer intelligence and segmentation.

   SOURCE TABLES:
   - mart.fact_order_items
   - mart.dim_date

   TARGET TABLE:
   - mart.customer_rfm

   BUSINESS DEFINITIONS:
   Recency   : Days since last purchase
   Frequency : Number of distinct orders
   Monetary  : Total product revenue (freight excluded)

   REFERENCE DATE:
   Maximum available date in mart.dim_date.

   STATUS: Initial implementation and validation
   ============================================================ */


/* ============================================================
   SECTION 1: CREATE CUSTOMER RFM TABLE
   ============================================================ */

CREATE TABLE mart.customer_rfm AS
WITH customer_metrics AS (
    SELECT
        customer_key,
        MAX(purchase_date_key) AS last_purchase_date_key,
        COUNT(DISTINCT order_id) AS frequency,
        SUM(price) AS monetary
    FROM mart.fact_order_items
    WHERE customer_key IS NOT NULL
    GROUP BY customer_key
),
reference_date AS (
    SELECT MAX(full_date) AS max_date
    FROM mart.dim_date
)
SELECT
    cm.customer_key,
    cm.last_purchase_date_key,
    (rd.max_date - dd.full_date) AS recency_days,
    cm.frequency,
    ROUND(cm.monetary, 2) AS monetary
FROM customer_metrics cm
JOIN mart.dim_date dd
    ON cm.last_purchase_date_key = dd.date_key
CROSS JOIN reference_date rd;


/* ============================================================
   SECTION 2: CUSTOMER COUNT VALIDATION
   ============================================================ */

SELECT COUNT(*) AS total_customers
FROM mart.customer_rfm;


/* ============================================================
   SECTION 3: RFM METRICS VALIDATION
   ============================================================ */

SELECT
    MIN(recency_days) AS min_recency,
    MAX(recency_days) AS max_recency,
    ROUND(AVG(recency_days), 2) AS avg_recency,
    MIN(frequency) AS min_frequency,
    MAX(frequency) AS max_frequency,
    ROUND(AVG(frequency), 2) AS avg_frequency,
    ROUND(AVG(monetary), 2) AS avg_monetary
FROM mart.customer_rfm;


/* ============================================================
   SECTION 4: MONETARY VALIDATION
   ============================================================ */

SELECT
    MIN(monetary) AS min_monetary,
    MAX(monetary) AS max_monetary,
    ROUND(AVG(monetary), 2) AS avg_monetary,
    COUNT(*) FILTER (
        WHERE monetary <= 0
    ) AS non_positive_customers
FROM mart.customer_rfm;
