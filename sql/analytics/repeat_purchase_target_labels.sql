SELECT
    indexname,
    indexdef
FROM pg_indexes
WHERE schemaname = 'mart'
  AND tablename = 'fact_orders';

  CREATE INDEX IF NOT EXISTS idx_fact_orders_customer_purchase
ON mart.fact_orders (
    customer_key,
    order_purchase_timestamp
);


SELECT
    indexname,
    indexdef
FROM pg_indexes
WHERE schemaname = 'mart'
  AND tablename = 'fact_orders';


  