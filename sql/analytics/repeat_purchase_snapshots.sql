-- ============================================================
-- NEXUS 2.0
-- REPEAT PURCHASE PREDICTION
-- STEP 6: SNAPSHOT DATE GENERATION
-- ============================================================

WITH snapshot_dates AS (
    SELECT
        generate_series(
            DATE '2017-03-03',
            DATE '2018-07-19',
            INTERVAL '1 month'
        )::date AS snapshot_date
)
SELECT
    snapshot_date,
    snapshot_date - INTERVAL '180 days' AS observation_start,
    snapshot_date - INTERVAL '1 day' AS observation_end,
    snapshot_date + INTERVAL '90 days' AS prediction_end
FROM snapshot_dates
ORDER BY snapshot_date;
