SELECT
    week_start,
    SUM(units) AS total_units,
    SUM(revenue) AS total_revenue,
    COUNT(DISTINCT StockCode) AS active_skus
FROM weekly_demand
GROUP BY week_start
ORDER BY week_start;
