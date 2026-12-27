SELECT
    StockCode,
    description,
    active_weeks,
    total_units,
    total_revenue,
    cv_units
FROM sku_summary
WHERE active_weeks >= 40
ORDER BY total_revenue DESC
LIMIT 20;
