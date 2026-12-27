SELECT
    COUNT(DISTINCT StockCode) AS sku_count,
    COUNT(DISTINCT week_start) AS observed_weeks,
    SUM(units) AS total_units,
    SUM(revenue) AS total_revenue
FROM weekly_demand;
