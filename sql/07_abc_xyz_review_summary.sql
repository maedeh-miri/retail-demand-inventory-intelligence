SELECT
    ABC,
    XYZ,
    COUNT(*) AS sku_count,
    SUM(forecast_value_proxy) AS forecast_value_proxy,
    AVG(relative_interval_width) AS avg_relative_interval_width
FROM review_queue
WHERE review_candidate = 1
GROUP BY ABC, XYZ
ORDER BY ABC, XYZ;
