SELECT
    review_rank,
    StockCode,
    description,
    ABC,
    XYZ,
    forecast_units_8w,
    forecast_value_proxy,
    relative_interval_width,
    review_reason
FROM review_queue
WHERE review_candidate = 1
ORDER BY value_priority_rank;
