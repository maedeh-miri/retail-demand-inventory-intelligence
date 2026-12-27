SELECT
    origin,
    model,
    evaluated_rows,
    MAE,
    WAPE,
    sMAPE
FROM rolling_metrics

UNION ALL

SELECT
    origin,
    model,
    evaluated_rows,
    MAE,
    WAPE,
    sMAPE
FROM ml_rolling_metrics

ORDER BY origin, WAPE;
