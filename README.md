# Retail Demand Forecasting & Replenishment Review

An end-to-end retail analytics project that combines demand forecasting, temporal backtesting, uncertainty estimation, ABC–XYZ product segmentation, and a business-oriented replenishment review queue.

The project is designed to answer:

> Which high-value products should a planner review first, and why?

## Why this project

The goal is not to force a complex model onto the data. The workflow compares simple and machine-learning challengers using leakage-safe rolling-origin evaluation, then selects the most reliable forecasting approach.

## Data

Source: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii)

The dataset contains 1,067,371 transaction lines from a UK-based online retailer between December 2009 and December 2011. Available fields include invoice, product, quantity, date, unit price, customer, and country.

The dataset is licensed under CC BY 4.0. The raw workbook is not committed to this repository. The source URL, attribution, and download instructions are included here instead.

## Verified data audit

- Raw transaction lines: 1,067,371
- Exact duplicate rows removed: 34,335
- Demand-ready transaction lines: 1,003,214
- Returns and adjustments retained separately: 22,497
- Non-merchandise rows identified: 5,978
- Rows with zero or negative unit price: 6,019
- Missing CustomerID rows: 235,151
- Demand-ready units: 11,187,774
- Demand-ready revenue: GBP 19,642,692.15
- Complete calendar weeks modeled: 104
- Observed weeks: 102
- Global data gaps: 28 December 2009 and 27 December 2010

The two global gaps are preserved as missing weeks rather than being replaced with zero sales.

## Cleaning policy

The raw workbook is preserved locally for reproducibility but excluded from Git.

For demand forecasting:

- Exact duplicate rows are removed and counted.
- Cancelled invoices and negative quantities are kept in a separate returns/adjustments table.
- Zero-price and negative-price rows are excluded from commercial revenue forecasting.
- Non-merchandise codes such as postage, manual adjustments, bank charges, and test records are excluded from SKU demand.
- Missing CustomerID does not remove a valid product transaction from demand forecasting.
- Missing global weeks are not zero-filled or interpolated.

The cleaning decisions are implemented in src/clean_data.py and validated by src/validate_cleaning.py.

## Forecasting design

The model panel contains the top 30 eligible SKUs selected using pre-holdout history only.

- Forecast frequency: weekly
- Forecast horizon: 8 weeks
- Final holdout: 10 October 2011 onward
- Validation design: rolling-origin temporal evaluation
- Metrics: MAE, WAPE, and sMAPE

### Model comparison

Average rolling-origin performance:

| Model | MAE | WAPE |
|---|---:|---:|
| Recent 8-week rolling mean | 193.00 | 53.59% |
| Random Forest recursive challenger | 212.00 | 59.68% |
| HistGradientBoosting recursive challenger | 212.71 | 59.82% |

The recent 8-week rolling mean was selected as the champion because it was more stable across rolling origins. The machine-learning models remain documented as challengers rather than being selected only because they are more complex.

## Uncertainty and review queue

A global q95 absolute-error interval was calibrated on earlier rolling origins and evaluated on the final holdout.

- Final interval coverage: 91.25%
- Review candidates: 30
- ABC segmentation: revenue contribution
- XYZ segmentation: historical demand variability
- Review priorities:
  - Value priority: high forecast value
  - Uncertainty priority: high relative interval width

The output is a replenishment review queue, not a claim of observed stockouts.

## Important limitation

The dataset does not contain on-hand inventory, supplier lead times, or observed stockout events. Therefore, the project does not claim to predict actual stockouts or prescribe guaranteed order quantities.

Replenishment outputs are decision-support scenarios based on forecasted demand, historical product value, and explicitly documented assumptions.

## Repository structure

- src/ — data audit, cleaning, panel construction, forecasting, validation, and queue scripts
- sql/ — reproducible business queries
- data/processed/ — generated local outputs, ignored by Git
- reports/output/ — generated local reports, ignored by Git
- requirements.txt — Python dependencies

## Power BI dashboard

The committed dashboard contains two pages:

- **Demand Overview** — total demand units, demand revenue, weekly demand trend, and top products by revenue.
- **Forecast & Replenishment Review** — planner review queue ranked by value and uncertainty, plus rolling-origin model comparison.

Open `dashboard/Retail_Demand_Forecasting_Replenishment_Review.pbip` in Power BI Desktop. The repository also includes the semantic model, PDF export, background asset, and page screenshots.
## Dashboard preview

### Demand Overview

![Demand Overview](dashboard/market_overview.png)

### Forecast & Replenishment Review

![Forecast & Replenishment Review](dashboard/forecast_review_queue.png)
## Reproducibility

1. Download the official UCI Online Retail II ZIP file.
2. Extract online_retail_II.xlsx into data/raw/.
3. Install dependencies from requirements.txt.
4. Run the scripts in src/ in this order:

   audit_data.py
   audit_anomalies.py
   clean_data.py
   validate_cleaning.py
   build_weekly_demand.py
   build_forecast_panel.py
   evaluate_baselines.py
   evaluate_ml_recursive.py
   evaluate_rolling_origins.py
   evaluate_rolling_baseline.py
   evaluate_intervals.py
   build_replenishment_queue_q95.py
   finalize_review_queue.py

Generated databases, compressed outputs, raw datasets, and temporary files remain ignored. Source code, SQL, documentation, validation results, and dashboard assets are intended to be committed.

## Tools

Python, pandas, NumPy, scikit-learn, SQL/SQLite, Excel-compatible source data, and Power BI for the final decision dashboard.

## Status

The data audit, cleaning pipeline, temporal evaluation, model comparison, uncertainty diagnostics, and replenishment review queue are complete. The Power BI decision dashboard is included in dashboard/ with a committed PBIP report, semantic model, PDF export, and page screenshots.
