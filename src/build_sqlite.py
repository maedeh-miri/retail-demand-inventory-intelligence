from pathlib import Path
import sqlite3
import pandas as pd

OUT = Path("data/processed")
DB = OUT / "retail_demand_analytics.db"

tables = {
    "weekly_demand": OUT / "weekly_demand_all.csv.gz",
    "sku_summary": OUT / "sku_summary_pre_holdout.csv",
    "forecast_panel": OUT / "forecast_panel_top30.csv.gz",
    "review_queue": OUT / "replenishment_review_queue_final.csv",
    "interval_diagnostics": OUT / "interval_diagnostics.csv",
    "rolling_metrics": OUT / "rolling_origin_recent8_metrics.csv",
    "ml_rolling_metrics": OUT / "rolling_origin_ml_metrics.csv"
}

with sqlite3.connect(DB) as conn:
    for table, path in tables.items():
        df = pd.read_csv(path)

        if "Description" in df.columns and "description" in df.columns:
            df = df.rename(columns={"description": "sku_description"})

        df.to_sql(table, conn, if_exists="replace", index=False)
        print(table, len(df))

print("SQLite database:", DB)
