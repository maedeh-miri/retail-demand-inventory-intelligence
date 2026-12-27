from pathlib import Path
import pandas as pd
import numpy as np

WEEKLY = Path("data/processed/weekly_demand_all.csv.gz")
ELIGIBLE = Path("data/processed/eligible_skus_top30.csv")
OUT = Path("data/processed")

weekly = pd.read_csv(WEEKLY)
eligible = pd.read_csv(ELIGIBLE)

weekly["week_start"] = pd.to_datetime(weekly["week_start"])
complete_start = pd.Timestamp("2009-12-07")
complete_end = pd.Timestamp("2011-11-28")
holdout_start = pd.Timestamp("2011-10-10")

all_weeks = pd.date_range(complete_start, complete_end, freq="7D")
observed_weeks = pd.DatetimeIndex(weekly["week_start"].unique()).sort_values()
global_gaps = all_weeks.difference(observed_weeks)

sku_codes = eligible["StockCode"].astype("string").tolist()
grid = pd.MultiIndex.from_product(
    [sku_codes, all_weeks],
    names=["StockCode", "week_start"]
).to_frame(index=False)

panel = grid.merge(
    weekly[
        ["StockCode", "week_start", "Description",
         "units", "revenue", "invoices", "customers"]
    ],
    on=["StockCode", "week_start"],
    how="left"
)

panel = panel.merge(
    eligible[["StockCode", "description", "cv_units", "total_revenue"]],
    on="StockCode",
    how="left"
)

panel["is_global_gap"] = panel["week_start"].isin(global_gaps)
panel["is_holdout"] = panel["week_start"] >= holdout_start

for col in ["units", "revenue", "invoices", "customers"]:
    panel.loc[~panel["is_global_gap"], col] = (
        panel.loc[~panel["is_global_gap"], col].fillna(0)
    )

panel.loc[
    panel["is_global_gap"],
    ["units", "revenue", "invoices", "customers"]
] = np.nan

panel.to_csv(
    OUT / "forecast_panel_top30.csv.gz",
    index=False,
    compression="gzip"
)

print("Panel rows:", f"{len(panel):,}")
print("SKU count:", panel["StockCode"].nunique())
print("Calendar weeks:", len(all_weeks))
print("Observed weeks:", len(observed_weeks))
print("Global gap weeks:", len(global_gaps))
print("Global gaps:", global_gaps.to_list())
print("Holdout weeks:", panel.loc[panel["is_holdout"], "week_start"].nunique())
print("Holdout has global gap:", bool(
    panel.loc[panel["is_holdout"], "is_global_gap"].any()
))
print()
print(panel.head(12).to_string(index=False))
