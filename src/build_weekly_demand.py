from pathlib import Path
import pandas as pd

INPUT = Path("data/processed/demand_ready.csv.gz")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["week_start"] = (
    df["InvoiceDate"]
    - pd.to_timedelta(df["InvoiceDate"].dt.weekday, unit="D")
).dt.normalize()

def first_non_null(series):
    values = series.dropna().astype(str)
    return values.iloc[0] if len(values) else ""

weekly = (
    df.groupby(["StockCode", "week_start"], dropna=False)
      .agg(
          Description=("Description", first_non_null),
          units=("Quantity", "sum"),
          revenue=("Revenue", "sum"),
          invoices=("InvoiceNo", "nunique"),
          customers=("CustomerID", "nunique")
      )
      .reset_index()
)

weekly["week_start"] = pd.to_datetime(weekly["week_start"])

complete_start = pd.Timestamp("2009-12-07")
complete_end = pd.Timestamp("2011-11-28")
holdout_start = pd.Timestamp("2011-10-10")

weekly = weekly[
    (weekly["week_start"] >= complete_start)
    & (weekly["week_start"] <= complete_end)
].copy()

history = weekly[weekly["week_start"] < holdout_start].copy()

sku_summary = (
    history.groupby("StockCode", dropna=False)
    .agg(
        description=("Description", "first"),
        active_weeks=("week_start", "nunique"),
        total_units=("units", "sum"),
        total_revenue=("revenue", "sum"),
        mean_weekly_units=("units", "mean"),
        std_weekly_units=("units", "std")
    )
    .reset_index()
)

sku_summary["cv_units"] = (
    sku_summary["std_weekly_units"]
    / sku_summary["mean_weekly_units"].replace(0, pd.NA)
)

eligible = (
    sku_summary[sku_summary["active_weeks"] >= 40]
    .sort_values(["total_revenue", "total_units"], ascending=False)
    .head(30)
    .copy()
)

weekly.to_csv(OUT / "weekly_demand_all.csv.gz", index=False, compression="gzip")
sku_summary.to_csv(OUT / "sku_summary_pre_holdout.csv", index=False)
eligible.to_csv(OUT / "eligible_skus_top30.csv", index=False)

print("Weekly key duplicates:",
      int(weekly.duplicated(["StockCode", "week_start"]).sum()))
print("Complete weeks:", weekly["week_start"].nunique())
print("All weekly rows:", f"{len(weekly):,}")
print("SKU summary rows:", f"{len(sku_summary):,}")
print("Eligible SKU count:", len(eligible))
print(eligible[[
    "StockCode", "description", "active_weeks",
    "total_units", "total_revenue", "cv_units"
]].head(30).to_string(index=False))
