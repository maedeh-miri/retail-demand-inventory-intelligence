from pathlib import Path
import json
import pandas as pd

RAW = Path("data/raw/online_retail_II.xlsx")
OUT = Path("data/processed")
REPORTS = Path("reports/output")
OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

xls = pd.ExcelFile(RAW)
df = pd.concat(
    [pd.read_excel(RAW, sheet_name=s) for s in xls.sheet_names],
    ignore_index=True
)
df.columns = [str(c).strip() for c in df.columns]
df = df.rename(columns={
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID"
})

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["InvoiceNoText"] = df["InvoiceNo"].astype("string").str.strip()
df["StockCodeText"] = df["StockCode"].astype("string").str.strip().str.upper()
df["Revenue"] = df["Quantity"] * df["UnitPrice"]

df["is_cancelled"] = df["InvoiceNoText"].str.startswith("C", na=False)
df["is_negative_qty"] = df["Quantity"] < 0
df["is_zero_or_negative_price"] = df["UnitPrice"] <= 0

exact_duplicate_rows = int(df.duplicated().sum())
exact_duplicate_group_rows = int(df.duplicated(keep=False).sum())

df = df.drop_duplicates(keep="first").reset_index(drop=True)

non_merch_codes = {
    "POST", "DOT", "M", "D", "S", "BANK CHARGES",
    "ADJUST", "ADJUST2", "AMAZONFEE", "CRUK",
    "TEST001", "TEST002", "PADS", "B", "C2"
}
non_merch_prefixes = ("GIFT_", "DCGS", "SP1002")

df["is_non_merchandise"] = (
    df["StockCodeText"].isin(non_merch_codes)
    | df["StockCodeText"].str.startswith(non_merch_prefixes, na=False)
)

df["is_return_or_adjustment"] = (
    df["is_cancelled"] | df["is_negative_qty"]
)

df["is_demand_ready"] = (
    (~df["is_cancelled"])
    & (~df["is_negative_qty"])
    & (~df["is_zero_or_negative_price"])
    & (~df["is_non_merchandise"])
)

demand = df.loc[df["is_demand_ready"]].copy()
returns = df.loc[df["is_return_or_adjustment"]].copy()

summary = {
    "raw_rows_before_deduplication": int(len(df) + exact_duplicate_rows),
    "rows_after_exact_deduplication": int(len(df)),
    "exact_duplicate_rows_removed": exact_duplicate_rows,
    "exact_duplicate_group_rows_before_deduplication": exact_duplicate_group_rows,
    "demand_ready_rows": int(len(demand)),
    "returns_adjustment_rows": int(len(returns)),
    "non_merchandise_rows": int(df["is_non_merchandise"].sum()),
    "cancelled_rows": int(df["is_cancelled"].sum()),
    "negative_quantity_rows": int(df["is_negative_qty"].sum()),
    "zero_or_negative_price_rows": int(df["is_zero_or_negative_price"].sum()),
    "missing_customer_id_rows": int(df["CustomerID"].isna().sum()),
    "date_min": str(df["InvoiceDate"].min()),
    "date_max": str(df["InvoiceDate"].max()),
    "demand_revenue": float(demand["Revenue"].sum()),
    "demand_units": float(demand["Quantity"].sum())
}

demand.to_csv(OUT / "demand_ready.csv.gz", index=False, compression="gzip")
returns.to_csv(OUT / "returns_adjustments.csv.gz", index=False, compression="gzip")

with open(REPORTS / "cleaning_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
