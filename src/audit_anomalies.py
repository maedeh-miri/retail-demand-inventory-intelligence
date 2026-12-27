from pathlib import Path
import pandas as pd

path = Path("data/raw/online_retail_II.xlsx")
xls = pd.ExcelFile(path)
frames = [pd.read_excel(path, sheet_name=s) for s in xls.sheet_names]
df = pd.concat(frames, ignore_index=True)
df.columns = [str(c).strip() for c in df.columns]
df = df.rename(columns={
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID"
})

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["InvoiceNoText"] = df["InvoiceNo"].astype("string").str.strip()
df["is_cancelled"] = df["InvoiceNoText"].str.upper().str.startswith("C", na=False)
df["is_negative_qty"] = df["Quantity"] < 0
df["is_zero_price"] = df["UnitPrice"] == 0

print("Cancellation x quantity sign:")
print(pd.crosstab(df["is_cancelled"], df["is_negative_qty"]).to_string())

print()
print("Exact duplicate rows:", int(df.duplicated().sum()))
print("Duplicate groups by invoice/product/date:", int(
    df.duplicated(subset=["InvoiceNo", "StockCode", "InvoiceDate"], keep=False).sum()
))

print()
print("Negative-price rows:")
print(df.loc[df["UnitPrice"] < 0,
            ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"]]
      .to_string(index=False))

print()
print("Zero-price examples:")
print(df.loc[df["is_zero_price"],
            ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate"]]
      .head(15).to_string(index=False))

print()
print("Missing CustomerID by country, top 10:")
missing_customer = (
    df.assign(missing_customer=df["CustomerID"].isna())
      .groupby("Country")["missing_customer"]
      .agg(["sum", "count"])
      .assign(rate=lambda x: 100 * x["sum"] / x["count"])
      .sort_values("sum", ascending=False)
      .head(10)
)
print(missing_customer.to_string())

df["week_start"] = (
    df["InvoiceDate"].dt.to_period("W-SUN").dt.start_time
)
observed_weeks = pd.DatetimeIndex(df["week_start"].dropna().unique()).sort_values()
expected_weeks = pd.date_range(
    observed_weeks.min(), observed_weeks.max(), freq="7D"
)
missing_weeks = expected_weeks.difference(observed_weeks)

print()
print("Observed weeks:", len(observed_weeks))
print("Expected calendar weeks:", len(expected_weeks))
print("Missing weeks:", len(missing_weeks))
if len(missing_weeks):
    print(missing_weeks[:20].to_list())
