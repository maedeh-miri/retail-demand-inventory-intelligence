from pathlib import Path
import pandas as pd

path = Path("data/raw/online_retail_II.xlsx")
xls = pd.ExcelFile(path)
df = pd.concat(
    [pd.read_excel(path, sheet_name=s) for s in xls.sheet_names],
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
df["Revenue"] = df["Quantity"] * df["UnitPrice"]
df["is_cancelled"] = df["InvoiceNoText"].str.upper().str.startswith("C", na=False)
df["is_negative_qty"] = df["Quantity"] < 0

exact_dup = df.duplicated(keep=False)
print("Exact duplicate rows:", int(exact_dup.sum()))
print("Exact duplicate quantity:", float(df.loc[exact_dup, "Quantity"].sum()))
print("Exact duplicate revenue:", float(df.loc[exact_dup, "Revenue"].sum()))
print("Exact duplicate invoices:", int(df.loc[exact_dup, "InvoiceNo"].nunique()))

print()
print("Non-cancelled negative quantity examples:")
print(
    df.loc[(~df["is_cancelled"]) & df["is_negative_qty"],
           ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice"]]
    .head(20).to_string(index=False)
)

print()
print("Special or non-standard StockCodes:")
code_counts = df["StockCode"].astype("string").value_counts()
special = code_counts[~code_counts.index.str.match(r"^[0-9]+[A-Za-z]?$", na=False)]
print(special.head(40).to_string())

print()
print("Negative-price rows by StockCode:")
print(
    df.loc[df["UnitPrice"] < 0]
      .groupby(["StockCode", "Description"], dropna=False)
      .agg(rows=("StockCode", "size"), quantity=("Quantity", "sum"), revenue=("Revenue", "sum"))
      .sort_values("rows", ascending=False)
      .to_string()
)

print()
print("Zero-price rows by StockCode:")
print(
    df.loc[df["UnitPrice"] == 0]
      .groupby(["StockCode", "Description"], dropna=False)
      .agg(rows=("StockCode", "size"), quantity=("Quantity", "sum"))
      .sort_values("rows", ascending=False)
      .head(40)
      .to_string()
)
