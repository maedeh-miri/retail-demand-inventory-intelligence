from pathlib import Path
import pandas as pd

path = Path("data/raw/online_retail_II.xlsx")

xls = pd.ExcelFile(path)
print("Sheets:", xls.sheet_names)

frames = []
for sheet in xls.sheet_names:
    part = pd.read_excel(path, sheet_name=sheet)
    print(f"{sheet}: rows={len(part):,}, columns={len(part.columns)}")
    frames.append(part)

df = pd.concat(frames, ignore_index=True)
df.columns = [str(c).strip() for c in df.columns]

df = df.rename(columns={
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID"
})

print()
print("Columns after standardization:")
print(list(df.columns))

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["InvoiceNoText"] = df["InvoiceNo"].astype("string").str.strip()

print()
print("Overall shape:", df.shape)
print("Date min:", df["InvoiceDate"].min())
print("Date max:", df["InvoiceDate"].max())
print("Duplicate rows:", int(df.duplicated().sum()))

print()
print("Missing values:")
print(df.isna().sum().to_string())

print()
print("Distinct counts:")
for col in ["InvoiceNo", "StockCode", "CustomerID", "Country"]:
    print(f"{col}: {df[col].nunique(dropna=True):,}")

cancelled = df["InvoiceNoText"].str.upper().str.startswith("C", na=False)

print()
print("Cancelled invoice lines:", int(cancelled.sum()))
print("Negative quantity lines:", int((df["Quantity"] < 0).sum()))
print("Zero quantity lines:", int((df["Quantity"] == 0).sum()))
print("Negative price lines:", int((df["UnitPrice"] < 0).sum()))
print("Zero price lines:", int((df["UnitPrice"] == 0).sum()))

print()
print("Top countries by line count:")
print(df["Country"].value_counts().head(10).to_string())

print()
print("Top products by line count:")
print(df["StockCode"].value_counts().head(10).to_string())
