from pathlib import Path
import pandas as pd

demand_path = Path("data/processed/demand_ready.csv.gz")
returns_path = Path("data/processed/returns_adjustments.csv.gz")

demand = pd.read_csv(demand_path)
returns = pd.read_csv(returns_path)

checks = {
    "demand_has_no_cancelled": int(demand["is_cancelled"].sum()) == 0,
    "demand_has_no_negative_qty": int((demand["Quantity"] < 0).sum()) == 0,
    "demand_has_positive_price": int((demand["UnitPrice"] <= 0).sum()) == 0,
    "demand_has_no_non_merch": int(demand["is_non_merchandise"].sum()) == 0,
    "returns_are_adjustments": bool(
        (returns["is_return_or_adjustment"]).all()
    ),
    "demand_has_no_exact_duplicates": int(demand.duplicated().sum()) == 0,
}

print("Cleaning validation:")
for name, passed in checks.items():
    print(f"{name}: {'PASSED' if passed else 'FAILED'}")

if not all(checks.values()):
    raise SystemExit("Cleaning validation failed")

print()
print("Demand rows:", f"{len(demand):,}")
print("Demand units:", f"{demand['Quantity'].sum():,.0f}")
print("Demand revenue:", f"{demand['Revenue'].sum():,.2f}")
print("Return/adjustment rows:", f"{len(returns):,}")
print("Unique demand SKUs:", f"{demand['StockCode'].nunique():,}")
print("Unique demand invoices:", f"{demand['InvoiceNo'].nunique():,}")
