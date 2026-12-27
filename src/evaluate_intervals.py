from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("data/processed")
forecasts = pd.read_csv(OUT / "rolling_origin_recent8_forecasts.csv")

forecasts["origin"] = pd.to_datetime(forecasts["origin"])
forecasts["week_start"] = pd.to_datetime(forecasts["week_start"])
forecasts["StockCode"] = forecasts["StockCode"].astype(str)

final_origin = pd.Timestamp("2011-10-10")
calibration = forecasts[forecasts["origin"] < final_origin].copy()
final_test = forecasts[forecasts["origin"] == final_origin].copy()

calibration["abs_error"] = (
    calibration["prediction"] - calibration["actual"]
).abs()

global_q90 = calibration["abs_error"].quantile(0.90)
global_q95 = calibration["abs_error"].quantile(0.95)

final_test["lower_global_q90"] = np.maximum(
    final_test["prediction"] - global_q90, 0
)
final_test["upper_global_q90"] = final_test["prediction"] + global_q90
final_test["covered_global_q90"] = (
    (final_test["actual"] >= final_test["lower_global_q90"])
    & (final_test["actual"] <= final_test["upper_global_q90"])
)

final_test["lower_global_q95"] = np.maximum(
    final_test["prediction"] - global_q95, 0
)
final_test["upper_global_q95"] = final_test["prediction"] + global_q95
final_test["covered_global_q95"] = (
    (final_test["actual"] >= final_test["lower_global_q95"])
    & (final_test["actual"] <= final_test["upper_global_q95"])
)

sku_q = (
    calibration.groupby("StockCode")["abs_error"]
    .quantile([0.90, 0.95])
    .unstack()
    .reset_index()
    .rename(columns={0.90: "sku_q90", 0.95: "sku_q95"})
)
sku_q["StockCode"] = sku_q["StockCode"].astype(str)

final_test = final_test.merge(sku_q, on="StockCode", how="left")

final_test["lower_sku_q90"] = np.maximum(
    final_test["prediction"] - final_test["sku_q90"], 0
)
final_test["upper_sku_q90"] = final_test["prediction"] + final_test["sku_q90"]
final_test["covered_sku_q90"] = (
    (final_test["actual"] >= final_test["lower_sku_q90"])
    & (final_test["actual"] <= final_test["upper_sku_q90"])
)

final_test["lower_sku_q95"] = np.maximum(
    final_test["prediction"] - final_test["sku_q95"], 0
)
final_test["upper_sku_q95"] = final_test["prediction"] + final_test["sku_q95"]
final_test["covered_sku_q95"] = (
    (final_test["actual"] >= final_test["lower_sku_q95"])
    & (final_test["actual"] <= final_test["upper_sku_q95"])
)

summary = pd.DataFrame([
    {
        "interval": "global_q90",
        "q_value": global_q90,
        "coverage": final_test["covered_global_q90"].mean()
    },
    {
        "interval": "global_q95",
        "q_value": global_q95,
        "coverage": final_test["covered_global_q95"].mean()
    },
    {
        "interval": "per_sku_q90",
        "q_value": final_test["sku_q90"].mean(),
        "coverage": final_test["covered_sku_q90"].mean()
    },
    {
        "interval": "per_sku_q95",
        "q_value": final_test["sku_q95"].mean(),
        "coverage": final_test["covered_sku_q95"].mean()
    }
])

summary.to_csv(OUT / "interval_diagnostics.csv", index=False)
final_test.to_csv(OUT / "final_interval_diagnostics.csv", index=False)

print(summary.to_string(index=False))
print()
print("Per-SKU quantiles:")
print(sku_q.sort_values("sku_q90", ascending=False).head(15).to_string(index=False))
