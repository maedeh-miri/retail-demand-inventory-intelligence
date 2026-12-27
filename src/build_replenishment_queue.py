from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("data/processed")

panel = pd.read_csv(OUT / "forecast_panel_top30.csv.gz")
panel["week_start"] = pd.to_datetime(panel["week_start"])
panel["StockCode"] = panel["StockCode"].astype(str)

eligible = pd.read_csv(OUT / "sku_summary_pre_holdout.csv")
eligible["StockCode"] = eligible["StockCode"].astype(str)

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

q90 = calibration["abs_error"].quantile(0.90)

final_test["lower_90"] = np.maximum(
    final_test["prediction"] - q90, 0
)
final_test["upper_90"] = final_test["prediction"] + q90
final_test["covered_90"] = (
    (final_test["actual"] >= final_test["lower_90"])
    & (final_test["actual"] <= final_test["upper_90"])
)

history = panel[
    (panel["week_start"] < final_origin)
    & (~panel["is_global_gap"])
    & panel["units"].notna()
].copy()

history_summary = (
    history.groupby("StockCode")
    .agg(
        history_units=("units", "sum"),
        history_revenue=("revenue", "sum")
    )
    .reset_index()
)
history_summary["avg_unit_price"] = (
    history_summary["history_revenue"]
    / history_summary["history_units"].replace(0, np.nan)
)

queue = (
    final_test.groupby("StockCode")
    .agg(
        forecast_units_8w=("prediction", "sum"),
        actual_units_8w=("actual", "sum"),
        lower_units_8w=("lower_90", "sum"),
        upper_units_8w=("upper_90", "sum"),
        covered_weeks=("covered_90", "sum")
    )
    .reset_index()
)

queue["interval_width_units"] = (
    queue["upper_units_8w"] - queue["lower_units_8w"]
)
queue = queue.merge(
    history_summary[["StockCode", "avg_unit_price"]],
    on="StockCode",
    how="left"
)
queue = queue.merge(
    eligible[
        ["StockCode", "description", "total_revenue",
         "cv_units", "active_weeks"]
    ],
    on="StockCode",
    how="left"
)

queue["forecast_value_proxy"] = (
    queue["forecast_units_8w"] * queue["avg_unit_price"]
)
queue["interval_width_value_proxy"] = (
    queue["interval_width_units"] * queue["avg_unit_price"]
)

abc_base = queue.sort_values(
    "total_revenue", ascending=False
).copy()
abc_base["revenue_share"] = (
    abc_base["total_revenue"] / abc_base["total_revenue"].sum()
)
abc_base["cumulative_revenue_share"] = (
    abc_base["revenue_share"].cumsum()
)
abc_base["ABC"] = np.select(
    [
        abc_base["cumulative_revenue_share"] <= 0.80,
        abc_base["cumulative_revenue_share"] <= 0.95
    ],
    ["A", "B"],
    default="C"
)

queue = queue.drop(columns=["ABC"], errors="ignore").merge(
    abc_base[["StockCode", "ABC"]],
    on="StockCode",
    how="left"
)

queue["XYZ"] = np.select(
    [
        queue["cv_units"] <= 0.50,
        queue["cv_units"] <= 1.00
    ],
    ["X", "Y"],
    default="Z"
)

queue["review_candidate"] = (
    queue["ABC"].isin(["A", "B"])
    & queue["XYZ"].isin(["Y", "Z"])
)

queue["review_reason"] = np.select(
    [
        (queue["ABC"] == "A") & (queue["XYZ"] == "Z"),
        (queue["ABC"] == "A") & (queue["XYZ"] == "Y"),
        (queue["ABC"] == "B") & (queue["XYZ"].isin(["Y", "Z"]))
    ],
    [
        "High revenue class and highly variable demand",
        "High revenue class and moderately variable demand",
        "Important revenue class with demand variability"
    ],
    default="Lower priority under current rules"
)

queue = queue.sort_values(
    ["review_candidate", "interval_width_value_proxy"],
    ascending=[False, False]
).reset_index(drop=True)
queue["review_rank"] = np.arange(1, len(queue) + 1)

final_test.to_csv(OUT / "final_recent8_forecasts_with_intervals.csv", index=False)
queue.to_csv(OUT / "replenishment_review_queue.csv", index=False)

print("Calibration rows:", len(calibration))
print("Calibration q90 absolute error:", round(q90, 3))
print("Final test rows:", len(final_test))
print("Final interval coverage:", round(final_test["covered_90"].mean(), 4))
print("Review candidates:", int(queue["review_candidate"].sum()))
print()
print(queue.loc[
    queue["review_candidate"],
    [
        "review_rank", "StockCode", "description",
        "ABC", "XYZ", "forecast_units_8w",
        "forecast_value_proxy", "interval_width_value_proxy",
        "review_reason"
    ]
].head(15).to_string(index=False))
