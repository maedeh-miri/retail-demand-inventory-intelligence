from pathlib import Path
import pandas as pd

path = Path("data/processed/replenishment_review_queue_q95.csv")
queue = pd.read_csv(path)

queue["relative_interval_width"] = (
    queue["interval_width_units"]
    / (queue["forecast_units_8w"] + 1)
)

queue["value_priority_rank"] = (
    queue.loc[queue["review_candidate"]]
    ["forecast_value_proxy"]
    .rank(method="min", ascending=False)
)

queue["uncertainty_priority_rank"] = (
    queue.loc[queue["review_candidate"]]
    ["relative_interval_width"]
    .rank(method="min", ascending=False)
)

queue["value_priority_rank"] = queue["value_priority_rank"].astype("Int64")
queue["uncertainty_priority_rank"] = (
    queue["uncertainty_priority_rank"].astype("Int64")
)

queue.to_csv(
    "data/processed/replenishment_review_queue_final.csv",
    index=False
)

print("Review candidates:", int(queue["review_candidate"].sum()))
print()
print("Top by value:")
print(
    queue.loc[
        queue["review_candidate"]
    ].sort_values("forecast_value_proxy", ascending=False)[
        [
            "StockCode", "description", "ABC", "XYZ",
            "forecast_units_8w", "forecast_value_proxy",
            "relative_interval_width", "value_priority_rank"
        ]
    ].head(10).to_string(index=False)
)

print()
print("Top by relative uncertainty:")
print(
    queue.loc[
        queue["review_candidate"]
    ].sort_values("relative_interval_width", ascending=False)[
        [
            "StockCode", "description", "ABC", "XYZ",
            "forecast_units_8w", "forecast_value_proxy",
            "relative_interval_width", "uncertainty_priority_rank"
        ]
    ].head(10).to_string(index=False)
)
