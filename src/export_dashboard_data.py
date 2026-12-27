from pathlib import Path
import pandas as pd

processed = Path("data/processed")
dashboard = Path("dashboard/data")
dashboard.mkdir(parents=True, exist_ok=True)

weekly = pd.read_csv(processed / "weekly_demand_all.csv.gz")
weekly.to_csv(dashboard / "weekly_demand.csv", index=False)

queue = pd.read_csv(processed / "replenishment_review_queue_final.csv")
queue.to_csv(dashboard / "replenishment_review_queue.csv", index=False)

sku = pd.read_csv(processed / "sku_summary_pre_holdout.csv")
sku.to_csv(dashboard / "sku_summary.csv", index=False)

metrics = pd.concat([
    pd.read_csv(processed / "rolling_origin_recent8_metrics.csv").assign(
        evaluation_family="baseline"
    ),
    pd.read_csv(processed / "rolling_origin_ml_metrics.csv").assign(
        evaluation_family="machine_learning"
    )
], ignore_index=True)
metrics.to_csv(dashboard / "model_metrics.csv", index=False)

for path in sorted(dashboard.iterdir()):
    print(path.name, path.stat().st_size)
