from pathlib import Path
import numpy as np
import pandas as pd

INPUT = Path("data/processed/forecast_panel_top30.csv.gz")
OUT = Path("data/processed")

panel = pd.read_csv(INPUT)
panel["week_start"] = pd.to_datetime(panel["week_start"])

holdout_start = pd.Timestamp("2011-10-10")
holdout = panel[panel["is_holdout"]].copy()
history = panel[
    (~panel["is_holdout"])
    & (~panel["is_global_gap"])
].copy()

predictions = []

for sku, h in history.groupby("StockCode"):
    h = h.sort_values("week_start")
    recent4 = h["units"].tail(4).mean()
    recent8 = h["units"].tail(8).mean()

    for _, row in holdout[holdout["StockCode"] == sku].iterrows():
        target_week = row["week_start"]
        seasonal_week = target_week - pd.Timedelta(weeks=52)

        seasonal_rows = h[h["week_start"] == seasonal_week]
        seasonal_pred = (
            float(seasonal_rows["units"].iloc[0])
            if len(seasonal_rows) else np.nan
        )

        predictions.append({
            "StockCode": sku,
            "week_start": target_week,
            "actual": float(row["units"]),
            "recent4_mean": recent4,
            "recent8_mean": recent8,
            "seasonal_naive_52": seasonal_pred
        })

forecast = pd.DataFrame(predictions)

def metric_row(model):
    part = forecast.dropna(subset=[model]).copy()
    error = part[model] - part["actual"]
    absolute_error = error.abs()

    return {
        "model": model,
        "evaluated_rows": len(part),
        "MAE": absolute_error.mean(),
        "WAPE": absolute_error.sum() / part["actual"].abs().sum(),
        "sMAPE": (
            2 * absolute_error
            / (part[model].abs() + part["actual"].abs() + 1e-9)
        ).mean()
    }

models = ["recent4_mean", "recent8_mean", "seasonal_naive_52"]
comparison = pd.DataFrame([metric_row(m) for m in models])

forecast.to_csv(
    OUT / "baseline_holdout_forecasts.csv",
    index=False
)
comparison.to_csv(
    OUT / "baseline_holdout_comparison.csv",
    index=False
)

print("Holdout rows:", len(holdout))
print("Forecast rows:", len(forecast))
print("Seasonal forecast coverage:",
      int(forecast["seasonal_naive_52"].notna().sum()),
      "/", len(forecast))
print()
print(comparison.to_string(index=False))
