from pathlib import Path
import numpy as np
import pandas as pd

INPUT = Path("data/processed/forecast_panel_top30.csv.gz")
OUT = Path("data/processed")

panel = pd.read_csv(INPUT)
panel["week_start"] = pd.to_datetime(panel["week_start"])
panel["StockCode"] = panel["StockCode"].astype(str)

origins = [
    pd.Timestamp("2011-08-15"),
    pd.Timestamp("2011-09-12"),
    pd.Timestamp("2011-10-10")
]

rows = []

for origin in origins:
    test_weeks = [
        origin + pd.Timedelta(weeks=i)
        for i in range(8)
    ]

    for sku in sorted(panel["StockCode"].unique()):
        history = panel[
            (panel["StockCode"] == sku)
            & (panel["week_start"] < origin)
            & (~panel["is_global_gap"])
            & panel["units"].notna()
        ].sort_values("week_start")

        recent8 = history["units"].tail(8).mean()

        actual_rows = panel[
            (panel["StockCode"] == sku)
            & (panel["week_start"].isin(test_weeks))
        ][["week_start", "units"]]

        for _, actual_row in actual_rows.iterrows():
            rows.append({
                "origin": origin,
                "StockCode": sku,
                "week_start": actual_row["week_start"],
                "actual": actual_row["units"],
                "prediction": recent8
            })

forecast = pd.DataFrame(rows).dropna(subset=["actual", "prediction"])
forecast["error"] = forecast["prediction"] - forecast["actual"]
forecast["absolute_error"] = forecast["error"].abs()

summary = (
    forecast.groupby("origin")
    .apply(
        lambda g: pd.Series({
            "model": "recent8_mean",
            "evaluated_rows": len(g),
            "MAE": g["absolute_error"].mean(),
            "WAPE": (
                g["absolute_error"].sum()
                / g["actual"].abs().sum()
            ),
            "sMAPE": (
                2 * g["absolute_error"]
                / (g["prediction"].abs() + g["actual"].abs() + 1e-9)
            ).mean()
        }),
        include_groups=False
    )
    .reset_index()
)

print(summary.to_string(index=False))
print()
print("Average metrics:")
print(summary[["MAE", "WAPE", "sMAPE"]].mean().to_string())

forecast.to_csv(
    OUT / "rolling_origin_recent8_forecasts.csv",
    index=False
)
summary.to_csv(
    OUT / "rolling_origin_recent8_metrics.csv",
    index=False
)
