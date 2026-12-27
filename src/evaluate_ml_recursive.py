from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

INPUT = Path("data/processed/forecast_panel_top30.csv.gz")
OUT = Path("data/processed")

panel = pd.read_csv(INPUT)
panel["week_start"] = pd.to_datetime(panel["week_start"])
panel = panel.sort_values(["StockCode", "week_start"]).reset_index(drop=True)

holdout_start = pd.Timestamp("2011-10-10")
holdout_weeks = sorted(
    panel.loc[panel["is_holdout"], "week_start"].unique()
)

def add_training_features(data):
    data = data.copy().sort_values(["StockCode", "week_start"])
    g = data.groupby("StockCode")["units"]

    for lag in [1, 2, 4, 8, 13, 26, 52]:
        data[f"lag_{lag}"] = g.shift(lag)

    for window in [4, 8]:
        data[f"rolling_mean_{window}"] = (
            data.groupby("StockCode")["units"]
            .transform(
                lambda s: s.shift(1).rolling(window, min_periods=window).mean()
            )
        )
        data[f"rolling_std_{window}"] = (
            data.groupby("StockCode")["units"]
            .transform(
                lambda s: s.shift(1).rolling(window, min_periods=window).std()
            )
        )

    week_number = data["week_start"].dt.isocalendar().week.astype(int)
    data["week_sin"] = np.sin(2 * np.pi * week_number / 52)
    data["week_cos"] = np.cos(2 * np.pi * week_number / 52)
    return data

feature_names = [
    "lag_1", "lag_2", "lag_4", "lag_8",
    "lag_13", "lag_26", "lag_52",
    "rolling_mean_4", "rolling_std_4",
    "rolling_mean_8", "rolling_std_8",
    "week_sin", "week_cos"
]

train_panel = panel[
    (~panel["is_holdout"])
    & (~panel["is_global_gap"])
    & panel["units"].notna()
].copy()

train_panel = add_training_features(train_panel)
sku_dummies = pd.get_dummies(
    panel["StockCode"].astype(str),
    prefix="sku",
    dtype=float
)
sku_columns = list(sku_dummies.columns)

train_sku_dummies = pd.get_dummies(
    train_panel["StockCode"].astype(str),
    prefix="sku",
    dtype=float
).reindex(columns=sku_columns, fill_value=0)

X_train = pd.concat(
    [
        train_panel[feature_names].reset_index(drop=True),
        train_sku_dummies.reset_index(drop=True)
    ],
    axis=1
)
y_train = train_panel["units"].astype(float).reset_index(drop=True)

valid_train = X_train.notna().all(axis=1)
X_train = X_train.loc[valid_train]
y_train = y_train.loc[valid_train]

model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=2,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

forecasts = []

for sku in sorted(panel["StockCode"].astype(str).unique()):
    sku_panel = panel[panel["StockCode"].astype(str) == sku].copy()
    history = sku_panel[
        (sku_panel["week_start"] < holdout_start)
        & (~sku_panel["is_global_gap"])
        & sku_panel["units"].notna()
    ].set_index("week_start")["units"].to_dict()

    for week in holdout_weeks:
        week = pd.Timestamp(week)

        def lag_value(lag):
            return history.get(week - pd.Timedelta(weeks=lag), np.nan)

        def rolling_values(window):
            values = [
                history.get(week - pd.Timedelta(weeks=i), np.nan)
                for i in range(1, window + 1)
            ]
            return values

        r4 = rolling_values(4)
        r8 = rolling_values(8)
        week_number = week.isocalendar().week

        row = {
            "lag_1": lag_value(1),
            "lag_2": lag_value(2),
            "lag_4": lag_value(4),
            "lag_8": lag_value(8),
            "lag_13": lag_value(13),
            "lag_26": lag_value(26),
            "lag_52": lag_value(52),
            "rolling_mean_4": np.mean(r4) if not any(pd.isna(r4)) else np.nan,
            "rolling_std_4": np.std(r4, ddof=1) if not any(pd.isna(r4)) else np.nan,
            "rolling_mean_8": np.mean(r8) if not any(pd.isna(r8)) else np.nan,
            "rolling_std_8": np.std(r8, ddof=1) if not any(pd.isna(r8)) else np.nan,
            "week_sin": np.sin(2 * np.pi * int(week_number) / 52),
            "week_cos": np.cos(2 * np.pi * int(week_number) / 52)
        }

        feature_row = pd.DataFrame([row], columns=feature_names)
        sku_row = pd.DataFrame(
            0.0, index=[0], columns=sku_columns
        )
        sku_col = "sku_" + sku
        if sku_col in sku_row.columns:
            sku_row.loc[0, sku_col] = 1.0

        X_next = pd.concat([feature_row, sku_row], axis=1)
        missing_features = int(X_next.isna().any(axis=1).iloc[0])

        if missing_features:
            prediction = np.nan
        else:
            prediction = float(max(model.predict(X_next)[0], 0))

        actual_row = sku_panel[sku_panel["week_start"] == week]
        actual = (
            float(actual_row["units"].iloc[0])
            if len(actual_row) else np.nan
        )

        forecasts.append({
            "StockCode": sku,
            "week_start": week,
            "actual": actual,
            "prediction": prediction
        })

        if not np.isnan(prediction):
            history[week] = prediction

forecast = pd.DataFrame(forecasts).dropna(subset=["prediction", "actual"])
error = forecast["prediction"] - forecast["actual"]
absolute_error = error.abs()

result = pd.DataFrame([{
    "model": "random_forest_recursive",
    "evaluated_rows": len(forecast),
    "MAE": absolute_error.mean(),
    "WAPE": absolute_error.sum() / forecast["actual"].abs().sum(),
    "sMAPE": (
        2 * absolute_error
        / (forecast["prediction"].abs() + forecast["actual"].abs() + 1e-9)
    ).mean()
}])

forecast.to_csv(OUT / "ml_recursive_holdout_forecasts.csv", index=False)
result.to_csv(OUT / "ml_recursive_holdout_comparison.csv", index=False)

print("Forecast rows:", len(forecast))
print(result.to_string(index=False))
