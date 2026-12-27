from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

INPUT = Path("data/processed/forecast_panel_top30.csv.gz")
OUT = Path("data/processed")

panel = pd.read_csv(INPUT)
panel["week_start"] = pd.to_datetime(panel["week_start"])
panel["StockCode"] = panel["StockCode"].astype(str)
panel = panel.sort_values(["StockCode", "week_start"]).reset_index(drop=True)

feature_names = [
    "lag_1", "lag_2", "lag_4", "lag_8",
    "lag_13", "lag_26", "lag_52",
    "rolling_mean_4", "rolling_std_4",
    "rolling_mean_8", "rolling_std_8",
    "week_sin", "week_cos"
]

def add_features(data):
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

features_all = add_features(panel)
sku_values = sorted(panel["StockCode"].unique())
sku_columns = ["sku_" + sku for sku in sku_values]

def evaluate_origin(origin):
    origin = pd.Timestamp(origin)
    test_weeks = [
        origin + pd.Timedelta(weeks=i)
        for i in range(8)
    ]

    train = features_all[
        (features_all["week_start"] < origin)
        & (~features_all["is_global_gap"])
        & features_all["units"].notna()
    ].copy()

    train_dummies = pd.get_dummies(
        train["StockCode"], prefix="sku", dtype=float
    ).reindex(columns=sku_columns, fill_value=0)

    X_train = pd.concat(
        [
            train[feature_names].reset_index(drop=True),
            train_dummies.reset_index(drop=True)
        ],
        axis=1
    )
    y_train = train["units"].astype(float).reset_index(drop=True)

    valid = X_train.notna().all(axis=1)
    X_train = X_train.loc[valid]
    y_train = y_train.loc[valid]

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )
    model.fit(X_train, y_train)

    rows = []

    for sku in sku_values:
        history = panel[
            (panel["StockCode"] == sku)
            & (panel["week_start"] < origin)
            & (~panel["is_global_gap"])
            & panel["units"].notna()
        ].set_index("week_start")["units"].to_dict()

        for week in test_weeks:
            def lag_value(lag):
                return history.get(
                    week - pd.Timedelta(weeks=lag), np.nan
                )

            def rolling_values(window):
                return [
                    history.get(
                        week - pd.Timedelta(weeks=i), np.nan
                    )
                    for i in range(1, window + 1)
                ]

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
                "rolling_mean_4": (
                    np.mean(r4) if not any(pd.isna(r4)) else np.nan
                ),
                "rolling_std_4": (
                    np.std(r4, ddof=1)
                    if not any(pd.isna(r4)) else np.nan
                ),
                "rolling_mean_8": (
                    np.mean(r8) if not any(pd.isna(r8)) else np.nan
                ),
                "rolling_std_8": (
                    np.std(r8, ddof=1)
                    if not any(pd.isna(r8)) else np.nan
                ),
                "week_sin": np.sin(2 * np.pi * int(week_number) / 52),
                "week_cos": np.cos(2 * np.pi * int(week_number) / 52)
            }

            x = pd.DataFrame([row], columns=feature_names)
            sku_row = pd.DataFrame(
                0.0, index=[0], columns=sku_columns
            )
            sku_col = "sku_" + sku
            sku_row.loc[0, sku_col] = 1.0
            x = pd.concat([x, sku_row], axis=1)

            if x.isna().any(axis=1).iloc[0]:
                prediction = np.nan
            else:
                prediction = float(max(model.predict(x)[0], 0))

            actual_rows = panel[
                (panel["StockCode"] == sku)
                & (panel["week_start"] == week)
            ]
            actual = (
                float(actual_rows["units"].iloc[0])
                if len(actual_rows) else np.nan
            )

            rows.append({
                "origin": origin,
                "StockCode": sku,
                "week_start": week,
                "actual": actual,
                "prediction": prediction
            })

            if not np.isnan(prediction):
                history[week] = prediction

    result = pd.DataFrame(rows).dropna(subset=["actual", "prediction"])
    error = result["prediction"] - result["actual"]
    absolute_error = error.abs()

    model_metrics = {
        "origin": origin,
        "model": "hist_gradient_boosting_recursive",
        "evaluated_rows": len(result),
        "MAE": absolute_error.mean(),
        "WAPE": absolute_error.sum() / result["actual"].abs().sum(),
        "sMAPE": (
            2 * absolute_error
            / (result["prediction"].abs() + result["actual"].abs() + 1e-9)
        ).mean()
    }

    return result, model_metrics

origins = [
    "2011-09-12",
    "2011-08-15",
    "2011-10-10"
]

all_forecasts = []
all_metrics = []

for origin in origins:
    forecasts, metrics = evaluate_origin(origin)
    all_forecasts.append(forecasts)
    all_metrics.append(metrics)

forecast_output = pd.concat(all_forecasts, ignore_index=True)
metrics_output = pd.DataFrame(all_metrics)

forecast_output.to_csv(
    OUT / "rolling_origin_ml_forecasts.csv", index=False
)
metrics_output.to_csv(
    OUT / "rolling_origin_ml_metrics.csv", index=False
)

print(metrics_output.to_string(index=False))
print()
print("Average metrics:")
print(metrics_output[["MAE", "WAPE", "sMAPE"]].mean().to_string())
