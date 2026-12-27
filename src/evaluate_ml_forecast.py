from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

INPUT = Path("data/processed/forecast_panel_top30.csv.gz")
OUT = Path("data/processed")

panel = pd.read_csv(INPUT)
panel["week_start"] = pd.to_datetime(panel["week_start"])
panel = panel.sort_values(["StockCode", "week_start"]).reset_index(drop=True)

group_units = panel.groupby("StockCode")["units"]

for lag in [1, 2, 4, 8, 13, 26, 52]:
    panel[f"lag_{lag}"] = group_units.shift(lag)

for window in [4, 8]:
    panel[f"rolling_mean_{window}"] = (
        panel.groupby("StockCode")["units"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=window).mean())
    )
    panel[f"rolling_std_{window}"] = (
        panel.groupby("StockCode")["units"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=window).std())
    )

week_number = panel["week_start"].dt.isocalendar().week.astype(int)
panel["week_sin"] = np.sin(2 * np.pi * week_number / 52)
panel["week_cos"] = np.cos(2 * np.pi * week_number / 52)

sku_dummies = pd.get_dummies(
    panel["StockCode"].astype(str),
    prefix="sku",
    dtype=float
)

numeric_features = [
    "lag_1", "lag_2", "lag_4", "lag_8",
    "lag_13", "lag_26", "lag_52",
    "rolling_mean_4", "rolling_std_4",
    "rolling_mean_8", "rolling_std_8",
    "week_sin", "week_cos"
]

X = pd.concat(
    [panel[numeric_features].reset_index(drop=True),
     sku_dummies.reset_index(drop=True)],
    axis=1
)
y = panel["units"].astype(float)

train_mask = (
    (~panel["is_holdout"])
    & (~panel["is_global_gap"])
    & y.notna()
)
test_mask = panel["is_holdout"] & y.notna()

usable = X.notna().all(axis=1)
train_mask &= usable
test_mask &= usable

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]
X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

models = {
    "random_forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    ),
    "hist_gradient_boosting": HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )
}

def metrics(model_name, actual, predicted):
    predicted = np.maximum(predicted, 0)
    error = predicted - actual
    absolute_error = np.abs(error)
    return {
        "model": model_name,
        "evaluated_rows": len(actual),
        "MAE": float(absolute_error.mean()),
        "WAPE": float(absolute_error.sum() / np.abs(actual).sum()),
        "sMAPE": float(
            np.mean(
                2 * absolute_error
                / (np.abs(actual) + np.abs(predicted) + 1e-9)
            )
        )
    }

results = []
forecast_parts = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = np.maximum(model.predict(X_test), 0)

    results.append(metrics(name, y_test.to_numpy(), pred))

    part = panel.loc[test_mask, ["StockCode", "week_start", "units"]].copy()
    part["model"] = name
    part["prediction"] = pred
    forecast_parts.append(part)

comparison = pd.DataFrame(results)
forecasts = pd.concat(forecast_parts, ignore_index=True)

comparison.to_csv(OUT / "ml_holdout_comparison.csv", index=False)
forecasts.to_csv(OUT / "ml_holdout_forecasts.csv", index=False)

print("Train rows:", len(X_train))
print("Test rows:", len(X_test))
print()
print(comparison.to_string(index=False))
