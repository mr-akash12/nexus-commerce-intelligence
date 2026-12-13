
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "artifacts" / "data" / "forecasting_splits"
OUTPUT_DIR = ROOT / "artifacts" / "forecasting"
MODEL_DIR = OUTPUT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load chronological datasets
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("\nDATASET SHAPES")
print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)


# --------------------------------------------------
# 3. Define features and target
# --------------------------------------------------

target = "units_sold"

feature_cols = [
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "lag_12",
    "rolling_mean_4",
    "rolling_std_4",
    "rolling_mean_8",
    "rolling_std_8",
    "week_of_year",
    "month",
    "quarter",
    "year",
    "week_sin",
    "week_cos",
]

required_cols = feature_cols + [target, "product_category", "week_start"]

for name, df in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df),
]:
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"{name} dataset missing columns: {sorted(missing)}")

    if df[required_cols].isnull().any().any():
        raise ValueError(f"Missing values found in {name} dataset")


# --------------------------------------------------
# 4. Prepare model inputs
# --------------------------------------------------

X_train = train_df[feature_cols].copy()
X_val = val_df[feature_cols].copy()
X_test = test_df[feature_cols].copy()

# One-hot encode product categories using training categories only.
X_train["product_category"] = train_df["product_category"].astype(str)
X_val["product_category"] = val_df["product_category"].astype(str)
X_test["product_category"] = test_df["product_category"].astype(str)

X_train = pd.get_dummies(X_train, columns=["product_category"])
X_val = pd.get_dummies(X_val, columns=["product_category"])
X_test = pd.get_dummies(X_test, columns=["product_category"])

# Align validation and test columns with training columns.
X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

y_train = train_df[target].astype(float)
y_val = val_df[target].astype(float)
y_test = test_df[target].astype(float)

print("\nFEATURE COUNT:", X_train.shape[1])


# --------------------------------------------------
# 5. Evaluation function
# --------------------------------------------------

def evaluate(name, actual, predicted):
    predicted = np.maximum(predicted, 0)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    denominator = np.abs(actual).sum()
    wape = (
        np.abs(actual - predicted).sum() / denominator * 100
        if denominator != 0
        else np.nan
    )

    return {
        "model": name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "WAPE_percent": round(wape, 2),
    }


# --------------------------------------------------
# 6. Baseline models
# --------------------------------------------------

val_results = []

# Naive: predict using previous week's demand.
val_results.append(
    evaluate("Naive_Lag_1", y_val, val_df["lag_1"])
)

# Moving average: predict using previous four weeks.
val_results.append(
    evaluate("Moving_Average_4_Weeks", y_val, val_df["rolling_mean_4"])
)


# --------------------------------------------------
# 7. Random Forest
# --------------------------------------------------

print("\nTraining Random Forest...")

rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)

rf_model.fit(X_train, y_train)

rf_val_predictions = rf_model.predict(X_val)

val_results.append(
    evaluate("Random_Forest", y_val, rf_val_predictions)
)


# --------------------------------------------------
# 8. XGBoost
# --------------------------------------------------

print("\nTraining XGBoost...")

xgb_model = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
)

xgb_model.fit(X_train, y_train)

xgb_val_predictions = xgb_model.predict(X_val)

val_results.append(
    evaluate("XGBoost", y_val, xgb_val_predictions)
)


# --------------------------------------------------
# 9. Select best model using validation MAE
# --------------------------------------------------

results_df = pd.DataFrame(val_results)
results_df = results_df.sort_values("MAE").reset_index(drop=True)

print("\nVALIDATION MODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "validation_model_comparison.csv",
    index=False,
)

model_objects = {
    "Random_Forest": rf_model,
    "XGBoost": xgb_model,
}

best_name = results_df.iloc[0]["model"]

if best_name in model_objects:
    best_model = model_objects[best_name]
    best_model_type = "trained_model"
else:
    best_model = None
    best_model_type = "baseline"

print("\nSELECTED MODEL:", best_name)


# --------------------------------------------------
# 10. Final evaluation on untouched test data
# --------------------------------------------------

if best_model_type == "trained_model":
    test_predictions = best_model.predict(X_test)
else:
    if best_name == "Naive_Lag_1":
        test_predictions = test_df["lag_1"].to_numpy()
    else:
        test_predictions = test_df["rolling_mean_4"].to_numpy()

test_result = evaluate(best_name, y_test, test_predictions)

print("\nFINAL TEST PERFORMANCE")
print(test_result)

pd.DataFrame([test_result]).to_csv(
    OUTPUT_DIR / "final_test_metrics.csv",
    index=False,
)


# --------------------------------------------------
# 11. Save model and metadata
# --------------------------------------------------

if best_model is not None:
    joblib.dump(
        {
            "model": best_model,
            "feature_columns": list(X_train.columns),
            "base_features": feature_cols,
        },
        MODEL_DIR / "best_category_demand_model.joblib",
    )

metadata = {
    "selected_model": best_name,
    "selection_metric": "Validation MAE",
    "target": target,
    "forecast_granularity": "Weekly product category demand",
    "test_metrics": test_result,
    "model_type": best_model_type,
}

with open(OUTPUT_DIR / "model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("\nTraining completed successfully.")
print("Results saved to:", OUTPUT_DIR)
