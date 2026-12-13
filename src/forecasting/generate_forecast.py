
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "artifacts" / "data"
    / "weekly_category_demand_cleaned.csv"
)

OUTPUT_DIR = ROOT / "artifacts" / "forecasting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load historical demand
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE, parse_dates=["week_start"])

df = df.sort_values(
    ["product_category", "week_start"]
).copy()

if df.duplicated(["product_category", "week_start"]).any():
    raise ValueError("Duplicate category-week records found.")

if df["units_sold"].isna().any():
    raise ValueError("Missing demand values found.")

print("\n========== FORECAST GENERATION ==========")

print("Historical records:", len(df))
print("Categories:", df["product_category"].nunique())

last_observed_week = df["week_start"].max()

print("Last observed week:", last_observed_week)


# --------------------------------------------------
# 3. Generate four-week forecasts
# --------------------------------------------------

forecast_rows = []

for category, group in df.groupby("product_category"):

    group = group.sort_values("week_start")

    recent_demand = group["units_sold"].tail(4).astype(float)

    if len(recent_demand) < 4:
        raise ValueError(
            f"Insufficient history for category: {category}"
        )

    naive_prediction = float(recent_demand.iloc[-1])

    moving_average_prediction = float(
        recent_demand.mean()
    )

    # Clip negative values and round to whole units.
    naive_prediction = max(0, round(naive_prediction))
    moving_average_prediction = max(
        0, round(moving_average_prediction)
    )

    for week_number in range(1, 5):

        forecast_week = (
            last_observed_week
            + pd.Timedelta(weeks=week_number)
        )

        forecast_rows.append({
            "product_category": category,
            "forecast_week": forecast_week,
            "naive_lag_1_units": naive_prediction,
            "moving_average_4w_units": moving_average_prediction,
            "forecast_units_sold": moving_average_prediction,
            "forecast_method": "Moving_Average_4_Weeks",
            "forecast_type": "Historical simulation"
        })


# --------------------------------------------------
# 4. Create forecast dataframe
# --------------------------------------------------

forecast_df = pd.DataFrame(forecast_rows)

forecast_df = forecast_df.sort_values(
    ["forecast_week", "product_category"]
).reset_index(drop=True)


# --------------------------------------------------
# 5. Validation checks
# --------------------------------------------------

expected_records = df["product_category"].nunique() * 4

assert len(forecast_df) == expected_records

assert forecast_df["forecast_units_sold"].ge(0).all()

assert forecast_df[
    ["product_category", "forecast_week"]
].duplicated().sum() == 0


# --------------------------------------------------
# 6. Save forecast
# --------------------------------------------------

output_file = (
    OUTPUT_DIR / "category_demand_4_week_forecast.csv"
)

forecast_df.to_csv(output_file, index=False)


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\n========== FORECAST REPORT ==========")

print("Categories:", forecast_df["product_category"].nunique())
print("Forecast records:", len(forecast_df))

print(
    "Forecast period:",
    forecast_df["forecast_week"].min(),
    "to",
    forecast_df["forecast_week"].max()
)

print("\nTOP 15 FORECAST RECORDS")

print(
    forecast_df.head(15).to_string(index=False)
)

print("\nWEEKLY FORECAST TOTALS")

print(
    forecast_df.groupby("forecast_week")[
        [
            "naive_lag_1_units",
            "moving_average_4w_units",
            "forecast_units_sold"
        ]
    ].sum().to_string()
)

print("\nTotal forecast units:")
print(forecast_df["forecast_units_sold"].sum())

print("\nSaved:", output_file)

print("\nForecast generation completed successfully.")
