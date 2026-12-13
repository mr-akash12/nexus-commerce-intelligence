import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.metrics import confusion_matrix, average_precision_score, make_scorer
from sklearn.inspection import permutation_importance

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

BASE_DIR = ROOT_DIR / "artifacts" / "delivery_delay"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "prepared"
OUTPUT_DIR = BASE_DIR / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD MODEL AND THRESHOLD
# --------------------------------------------------

print("\nNEXUS 2.0 - DELIVERY DELAY ERROR ANALYSIS")
print("=" * 60)

model = joblib.load(
    MODEL_DIR / "best_delivery_delay_model.joblib"
)

with open(MODEL_DIR / "optimal_threshold.json", "r") as f:
    metadata = json.load(f)

threshold = float(metadata["optimal_threshold"])

print("Model loaded successfully.")
print("Threshold:", threshold)

# --------------------------------------------------
# 3. LOAD TEST DATA
# --------------------------------------------------

X_test = load_npz(DATA_DIR / "X_test.npz")

y_df = pd.read_csv(DATA_DIR / "y_test.csv")

if y_df.shape[1] == 1:
    y_test = y_df.iloc[:, 0].astype(int).to_numpy()
else:
    candidates = ["is_late", "target", "late_delivery", "delivery_delay"]
    target_col = next(
        (c for c in candidates if c in y_df.columns),
        None
    )

    if target_col is None:
        raise ValueError(
            f"Target column not found: {list(y_df.columns)}"
        )

    y_test = y_df[target_col].astype(int).to_numpy()

audit = pd.read_csv(DATA_DIR / "test_audit.csv")
raw = pd.read_csv(BASE_DIR / "delivery_delay_raw.csv")

if len(y_test) != X_test.shape[0] or len(y_test) != len(audit):
    raise ValueError("Test data row counts do not match.")

# --------------------------------------------------
# 4. GENERATE PREDICTIONS
# --------------------------------------------------

print("\nGenerating test predictions...")

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# --------------------------------------------------
# 5. CREATE ERROR DATASET
# --------------------------------------------------

results = audit.copy()

results["actual"] = y_test
results["predicted"] = predictions
results["late_probability"] = probabilities

results["error_type"] = np.select(
    [
        (results["actual"] == 1) & (results["predicted"] == 1),
        (results["actual"] == 0) & (results["predicted"] == 0),
        (results["actual"] == 0) & (results["predicted"] == 1),
        (results["actual"] == 1) & (results["predicted"] == 0)
    ],
    [
        "True Positive",
        "True Negative",
        "False Positive",
        "False Negative"
    ],
    default="Unknown"
)

raw_columns = [
    "order_id",
    "customer_state",
    "seller_state",
    "customer_city",
    "seller_city",
    "item_count",
    "seller_count",
    "total_product_value",
    "total_freight_value",
    "average_product_weight"
]

results = results.merge(
    raw[raw_columns],
    on="order_id",
    how="left",
    validate="one_to_one"
)

results["purchase_month"] = pd.to_datetime(
    results["order_purchase_timestamp"]
).dt.to_period("M").astype(str)

results.to_csv(
    OUTPUT_DIR / "test_prediction_errors.csv",
    index=False
)

# --------------------------------------------------
# 6. ERROR SUMMARY
# --------------------------------------------------

print("\nERROR SUMMARY")

print(results["error_type"].value_counts())

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

summary = pd.DataFrame([{
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
    "threshold": threshold,
    "test_records": len(y_test)
}])

summary.to_csv(
    OUTPUT_DIR / "error_summary.csv",
    index=False
)

# --------------------------------------------------
# 7. CUSTOMER STATE ANALYSIS
# --------------------------------------------------

customer_state = (
    results.groupby("customer_state")
    .agg(
        total_orders=("actual", "size"),
        actual_late=("actual", "sum"),
        predicted_late=("predicted", "sum"),
        false_negatives=(
            "error_type",
            lambda x: (x == "False Negative").sum()
        ),
        false_positives=(
            "error_type",
            lambda x: (x == "False Positive").sum()
        )
    )
    .reset_index()
)

customer_state["actual_late_rate"] = (
    customer_state["actual_late"] /
    customer_state["total_orders"]
)

customer_state["false_negative_rate"] = (
    customer_state["false_negatives"] /
    customer_state["total_orders"]
)

customer_state.to_csv(
    OUTPUT_DIR / "customer_state_errors.csv",
    index=False
)

# --------------------------------------------------
# 8. SELLER STATE ANALYSIS
# --------------------------------------------------

seller_state = (
    results.groupby("seller_state")
    .agg(
        total_orders=("actual", "size"),
        actual_late=("actual", "sum"),
        predicted_late=("predicted", "sum"),
        false_negatives=(
            "error_type",
            lambda x: (x == "False Negative").sum()
        ),
        false_positives=(
            "error_type",
            lambda x: (x == "False Positive").sum()
        )
    )
    .reset_index()
)

seller_state["actual_late_rate"] = (
    seller_state["actual_late"] /
    seller_state["total_orders"]
)

seller_state.to_csv(
    OUTPUT_DIR / "seller_state_errors.csv",
    index=False
)

# --------------------------------------------------
# 9. MONTHLY ERROR ANALYSIS
# --------------------------------------------------

monthly = (
    results.groupby("purchase_month")
    .agg(
        total_orders=("actual", "size"),
        actual_late=("actual", "sum"),
        predicted_late=("predicted", "sum"),
        false_negatives=(
            "error_type",
            lambda x: (x == "False Negative").sum()
        ),
        false_positives=(
            "error_type",
            lambda x: (x == "False Positive").sum()
        )
    )
    .reset_index()
)

monthly["actual_late_rate"] = (
    monthly["actual_late"] / monthly["total_orders"]
)

monthly.to_csv(
    OUTPUT_DIR / "monthly_errors.csv",
    index=False
)

# --------------------------------------------------
# 10. PERMUTATION FEATURE IMPORTANCE
# --------------------------------------------------

print("\nCalculating permutation feature importance...")
print("This may take some time.")

feature_names_path = DATA_DIR / "feature_names.json"

with open(feature_names_path, "r") as f:
    feature_names = json.load(f)

scorer = make_scorer(
    average_precision_score,
    response_method="predict_proba"
)

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring=scorer,
    n_repeats=3,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
}).sort_values(
    "importance_mean",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "permutation_feature_importance.csv",
    index=False
)

# --------------------------------------------------
# 11. PRINT FINDINGS
# --------------------------------------------------

print("\nTOP CUSTOMER STATES BY FALSE NEGATIVES")

print(
    customer_state.sort_values(
        "false_negatives",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nTOP SELLER STATES BY FALSE NEGATIVES")

print(
    seller_state.sort_values(
        "false_negatives",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nMONTHLY ERROR ANALYSIS")

print(monthly.to_string(index=False))

print("\nTOP 15 PERMUTATION FEATURES")

print(importance_df.head(15).to_string(index=False))

print("\nERROR ANALYSIS COMPLETED.")
print("Reports saved in:", OUTPUT_DIR)

