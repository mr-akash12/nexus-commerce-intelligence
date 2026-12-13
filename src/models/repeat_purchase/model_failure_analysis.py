
import json
import os
import joblib
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

OUTPUT = (
    ROOT
    / "artifacts"
    / "failure_analysis"
    / "repeat_purchase"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD ENVIRONMENT, DATABASE AND MODELS
# ============================================================

load_dotenv(ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in .env file")

engine = create_engine(DATABASE_URL)

MODEL_PATH = (
    ROOT
    / "artifacts"
    / "model_registry"
    / "repeat_purchase"
    / "final_candidate.joblib"
)

CALIBRATOR_PATH = (
    ROOT
    / "artifacts"
    / "calibration"
    / "repeat_purchase"
    / "platt_scaling"
    / "platt_calibrator.joblib"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not CALIBRATOR_PATH.exists():
    raise FileNotFoundError(
        f"Calibrator not found: {CALIBRATOR_PATH}"
    )

model = joblib.load(MODEL_PATH)
calibrator = joblib.load(CALIBRATOR_PATH)

# ============================================================
# 3. FEATURES AND FIXED THRESHOLD
# ============================================================

FEATURES = [
    "orders_30d",
    "orders_90d",
    "orders_180d",
    "days_since_last_order",
    "historical_revenue_180d",
    "average_order_value_180d"
]

THRESHOLD = 0.031098360260457213

# ============================================================
# 4. LOAD DATA
# ============================================================

query = """
SELECT
    snapshot_date,
    customer_key,
    orders_30d,
    orders_90d,
    orders_180d,
    days_since_last_order,
    historical_revenue_180d,
    average_order_value_180d,
    target
FROM analytics.repeat_purchase_training_dataset
ORDER BY snapshot_date, customer_key
"""

df = pd.read_sql(query, engine)

df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

required_columns = FEATURES + [
    "snapshot_date",
    "customer_key",
    "target"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values detected in analysis data")

# ============================================================
# 5. CHRONOLOGICAL SPLITS
# ============================================================

train = df[
    df["snapshot_date"] <= "2017-12-03"
].copy()

validation = df[
    df["snapshot_date"] == "2018-03-03"
].copy()

test = df[
    df["snapshot_date"] == "2018-07-03"
].copy()

if train.empty or validation.empty or test.empty:
    raise ValueError("One or more chronological splits are empty")

# ============================================================
# 6. SPLIT PERFORMANCE
# ============================================================

def evaluate_split(name, data):

    X = data[FEATURES]
    y = data["target"]

    raw_probabilities = model.predict_proba(X)[:, 1]

    return {
        "split": name,
        "records": int(len(data)),
        "positive_count": int(y.sum()),
        "positive_rate": float(y.mean()),
        "pr_auc": float(
            average_precision_score(
                y,
                raw_probabilities
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y,
                raw_probabilities
            )
        )
    }


performance = pd.DataFrame([
    evaluate_split("Train", train),
    evaluate_split("Validation", validation),
    evaluate_split("Test", test)
])

# ============================================================
# 7. FEATURE DISTRIBUTION BY TARGET
# ============================================================

feature_summary = (
    df.groupby("target")[FEATURES]
    .agg(["mean", "median", "std"])
)

# ============================================================
# 8. MONTHLY TARGET DISTRIBUTION
# ============================================================

monthly = (
    df.groupby("snapshot_date")
    .agg(
        records=("target", "size"),
        positives=("target", "sum"),
        positive_rate=("target", "mean")
    )
    .reset_index()
)

# ============================================================
# 9. TEST PREDICTION ANALYSIS
# ============================================================

X_test = test[FEATURES]
y_test = test["target"]

# Original model probabilities
raw_probabilities = model.predict_proba(X_test)[:, 1]

# Platt-calibrated probabilities
calibrated_probabilities = calibrator.predict_proba(
    raw_probabilities.reshape(-1, 1)
)[:, 1]

# Apply threshold to calibrated probabilities
predictions = (
    calibrated_probabilities >= THRESHOLD
).astype(int)

test_errors = test.copy()

test_errors["raw_probability"] = raw_probabilities

test_errors["calibrated_probability"] = (
    calibrated_probabilities
)

test_errors["predicted_target"] = predictions

# ============================================================
# 10. CLASSIFICATION ERROR ANALYSIS
# ============================================================

false_positives = test_errors[
    (test_errors["target"] == 0) &
    (test_errors["predicted_target"] == 1)
]

false_negatives = test_errors[
    (test_errors["target"] == 1) &
    (test_errors["predicted_target"] == 0)
]

true_positives = test_errors[
    (test_errors["target"] == 1) &
    (test_errors["predicted_target"] == 1)
]

true_negatives = test_errors[
    (test_errors["target"] == 0) &
    (test_errors["predicted_target"] == 0)
]

# ============================================================
# 11. TEST CLASSIFICATION METRICS
# ============================================================

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

# ============================================================
# 12. PREDICTION DISTRIBUTION
# ============================================================

prediction_distribution = (
    test_errors["predicted_target"]
    .value_counts()
    .sort_index()
    .to_dict()
)

# ============================================================
# 13. SAVE REPORTS
# ============================================================

performance.to_csv(
    OUTPUT / "split_performance.csv",
    index=False
)

feature_summary.to_csv(
    OUTPUT / "feature_distribution_by_target.csv"
)

monthly.to_csv(
    OUTPUT / "monthly_target_distribution.csv",
    index=False
)

test_errors.to_csv(
    OUTPUT / "test_prediction_analysis.csv",
    index=False
)

# ============================================================
# 14. FINAL SUMMARY
# ============================================================

summary = {
    "total_records": int(len(df)),
    "total_positive": int(df["target"].sum()),
    "overall_positive_rate": float(df["target"].mean()),

    "test_records": int(len(test)),
    "test_actual_positives": int(y_test.sum()),
    "test_predicted_positives": int(predictions.sum()),

    "threshold": THRESHOLD,

    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),

    "true_positives": int(len(true_positives)),
    "true_negatives": int(len(true_negatives)),
    "false_positives": int(len(false_positives)),
    "false_negatives": int(len(false_negatives)),

    "confusion_matrix": cm.tolist(),

    "prediction_distribution": {
        str(k): int(v)
        for k, v in prediction_distribution.items()
    },

    "split_performance": performance.to_dict(
        orient="records"
    )
}

with open(
    OUTPUT / "failure_analysis_summary.json",
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        default=str
    )

# ============================================================
# 15. DISPLAY RESULTS
# ============================================================

print("\n========== MODEL FAILURE ANALYSIS ==========")

print("\nSPLIT PERFORMANCE")

print(
    performance.to_string(index=False)
)

print("\nTEST CLASSIFICATION RESULTS")

print(f"Threshold: {THRESHOLD:.6f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

print("\nCONFUSION MATRIX")

print(cm)

print("\nPREDICTION COUNTS")

print(f"True Positives: {len(true_positives)}")
print(f"True Negatives: {len(true_negatives)}")
print(f"False Positives: {len(false_positives)}")
print(f"False Negatives: {len(false_negatives)}")

print("\nPREDICTED CLASS DISTRIBUTION")

print(prediction_distribution)

print("\nMONTHLY TARGET DISTRIBUTION")

print(
    monthly.to_string(index=False)
)

print("\nREPORTS SAVED TO:")

print(OUTPUT)

print("\n========== ANALYSIS COMPLETED ==========")
