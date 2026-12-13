"""
NEXUS 2.0 - Delivery Delay Prediction
Validation Threshold Optimization
"""

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

MODEL_DIR = ROOT_DIR / "artifacts" / "delivery_delay" / "models"
DATA_DIR = ROOT_DIR / "artifacts" / "delivery_delay" / "prepared"

MODEL_PATH = MODEL_DIR / "best_delivery_delay_model.joblib"

X_VAL_PATH = DATA_DIR / "X_validation.npz"
Y_VAL_PATH = DATA_DIR / "y_validation.csv"

# --------------------------------------------------
# 2. LOAD MODEL
# --------------------------------------------------

print("\nNEXUS 2.0 - THRESHOLD OPTIMIZATION")
print("=" * 55)

model = joblib.load(MODEL_PATH)

print("Selected model loaded successfully.")

# --------------------------------------------------
# 3. LOAD VALIDATION DATA
# --------------------------------------------------

X_val = load_npz(X_VAL_PATH)
y_df = pd.read_csv(Y_VAL_PATH)

if y_df.shape[1] == 1:
    y_val = y_df.iloc[:, 0].astype(int).to_numpy()
else:
    target_candidates = [
        "is_late",
        "target",
        "late_delivery",
        "delivery_delay"
    ]

    target_column = next(
        (c for c in target_candidates if c in y_df.columns),
        None
    )

    if target_column is None:
        raise ValueError(
            f"Target column not identified: {list(y_df.columns)}"
        )

    y_val = y_df[target_column].astype(int).to_numpy()

if X_val.shape[0] != len(y_val):
    raise ValueError("Validation feature and target row counts differ.")

print("\nValidation records:", len(y_val))
print("Validation features:", X_val.shape[1])
print("Late delivery rate:", round(y_val.mean() * 100, 2), "%")

# --------------------------------------------------
# 4. PREDICT PROBABILITIES
# --------------------------------------------------

print("\nGenerating validation probabilities...")

y_prob = model.predict_proba(X_val)[:, 1]

pr_auc = average_precision_score(y_val, y_prob)
roc_auc = roc_auc_score(y_val, y_prob)

print("PR-AUC:", round(pr_auc, 6))
print("ROC-AUC:", round(roc_auc, 6))

# --------------------------------------------------
# 5. THRESHOLD COMPARISON
# --------------------------------------------------

print("\nTesting classification thresholds...")

thresholds = np.arange(0.01, 0.81, 0.01)

results = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    precision = precision_score(
        y_val, y_pred, zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val, y_pred, labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    })

results_df = pd.DataFrame(results)

# --------------------------------------------------
# 6. SELECT BEST THRESHOLD
# --------------------------------------------------

best_index = results_df["f1"].idxmax()
best = results_df.loc[best_index]

best_threshold = float(best["threshold"])

print("\nBEST VALIDATION THRESHOLD")
print("-" * 45)

print("Threshold:", best_threshold)
print("Precision:", round(best["precision"], 4))
print("Recall:", round(best["recall"], 4))
print("F1 Score:", round(best["f1"], 4))

print("\nConfusion Matrix:")
print(
    np.array([
        [best["TN"], best["FP"]],
        [best["FN"], best["TP"]]
    ], dtype=int)
)

print("\nTN:", int(best["TN"]))
print("FP:", int(best["FP"]))
print("FN:", int(best["FN"]))
print("TP:", int(best["TP"]))

# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results_df.to_csv(
    MODEL_DIR / "threshold_comparison.csv",
    index=False
)

metadata = {
    "selected_model": "Logistic Regression",
    "selection_metric": "Validation F1",
    "optimal_threshold": best_threshold,
    "validation_pr_auc": float(pr_auc),
    "validation_roc_auc": float(roc_auc),
    "precision": float(best["precision"]),
    "recall": float(best["recall"]),
    "f1": float(best["f1"]),
    "TN": int(best["TN"]),
    "FP": int(best["FP"]),
    "FN": int(best["FN"]),
    "TP": int(best["TP"]),
    "test_data_used": False
}

with open(
    MODEL_DIR / "optimal_threshold.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

print("\nResults saved successfully:")
print("1. threshold_comparison.csv")
print("2. optimal_threshold.json")

print("\nThreshold optimization completed.")
print("Test dataset was NOT used.")

