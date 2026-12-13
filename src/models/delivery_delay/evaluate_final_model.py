import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

MODEL_DIR = ROOT_DIR / "artifacts" / "delivery_delay" / "models"
DATA_DIR = ROOT_DIR / "artifacts" / "delivery_delay" / "prepared"

MODEL_PATH = MODEL_DIR / "best_delivery_delay_model.joblib"
THRESHOLD_PATH = MODEL_DIR / "optimal_threshold.json"

X_TEST_PATH = DATA_DIR / "X_test.npz"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

# --------------------------------------------------
# 2. LOAD MODEL AND THRESHOLD
# --------------------------------------------------

print("\nNEXUS 2.0 - FINAL DELIVERY DELAY MODEL EVALUATION")
print("=" * 60)

model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

threshold = float(metadata["optimal_threshold"])

print("Selected model: Logistic Regression")
print("Validation-selected threshold:", threshold)

# --------------------------------------------------
# 3. LOAD TEST DATA
# --------------------------------------------------

X_test = load_npz(X_TEST_PATH)
y_df = pd.read_csv(Y_TEST_PATH)

if y_df.shape[1] == 1:
    y_test = y_df.iloc[:, 0].astype(int).to_numpy()
else:
    candidates = [
        "is_late",
        "target",
        "late_delivery",
        "delivery_delay"
    ]

    target_column = next(
        (c for c in candidates if c in y_df.columns),
        None
    )

    if target_column is None:
        raise ValueError(
            f"Target column not identified: {list(y_df.columns)}"
        )

    y_test = y_df[target_column].astype(int).to_numpy()

if X_test.shape[0] != len(y_test):
    raise ValueError("Test feature and target row counts differ.")

print("\nTest records:", len(y_test))
print("Test features:", X_test.shape[1])
print("Actual late delivery rate:", round(y_test.mean() * 100, 2), "%")

# --------------------------------------------------
# 4. PREDICTIONS
# --------------------------------------------------

print("\nGenerating final test predictions...")

y_prob = model.predict_proba(X_test)[:, 1]

y_pred = (y_prob >= threshold).astype(int)

# --------------------------------------------------
# 5. METRICS
# --------------------------------------------------

pr_auc = average_precision_score(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
accuracy = accuracy_score(y_test, y_pred)

tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

print("\nFINAL TEST METRICS")
print("-" * 45)

print("PR-AUC:", round(pr_auc, 6))
print("ROC-AUC:", round(roc_auc, 6))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("Accuracy:", round(accuracy, 4))

print("\nCONFUSION MATRIX")
print(np.array([[tn, fp], [fn, tp]]))

print("\nTN:", int(tn))
print("FP:", int(fp))
print("FN:", int(fn))
print("TP:", int(tp))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["On-time", "Late"],
        zero_division=0
    )
)

# --------------------------------------------------
# 6. SAVE FINAL RESULTS
# --------------------------------------------------

results = {
    "model": "Logistic Regression",
    "threshold": threshold,
    "evaluation_dataset": "test",
    "test_records": len(y_test),
    "test_late_rate": float(y_test.mean()),
    "pr_auc": float(pr_auc),
    "roc_auc": float(roc_auc),
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "accuracy": float(accuracy),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
    "production_approved": False
}

with open(
    MODEL_DIR / "final_test_evaluation.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(results, file, indent=4)

print("\nFinal test results saved:")
print("artifacts/delivery_delay/models/final_test_evaluation.json")

print("\nFINAL TEST EVALUATION COMPLETED.")
