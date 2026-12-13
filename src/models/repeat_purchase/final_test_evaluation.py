
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    classification_report,
    average_precision_score,
    roc_auc_score
)


# ============================================================
# NEXUS 2.0
# STEP 29: FINAL TEST EVALUATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

PREDICTIONS_PATH = (
    BASE_DIR / "artifacts" / "calibration"
    / "repeat_purchase" / "platt_scaling"
    / "test_predictions.csv"
)

THRESHOLD_PATH = (
    BASE_DIR / "artifacts" / "threshold_analysis"
    / "repeat_purchase"
    / "threshold_optimization_summary.json"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "final_evaluation"
    / "repeat_purchase"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("NEXUS 2.0 - FINAL TEST EVALUATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load untouched test predictions
    # --------------------------------------------------------

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(THRESHOLD_PATH)

    test_data = pd.read_csv(PREDICTIONS_PATH)

    with open(THRESHOLD_PATH, encoding="utf-8") as file:
        threshold_metadata = json.load(file)

    required_columns = [
        "Original_Probability",
        "Calibrated_Probability",
        "Actual_Target"
    ]

    if test_data[required_columns].isnull().any().any():
        raise ValueError("Missing values in test predictions.")

    # --------------------------------------------------------
    # 2. Load fixed validation-selected threshold
    # --------------------------------------------------------

    threshold = float(
        threshold_metadata["selected_threshold"]
    )

    print("\nFIXED VALIDATION THRESHOLD:", threshold)

    y_true = test_data["Actual_Target"].to_numpy()

    original_probabilities = (
        test_data["Original_Probability"].to_numpy()
    )

    calibrated_probabilities = (
        test_data["Calibrated_Probability"].to_numpy()
    )

    # --------------------------------------------------------
    # 3. Generate test predictions
    # --------------------------------------------------------

    y_pred = (
        calibrated_probabilities >= threshold
    ).astype(int)

    # --------------------------------------------------------
    # 4. Calculate classification metrics
    # --------------------------------------------------------

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    results = {
        "test_records": int(len(y_true)),
        "actual_positive": int(y_true.sum()),
        "predicted_positive": int(y_pred.sum()),

        "threshold": threshold,

        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "roc_auc_original": float(
            roc_auc_score(
                y_true, original_probabilities
            )
        ),

        "roc_auc_calibrated": float(
            roc_auc_score(
                y_true, calibrated_probabilities
            )
        ),

        "pr_auc_original": float(
            average_precision_score(
                y_true, original_probabilities
            )
        ),

        "pr_auc_calibrated": float(
            average_precision_score(
                y_true, calibrated_probabilities
            )
        ),

        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),

        "test_data_used_for_tuning": False
    }

    # --------------------------------------------------------
    # 5. Print results
    # --------------------------------------------------------

    print("\nFINAL TEST METRICS")
    print("-" * 55)

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 6. Save confusion matrix
    # --------------------------------------------------------

    confusion_df = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    plt.figure(figsize=(7, 6))

    plt.imshow(confusion_df.values)

    plt.colorbar(label="Customer Count")

    plt.xticks(
        [0, 1],
        confusion_df.columns,
        rotation=15
    )

    plt.yticks(
        [0, 1],
        confusion_df.index
    )

    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                str(confusion_df.iloc[i, j]),
                ha="center",
                va="center"
            )

    plt.title("NEXUS 2.0 - Final Test Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_final_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 7. Save individual test predictions
    # --------------------------------------------------------

    test_data["Predicted_Target"] = y_pred

    test_data["Decision_Threshold"] = threshold

    test_data.to_csv(
        OUTPUT_DIR / "final_test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # 8. Save JSON summary
    # --------------------------------------------------------

    with open(
        OUTPUT_DIR / "final_test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 9. Final report
    # --------------------------------------------------------

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nSTEP 29 COMPLETED")


if __name__ == "__main__":
    main()
