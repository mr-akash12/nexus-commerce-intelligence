
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# NEXUS 2.0
# STEP 28: DECISION THRESHOLD OPTIMIZATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

INPUT_DIR = (
    BASE_DIR / "artifacts" / "calibration"
    / "repeat_purchase" / "platt_scaling"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "threshold_analysis"
    / "repeat_purchase"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_THRESHOLD = 0.5


def evaluate_threshold(y_true, probabilities, threshold):

    predictions = (
        np.asarray(probabilities) >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "precision": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "customers_selected": int(predictions.sum())
    }


def main():

    print("=" * 65)
    print("NEXUS 2.0 - DECISION THRESHOLD OPTIMIZATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load validation predictions only
    # --------------------------------------------------------

    validation_path = (
        INPUT_DIR / "validation_predictions.csv"
    )

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    validation_data = pd.read_csv(validation_path)

    required_columns = [
        "Calibrated_Probability",
        "Actual_Target"
    ]

    missing = (
        set(required_columns) - set(validation_data.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if validation_data[required_columns].isnull().any().any():
        raise ValueError(
            "Validation data contains missing values."
        )

    y_true = validation_data["Actual_Target"].to_numpy()

    probabilities = (
        validation_data["Calibrated_Probability"].to_numpy()
    )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability values found.")

    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    print("\nVALIDATION DATA")
    print("Records:", len(y_true))
    print("Positive customers:", int(y_true.sum()))
    print("Positive rate:", round(y_true.mean(), 6))

    # --------------------------------------------------------
    # 2. Calculate precision-recall curve
    # --------------------------------------------------------

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    # Precision and recall contain one extra endpoint.
    precision_values = precision[:-1]
    recall_values = recall[:-1]

    f1_values = (
        2 * precision_values * recall_values
        / (
            precision_values + recall_values + 1e-12
        )
    )

    if len(thresholds) == 0:
        raise ValueError(
            "No thresholds available for optimization."
        )

    best_index = int(np.argmax(f1_values))

    best_threshold = float(
        thresholds[best_index]
    )

    # --------------------------------------------------------
    # 3. Evaluate selected threshold
    # --------------------------------------------------------

    best_result = evaluate_threshold(
        y_true,
        probabilities,
        best_threshold
    )

    default_result = evaluate_threshold(
        y_true,
        probabilities,
        DEFAULT_THRESHOLD
    )

    print("\nBEST VALIDATION THRESHOLD")
    print("-" * 50)

    for key, value in best_result.items():
        print(f"{key}: {value}")

    print("\nDEFAULT THRESHOLD (0.5)")
    print("-" * 50)

    for key, value in default_result.items():
        print(f"{key}: {value}")

    # --------------------------------------------------------
    # 4. Save threshold comparison
    # --------------------------------------------------------

    threshold_results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision_values,
        "recall": recall_values,
        "f1_score": f1_values
    })

    threshold_results.to_csv(
        OUTPUT_DIR / "threshold_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # 5. Evaluate selected threshold and nearby thresholds
    # --------------------------------------------------------

    candidate_thresholds = sorted(set([
        best_threshold,
        0.01,
        0.02,
        0.05,
        0.10,
        0.20,
        0.30,
        0.50
    ]))

    candidate_results = []

    for threshold in candidate_thresholds:

        candidate_results.append(
            evaluate_threshold(
                y_true,
                probabilities,
                threshold
            )
        )

    candidate_df = pd.DataFrame(candidate_results)

    candidate_df.to_csv(
        OUTPUT_DIR / "threshold_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # 6. Plot precision, recall and F1
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        thresholds,
        precision_values,
        label="Precision"
    )

    plt.plot(
        thresholds,
        recall_values,
        label="Recall"
    )

    plt.plot(
        thresholds,
        f1_values,
        label="F1 Score"
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Best F1 Threshold: {best_threshold:.5f}"
    )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Metric Score")

    plt.title(
        "NEXUS 2.0 - Validation Threshold Optimization"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_threshold_optimization.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 7. Save selected threshold
    # --------------------------------------------------------

    summary = {
        "project": "NEXUS 2.0",
        "step": "28 - Decision Threshold Optimization",
        "optimization_metric": "Validation F1 Score",
        "selected_threshold": best_threshold,
        "validation_records": int(len(y_true)),
        "validation_positive_rate": float(y_true.mean()),
        "selected_threshold_metrics": best_result,
        "default_threshold_metrics": default_result,
        "test_data_used_for_threshold_selection": False,
        "note": (
            "Exploratory threshold. Calibrator and threshold "
            "were both fitted/selected using validation labels. "
            "Independent final evaluation is still required."
        )
    }

    with open(
        OUTPUT_DIR / "threshold_optimization_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 8. Final report
    # --------------------------------------------------------

    print("\nTHRESHOLD COMPARISON")
    print(candidate_df.to_string(index=False))

    print("\nSELECTED THRESHOLD:", round(best_threshold, 8))

    print("\nOUTPUT FILES")

    for file_path in sorted(OUTPUT_DIR.iterdir()):
        if file_path.is_file():
            print("-", file_path.name)

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nSTEP 28 COMPLETED")


if __name__ == "__main__":
    main()
