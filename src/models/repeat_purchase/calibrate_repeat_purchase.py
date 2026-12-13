
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    average_precision_score
)

from prepare_data import prepare_dataset


# ============================================================
# NEXUS 2.0
# STEP 26: PLATT SCALING / SIGMOID CALIBRATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    BASE_DIR / "artifacts" / "model_registry"
    / "repeat_purchase" / "final_candidate.joblib"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "calibration"
    / "repeat_purchase" / "platt_scaling"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_model_scores(model, X):
    """
    Get decision scores from the registered model.
    Fall back to logit-transformed probabilities if needed.
    """

    if hasattr(model, "decision_function"):
        return model.decision_function(X).reshape(-1, 1)

    probabilities = model.predict_proba(X)[:, 1]

    probabilities = np.clip(
        probabilities,
        1e-8,
        1 - 1e-8
    )

    scores = np.log(
        probabilities / (1 - probabilities)
    )

    return scores.reshape(-1, 1)


def calculate_metrics(y_true, probabilities):

    return {
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        )
    }


def main():

    print("=" * 65)
    print("NEXUS 2.0 - PLATT SCALING CALIBRATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load original registered model
    # --------------------------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    original_model = joblib.load(MODEL_PATH)

    print("\nOriginal model loaded successfully.")

    # --------------------------------------------------------
    # 2. Load chronological datasets
    # --------------------------------------------------------

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = prepare_dataset()

    print("\nVALIDATION RECORDS:", len(y_val))
    print("TEST RECORDS:", len(y_test))

    # --------------------------------------------------------
    # 3. Generate model decision scores
    # --------------------------------------------------------

    val_scores = get_model_scores(
        original_model,
        X_val
    )

    test_scores = get_model_scores(
        original_model,
        X_test
    )

    # --------------------------------------------------------
    # 4. Fit Platt Scaling on validation only
    # --------------------------------------------------------

    print("\nFITTING SIGMOID CALIBRATOR")

    calibrator = LogisticRegression(
        solver="lbfgs",
        C=1e6,
        max_iter=1000,
        random_state=42
    )

    calibrator.fit(
        val_scores,
        y_val
    )

    print("Calibrator fitted using validation data only.")

    # --------------------------------------------------------
    # 5. Generate calibrated probabilities
    # --------------------------------------------------------

    val_calibrated = calibrator.predict_proba(
        val_scores
    )[:, 1]

    test_calibrated = calibrator.predict_proba(
        test_scores
    )[:, 1]

    # --------------------------------------------------------
    # 6. Compare original and calibrated probabilities
    # --------------------------------------------------------

    val_original = original_model.predict_proba(
        X_val
    )[:, 1]

    test_original = original_model.predict_proba(
        X_test
    )[:, 1]

    # --------------------------------------------------------
    # 7. Calculate evaluation metrics
    # --------------------------------------------------------

    val_original_metrics = calculate_metrics(
        y_val,
        val_original
    )

    val_calibrated_metrics = calculate_metrics(
        y_val,
        val_calibrated
    )

    test_original_metrics = calculate_metrics(
        y_test,
        test_original
    )

    test_calibrated_metrics = calculate_metrics(
        y_test,
        test_calibrated
    )

    print("\nVALIDATION RESULTS")
    print("-" * 50)

    print("Original Brier:",
          round(val_original_metrics["brier_score"], 6))

    print("Calibrated Brier:",
          round(val_calibrated_metrics["brier_score"], 6))

    print("\nTEST RESULTS")
    print("-" * 50)

    print("Original Brier:",
          round(test_original_metrics["brier_score"], 6))

    print("Calibrated Brier:",
          round(test_calibrated_metrics["brier_score"], 6))

    print("\nTEST ROC-AUC")
    print("Original:",
          round(test_original_metrics["roc_auc"], 6))

    print("Calibrated:",
          round(test_calibrated_metrics["roc_auc"], 6))

    print("\nTEST PR-AUC")
    print("Original:",
          round(test_original_metrics["pr_auc"], 6))

    print("Calibrated:",
          round(test_calibrated_metrics["pr_auc"], 6))

    # --------------------------------------------------------
    # 8. Save calibration curves
    # --------------------------------------------------------

    val_fraction, val_mean_probability = calibration_curve(
        y_val,
        val_calibrated,
        n_bins=10,
        strategy="quantile"
    )

    test_fraction, test_mean_probability = calibration_curve(
        y_test,
        test_calibrated,
        n_bins=10,
        strategy="quantile"
    )

    pd.DataFrame({
        "Mean_Predicted_Probability": val_mean_probability,
        "Actual_Positive_Rate": val_fraction
    }).to_csv(
        OUTPUT_DIR / "validation_calibrated_curve.csv",
        index=False
    )

    pd.DataFrame({
        "Mean_Predicted_Probability": test_mean_probability,
        "Actual_Positive_Rate": test_fraction
    }).to_csv(
        OUTPUT_DIR / "test_calibrated_curve.csv",
        index=False
    )

    # --------------------------------------------------------
    # 9. Plot reliability diagram
    # --------------------------------------------------------

    plt.figure(figsize=(9, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    plt.plot(
        val_mean_probability,
        val_fraction,
        marker="o",
        label="Validation - Calibrated"
    )

    plt.plot(
        test_mean_probability,
        test_fraction,
        marker="s",
        label="Test - Calibrated"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Repeat Purchase Rate")

    plt.title("NEXUS 2.0 - Platt Scaling Reliability Diagram")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_platt_reliability_diagram.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 10. Save probability predictions
    # --------------------------------------------------------

    validation_predictions = pd.DataFrame({
        "Original_Probability": val_original,
        "Calibrated_Probability": val_calibrated,
        "Actual_Target": np.asarray(y_val)
    })

    test_predictions = pd.DataFrame({
        "Original_Probability": test_original,
        "Calibrated_Probability": test_calibrated,
        "Actual_Target": np.asarray(y_test)
    })

    validation_predictions.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    test_predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # 11. Save calibrator separately
    # --------------------------------------------------------

    joblib.dump(
        calibrator,
        OUTPUT_DIR / "platt_calibrator.joblib"
    )

    # --------------------------------------------------------
    # 12. Save evaluation summary
    # --------------------------------------------------------

    summary = {
        "original_model": "Original Logistic Regression",
        "calibration_method": "Platt Scaling",
        "calibration_training_data": "Validation only",
        "test_data_used_for_fitting": False,

        "validation": {
            "original": val_original_metrics,
            "calibrated": val_calibrated_metrics
        },

        "test": {
            "original": test_original_metrics,
            "calibrated": test_calibrated_metrics
        }
    }

    with open(
        OUTPUT_DIR / "platt_calibration_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 13. Final report
    # --------------------------------------------------------

    print("\nOUTPUT FILES")

    for file_path in sorted(OUTPUT_DIR.iterdir()):
        if file_path.is_file():
            print("-", file_path.name)

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nSTEP 26 COMPLETED")


if __name__ == "__main__":
    main()
