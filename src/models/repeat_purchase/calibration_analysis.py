
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from prepare_data import prepare_dataset


# ============================================================
# NEXUS 2.0
# STEP 25: PROBABILITY CALIBRATION & RELIABILITY
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    BASE_DIR / "artifacts" / "model_registry"
    / "repeat_purchase" / "final_candidate.joblib"
)

METADATA_PATH = (
    BASE_DIR / "artifacts" / "model_registry"
    / "repeat_purchase" / "model_metadata.json"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "calibration"
    / "repeat_purchase"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("NEXUS 2.0 - CALIBRATION & RELIABILITY ANALYSIS")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load registered model
    # --------------------------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, encoding="utf-8") as file:
        metadata = json.load(file)

    print("\nRegistered model:", metadata["model_name"])

    # --------------------------------------------------------
    # 2. Load validation and test data
    # --------------------------------------------------------

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = prepare_dataset()

    print("\nDATASET SHAPES")
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    # --------------------------------------------------------
    # 3. Generate probabilities
    # --------------------------------------------------------

    val_probabilities = model.predict_proba(X_val)[:, 1]

    test_probabilities = model.predict_proba(X_test)[:, 1]

    # --------------------------------------------------------
    # 4. Calculate Brier scores
    # --------------------------------------------------------

    val_brier = brier_score_loss(
        y_val,
        val_probabilities
    )

    test_brier = brier_score_loss(
        y_test,
        test_probabilities
    )

    # Baseline: predict the positive rate for every record
    val_baseline_probability = np.full(
        len(y_val),
        y_val.mean()
    )

    test_baseline_probability = np.full(
        len(y_test),
        y_test.mean()
    )

    val_baseline_brier = brier_score_loss(
        y_val,
        val_baseline_probability
    )

    test_baseline_brier = brier_score_loss(
        y_test,
        test_baseline_probability
    )

    print("\nBRIER SCORE")
    print("Validation Model:", round(val_brier, 6))
    print("Validation Baseline:", round(val_baseline_brier, 6))
    print("Test Model:", round(test_brier, 6))
    print("Test Baseline:", round(test_baseline_brier, 6))

    # --------------------------------------------------------
    # 5. Generate validation calibration curve
    # --------------------------------------------------------

    val_fraction, val_mean_probability = calibration_curve(
        y_val,
        val_probabilities,
        n_bins=10,
        strategy="quantile"
    )

    calibration_df = pd.DataFrame({
        "Mean_Predicted_Probability": val_mean_probability,
        "Actual_Positive_Rate": val_fraction
    })

    calibration_df.to_csv(
        OUTPUT_DIR / "validation_calibration.csv",
        index=False
    )

    # --------------------------------------------------------
    # 6. Generate test calibration curve
    # --------------------------------------------------------

    test_fraction, test_mean_probability = calibration_curve(
        y_test,
        test_probabilities,
        n_bins=10,
        strategy="quantile"
    )

    test_calibration_df = pd.DataFrame({
        "Mean_Predicted_Probability": test_mean_probability,
        "Actual_Positive_Rate": test_fraction
    })

    test_calibration_df.to_csv(
        OUTPUT_DIR / "test_calibration.csv",
        index=False
    )

    # --------------------------------------------------------
    # 7. Plot reliability diagram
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
        label="Validation"
    )

    plt.plot(
        test_mean_probability,
        test_fraction,
        marker="s",
        label="Test"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Repeat Purchase Rate")

    plt.title(
        "NEXUS 2.0 - Probability Reliability Diagram"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_reliability_diagram.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 8. Save probability distribution
    # --------------------------------------------------------

    # Validation and test have different row counts.
    # pd.concat aligns both Series by index and fills
    # remaining rows with NaN.

    probability_df = pd.concat(
        [
            pd.Series(
                val_probabilities,
                name="Validation_Probability"
            ),
            pd.Series(
                test_probabilities,
                name="Test_Probability"
            )
        ],
        axis=1
    )

    probability_df.to_csv(
        OUTPUT_DIR / "predicted_probabilities.csv",
        index=False
    )

    # --------------------------------------------------------
    # 9. Save calibration summary
    # --------------------------------------------------------

    summary = {
        "model": metadata["model_name"],

        "validation_brier_score": float(val_brier),
        "test_brier_score": float(test_brier),

        "validation_baseline_brier_score": float(
            val_baseline_brier
        ),

        "test_baseline_brier_score": float(
            test_baseline_brier
        ),

        "validation_positive_rate": float(y_val.mean()),
        "test_positive_rate": float(y_test.mean()),

        "validation_records": int(len(y_val)),
        "test_records": int(len(y_test)),

        "calibration_method": (
            "Diagnostic only; no recalibration fitted"
        )
    }

    with open(
        OUTPUT_DIR / "calibration_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 10. Final report
    # --------------------------------------------------------

    print("\nPOSITIVE CLASS RATE")
    print("Validation:", round(y_val.mean(), 6))
    print("Test:", round(y_test.mean(), 6))

    print("\nCALIBRATION OUTPUT FILES")

    for file_path in sorted(OUTPUT_DIR.iterdir()):
        if file_path.is_file():
            print("-", file_path.name)

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nSTEP 25 COMPLETED")


if __name__ == "__main__":
    main()
