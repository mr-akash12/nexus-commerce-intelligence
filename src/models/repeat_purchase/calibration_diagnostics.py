
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import brier_score_loss


# ============================================================
# NEXUS 2.0
# STEP 27: CALIBRATION DIAGNOSTICS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

INPUT_DIR = (
    BASE_DIR / "artifacts" / "calibration"
    / "repeat_purchase" / "platt_scaling"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "calibration"
    / "repeat_purchase" / "diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_BINS = 10


# ------------------------------------------------------------
# 1. Expected Calibration Error and Maximum Calibration Error
# ------------------------------------------------------------

def calculate_calibration_metrics(y_true, probabilities):

    data = pd.DataFrame({
        "actual": np.asarray(y_true),
        "probability": np.asarray(probabilities)
    })

    # Quantile bins with approximately equal record counts.
    # Ranking first handles tied probability values safely.
    data["bin"] = pd.qcut(
        data["probability"].rank(method="first"),
        q=N_BINS,
        labels=False,
        duplicates="drop"
    )

    bin_results = (
        data.groupby("bin", observed=True)
        .agg(
            record_count=("actual", "size"),
            positive_count=("actual", "sum"),
            mean_predicted_probability=("probability", "mean"),
            actual_positive_rate=("actual", "mean")
        )
        .reset_index()
    )

    bin_results["absolute_calibration_error"] = (
        bin_results["mean_predicted_probability"]
        - bin_results["actual_positive_rate"]
    ).abs()

    total_records = len(data)

    ece = (
        bin_results["record_count"]
        * bin_results["absolute_calibration_error"]
    ).sum() / total_records

    mce = bin_results["absolute_calibration_error"].max()

    return float(ece), float(mce), bin_results


# ------------------------------------------------------------
# 2. Brier Skill Score
# ------------------------------------------------------------

def calculate_brier_skill_score(
    y_true,
    probabilities,
    baseline_probability
):

    model_brier = brier_score_loss(
        y_true,
        probabilities
    )

    baseline_predictions = np.full(
        len(y_true),
        baseline_probability
    )

    baseline_brier = brier_score_loss(
        y_true,
        baseline_predictions
    )

    if baseline_brier == 0:
        skill_score = np.nan
    else:
        skill_score = 1 - (
            model_brier / baseline_brier
        )

    return {
        "model_brier": float(model_brier),
        "baseline_brier": float(baseline_brier),
        "brier_skill_score": float(skill_score)
    }


# ------------------------------------------------------------
# 3. Analyse one dataset
# ------------------------------------------------------------

def analyse_dataset(
    dataset_name,
    predictions,
    baseline_probability
):

    y_true = predictions["Actual_Target"].to_numpy()

    original_probabilities = (
        predictions["Original_Probability"].to_numpy()
    )

    calibrated_probabilities = (
        predictions["Calibrated_Probability"].to_numpy()
    )

    original_ece, original_mce, original_bins = (
        calculate_calibration_metrics(
            y_true,
            original_probabilities
        )
    )

    calibrated_ece, calibrated_mce, calibrated_bins = (
        calculate_calibration_metrics(
            y_true,
            calibrated_probabilities
        )
    )

    original_brier = calculate_brier_skill_score(
        y_true,
        original_probabilities,
        baseline_probability
    )

    calibrated_brier = calculate_brier_skill_score(
        y_true,
        calibrated_probabilities,
        baseline_probability
    )

    original_bins.to_csv(
        OUTPUT_DIR / f"{dataset_name}_original_bins.csv",
        index=False
    )

    calibrated_bins.to_csv(
        OUTPUT_DIR / f"{dataset_name}_calibrated_bins.csv",
        index=False
    )

    results = {
        "records": int(len(y_true)),
        "positive_count": int(y_true.sum()),
        "actual_positive_rate": float(y_true.mean()),
        "baseline_probability": float(baseline_probability),

        "original": {
            "ece": original_ece,
            "mce": original_mce,
            **original_brier
        },

        "calibrated": {
            "ece": calibrated_ece,
            "mce": calibrated_mce,
            **calibrated_brier
        }
    }

    print(f"\n{dataset_name.upper()} DIAGNOSTICS")
    print("-" * 55)

    print("Records:", len(y_true))
    print("Positive records:", int(y_true.sum()))
    print("Actual positive rate:", round(y_true.mean(), 6))

    print("\nORIGINAL MODEL")
    print("ECE:", round(original_ece, 6))
    print("MCE:", round(original_mce, 6))
    print("Brier:", round(original_brier["model_brier"], 6))
    print("Brier Skill Score:",
          round(original_brier["brier_skill_score"], 6))

    print("\nPLATT CALIBRATED MODEL")
    print("ECE:", round(calibrated_ece, 6))
    print("MCE:", round(calibrated_mce, 6))
    print("Brier:", round(calibrated_brier["model_brier"], 6))
    print("Brier Skill Score:",
          round(calibrated_brier["brier_skill_score"], 6))

    return results, original_bins, calibrated_bins


# ------------------------------------------------------------
# 4. Main
# ------------------------------------------------------------

def main():

    print("=" * 65)
    print("NEXUS 2.0 - CALIBRATION DIAGNOSTICS")
    print("=" * 65)

    validation_path = INPUT_DIR / "validation_predictions.csv"
    test_path = INPUT_DIR / "test_predictions.csv"

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    validation_data = pd.read_csv(validation_path)
    test_data = pd.read_csv(test_path)

    required_columns = [
        "Original_Probability",
        "Calibrated_Probability",
        "Actual_Target"
    ]

    for name, dataset in [
        ("Validation", validation_data),
        ("Test", test_data)
    ]:

        missing = set(required_columns) - set(dataset.columns)

        if missing:
            raise ValueError(
                f"{name} dataset missing columns: {missing}"
            )

        if dataset[required_columns].isnull().any().any():
            raise ValueError(
                f"{name} dataset contains missing values."
            )

        if not dataset["Calibrated_Probability"].between(
            0, 1
        ).all():
            raise ValueError(
                f"{name} calibrated probabilities outside [0, 1]."
            )

    # Use validation prevalence as the reference prediction.
    # This avoids using test labels to set the test baseline.
    validation_prevalence = float(
        validation_data["Actual_Target"].mean()
    )

    # --------------------------------------------------------
    # 5. Validation diagnostics
    # --------------------------------------------------------

    validation_results, val_original_bins, val_calibrated_bins = (
        analyse_dataset(
            "validation",
            validation_data,
            validation_prevalence
        )
    )

    # --------------------------------------------------------
    # 6. Test diagnostics
    # --------------------------------------------------------

    test_results, test_original_bins, test_calibrated_bins = (
        analyse_dataset(
            "test",
            test_data,
            validation_prevalence
        )
    )

    # --------------------------------------------------------
    # 7. Combined comparison
    # --------------------------------------------------------

    comparison_rows = []

    for dataset_name, results in [
        ("Validation", validation_results),
        ("Test", test_results)
    ]:

        for model_name in ["original", "calibrated"]:

            metrics = results[model_name]

            comparison_rows.append({
                "Dataset": dataset_name,
                "Model": model_name,
                "ECE": metrics["ece"],
                "MCE": metrics["mce"],
                "Brier_Score": metrics["model_brier"],
                "Baseline_Brier": metrics["baseline_brier"],
                "Brier_Skill_Score": metrics["brier_skill_score"]
            })

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_df.to_csv(
        OUTPUT_DIR / "calibration_metrics_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # 8. Plot calibrated reliability curves
    # --------------------------------------------------------

    plt.figure(figsize=(9, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    plt.plot(
        val_calibrated_bins["mean_predicted_probability"],
        val_calibrated_bins["actual_positive_rate"],
        marker="o",
        label="Validation - Calibrated"
    )

    plt.plot(
        test_calibrated_bins["mean_predicted_probability"],
        test_calibrated_bins["actual_positive_rate"],
        marker="s",
        label="Test - Calibrated"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Repeat Purchase Rate")

    plt.title(
        "NEXUS 2.0 - Calibration Diagnostics"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_calibration_diagnostics.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 9. Save final JSON report
    # --------------------------------------------------------

    summary = {
        "project": "NEXUS 2.0",
        "step": "27 - Calibration Diagnostics",
        "calibration_method": "Platt Scaling",
        "binning_strategy": "Quantile",
        "number_of_bins_requested": N_BINS,
        "test_baseline_reference": (
            "Validation positive rate; test labels not used "
            "to set baseline probability"
        ),
        "validation": validation_results,
        "test": test_results
    }

    with open(
        OUTPUT_DIR / "calibration_diagnostics_summary.json",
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

    print("\nFINAL COMPARISON")
    print(comparison_df.to_string(index=False))

    print("\nOUTPUT FILES")

    for file_path in sorted(OUTPUT_DIR.iterdir()):
        if file_path.is_file():
            print("-", file_path.name)

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nSTEP 27 COMPLETED")


if __name__ == "__main__":
    main()
