
import json
from pathlib import Path

import pandas as pd


# ============================================================
# NEXUS 2.0
# STEP 23: ORIGINAL VS ENGINEERED MODEL COMPARISON
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

ORIGINAL_DIR = (
    BASE_DIR / "artifacts" / "models" / "repeat_purchase"
)

ENGINEERED_DIR = (
    BASE_DIR / "artifacts" / "models"
    / "repeat_purchase_engineered"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "model_comparison"
    / "repeat_purchase"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required results file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_comparison_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Comparison CSV not found: {path}"
        )

    return pd.read_csv(path)


def main():

    print("=" * 70)
    print("NEXUS 2.0 - ORIGINAL VS ENGINEERED MODEL COMPARISON")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load saved results
    # --------------------------------------------------------

    original_results = load_json(
        ORIGINAL_DIR / "model_results.json"
    )

    engineered_results = load_json(
        ENGINEERED_DIR / "engineered_model_results.json"
    )

    original_comparison = load_comparison_csv(
        ORIGINAL_DIR / "model_comparison.csv"
    )

    engineered_comparison = load_comparison_csv(
        ENGINEERED_DIR / "engineered_model_comparison.csv"
    )

    # --------------------------------------------------------
    # 2. Compare final selected models
    # --------------------------------------------------------

    original_metrics = original_results["test_metrics"]
    engineered_metrics = engineered_results["test_metrics"]

    metric_names = [
        "PR_AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1",
        "Accuracy"
    ]

    comparison_rows = []

    for metric in metric_names:

        original_value = original_metrics[metric]
        engineered_value = engineered_metrics[metric]

        difference = engineered_value - original_value

        comparison_rows.append({
            "Metric": metric,
            "Original_Model": original_value,
            "Engineered_Model": engineered_value,
            "Difference": difference,
            "Improvement_Percent": (
                difference / abs(original_value) * 100
                if original_value != 0 else None
            )
        })

    final_comparison = pd.DataFrame(comparison_rows)

    # --------------------------------------------------------
    # 3. Save final test comparison
    # --------------------------------------------------------

    final_comparison.to_csv(
        OUTPUT_DIR / "final_model_comparison.csv",
        index=False
    )

    print("\nFINAL TEST COMPARISON")
    print(final_comparison.to_string(index=False))

    # --------------------------------------------------------
    # 4. Compare validation model selection
    # --------------------------------------------------------

    validation_comparison = pd.DataFrame({

        "Original_Model": original_comparison["Model"],

        "Original_Validation_PR_AUC":
            original_comparison["PR_AUC"]

    })

    engineered_validation = engineered_comparison[
        ["Model", "PR_AUC"]
    ].rename(columns={
        "Model": "Engineered_Model",
        "PR_AUC": "Engineered_Validation_PR_AUC"
    })

    validation_comparison.to_csv(
        OUTPUT_DIR / "original_validation_comparison.csv",
        index=False
    )

    engineered_validation.to_csv(
        OUTPUT_DIR / "engineered_validation_comparison.csv",
        index=False
    )

    print("\nORIGINAL VALIDATION RESULTS")
    print(original_comparison.to_string(index=False))

    print("\nENGINEERED VALIDATION RESULTS")
    print(engineered_comparison.to_string(index=False))

    # --------------------------------------------------------
    # 5. Selected model summary
    # --------------------------------------------------------

    summary = {
        "original_model": original_results["selected_model"],
        "engineered_model": engineered_results["selected_model"],
        "original_feature_count": 6,
        "engineered_feature_count": engineered_results["feature_count"],
        "original_threshold": original_results["decision_threshold"],
        "engineered_threshold": engineered_results["decision_threshold"],
        "original_test_metrics": original_metrics,
        "engineered_test_metrics": engineered_metrics
    }

    with open(
        OUTPUT_DIR / "model_comparison_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # 6. Determine whether improvement is consistent
    # --------------------------------------------------------

    original_pr = original_metrics["PR_AUC"]
    engineered_pr = engineered_metrics["PR_AUC"]

    original_f1 = original_metrics["F1"]
    engineered_f1 = engineered_metrics["F1"]

    print("\nFINAL MODEL DECISION")

    if engineered_pr > original_pr and engineered_f1 > original_f1:
        print(
            "Engineered model improved both test PR-AUC and F1."
        )
    elif engineered_pr > original_pr or engineered_f1 > original_f1:
        print(
            "Mixed result: engineered model improved some metrics, "
            "but not all."
        )
    else:
        print(
            "Engineered model did not improve test PR-AUC or F1."
        )

    print("\nORIGINAL SELECTED MODEL:",
          original_results["selected_model"])

    print("ENGINEERED SELECTED MODEL:",
          engineered_results["selected_model"])

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nSTEP 23 COMPLETED")


if __name__ == "__main__":
    main()
