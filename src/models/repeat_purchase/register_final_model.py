
import json
import shutil
from pathlib import Path

import pandas as pd


# ============================================================
# NEXUS 2.0
# STEP 24: FINAL MODEL SELECTION & REGISTRY
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

ORIGINAL_DIR = (
    BASE_DIR / "artifacts" / "models" / "repeat_purchase"
)

ENGINEERED_DIR = (
    BASE_DIR / "artifacts" / "models"
    / "repeat_purchase_engineered"
)

REGISTRY_DIR = (
    BASE_DIR / "artifacts" / "model_registry"
    / "repeat_purchase"
)

REGISTRY_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("NEXUS 2.0 - FINAL MODEL REGISTRATION")
    print("=" * 65)

    # Load validation comparison
    original_comparison = pd.read_csv(
        ORIGINAL_DIR / "model_comparison.csv"
    )

    engineered_comparison = pd.read_csv(
        ENGINEERED_DIR / "engineered_model_comparison.csv"
    )

    original_results_path = (
        ORIGINAL_DIR / "model_results.json"
    )

    engineered_results_path = (
        ENGINEERED_DIR / "engineered_model_results.json"
    )

    with open(original_results_path, encoding="utf-8") as f:
        original_results = json.load(f)

    with open(engineered_results_path, encoding="utf-8") as f:
        engineered_results = json.load(f)

    # Select models using validation PR-AUC
    original_best = original_comparison.sort_values(
        "PR_AUC", ascending=False
    ).iloc[0]

    engineered_best = engineered_comparison.sort_values(
        "PR_AUC", ascending=False
    ).iloc[0]

    print("\nVALIDATION MODEL SELECTION")

    print(
        "Original best:",
        original_best["Model"],
        "| PR-AUC:",
        round(original_best["PR_AUC"], 6)
    )

    print(
        "Engineered best:",
        engineered_best["Model"],
        "| PR-AUC:",
        round(engineered_best["PR_AUC"], 6)
    )

    # Original model wins on validation PR-AUC
    if original_best["PR_AUC"] >= engineered_best["PR_AUC"]:

        selected_name = "Original Logistic Regression"

        source_model = (
            ORIGINAL_DIR / "best_repeat_purchase_model.joblib"
        )

        selected_results = original_results

        feature_count = 6

        feature_set = "Original six historical features"

    else:

        selected_name = "Engineered " + engineered_best["Model"]

        source_model = (
            ENGINEERED_DIR / "best_engineered_model.joblib"
        )

        selected_results = engineered_results

        feature_count = engineered_results["feature_count"]

        feature_set = "Fourteen engineered and original features"

    # Register selected model
    if not source_model.exists():
        raise FileNotFoundError(source_model)

    registered_model = (
        REGISTRY_DIR / "final_candidate.joblib"
    )

    shutil.copy2(
        source_model,
        registered_model
    )

    metadata = {
        "project": "NEXUS 2.0",
        "task": "90-day repeat purchase prediction",
        "model_name": selected_name,
        "selection_metric": "Validation PR-AUC",
        "validation_pr_auc": float(original_best["PR_AUC"])
        if selected_name == "Original Logistic Regression"
        else float(engineered_best["PR_AUC"]),
        "feature_count": feature_count,
        "feature_set": feature_set,
        "decision_threshold": selected_results["decision_threshold"],
        "validation_f1": selected_results["validation_f1"],
        "test_metrics": selected_results["test_metrics"],
        "model_status": "Research candidate - not production approved",
        "limitations": [
            "Severe class imbalance",
            "Low repeat-purchase recall",
            "Limited historical observation period",
            "Single validation and test snapshot dates",
            "Model requires further validation before deployment"
        ]
    }

    with open(
        REGISTRY_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4)

    # Generate model card
    model_card = f"""
# NEXUS 2.0 - Repeat Purchase Model Card

## Model Information
- Model: {selected_name}
- Task: 90-day repeat purchase prediction
- Status: Research candidate - not production approved
- Feature count: {feature_count}
- Selection criterion: Validation PR-AUC

## Validation Performance
- PR-AUC: {metadata['validation_pr_auc']:.6f}
- Validation F1: {metadata['validation_f1']:.6f}

## Test Performance
"""

    for metric, value in metadata["test_metrics"].items():
        model_card += f"- {metric}: {value:.6f}\n"

    model_card += "\n## Limitations\n"

    for limitation in metadata["limitations"]:
        model_card += f"- {limitation}\n"

    model_card += (
        "\n## Intended Use\n"
        "Research and portfolio evaluation only. "
        "Not approved for automated customer targeting.\n"
    )

    with open(
        REGISTRY_DIR / "MODEL_CARD.md",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(model_card)

    print("\nSELECTED MODEL:", selected_name)
    print("MODEL STATUS:", metadata["model_status"])
    print("\nREGISTERED MODEL:", registered_model)
    print("\nMODEL REGISTRY COMPLETED")


if __name__ == "__main__":
    main()
