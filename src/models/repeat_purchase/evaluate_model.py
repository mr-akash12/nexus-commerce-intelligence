
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve
)

from prepare_data import prepare_dataset


# ============================================================
# NEXUS 2.0
# STEP 19: MODEL PERFORMANCE EVALUATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    BASE_DIR / "artifacts" / "models" / "repeat_purchase"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "evaluation" / "repeat_purchase"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_repeat_purchase_model.joblib"
RESULT_PATH = MODEL_DIR / "model_results.json"

sns.set_theme(style="whitegrid")


def load_saved_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found: {MODEL_PATH}"
        )

    if not RESULT_PATH.exists():
        raise FileNotFoundError(
            f"Model results not found: {RESULT_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(RESULT_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)

    return model, results


def evaluate_model():

    print("=" * 65)
    print("NEXUS 2.0 - MODEL PERFORMANCE EVALUATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load model and test data
    # --------------------------------------------------------

    model, saved_results = load_saved_model()

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = prepare_dataset()

    threshold = saved_results["decision_threshold"]

    print("\nSelected model:", saved_results["selected_model"])
    print("Decision threshold:", threshold)

    print("\nTest records:", len(X_test))
    print("Test positive cases:", int(y_test.sum()))

    # --------------------------------------------------------
    # 2. Generate predictions
    # --------------------------------------------------------

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # --------------------------------------------------------
    # 3. Calculate evaluation metrics
    # --------------------------------------------------------

    metrics = {
        "PR_AUC": average_precision_score(
            y_test, probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y_test, probabilities
        ),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "Accuracy": accuracy_score(
            y_test, predictions
        )
    }

    print("\nFINAL TEST METRICS")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # --------------------------------------------------------
    # 4. Save classification report
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    with open(
        OUTPUT_DIR / "evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    # --------------------------------------------------------
    # 5. Confusion Matrix
    # --------------------------------------------------------

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Repeat", "Repeat"],
        yticklabels=["No Repeat", "Repeat"]
    )

    plt.title("Confusion Matrix - Repeat Purchase Model")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 6. Precision-Recall Curve
    # --------------------------------------------------------

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    baseline = y_test.mean()

    plt.figure(figsize=(9, 6))

    plt.plot(
        recall,
        precision,
        label=f"Model PR-AUC = {pr_auc:.4f}"
    )

    plt.axhline(
        baseline,
        linestyle="--",
        label=f"Baseline = {baseline:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "02_precision_recall_curve.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 7. ROC Curve
    # --------------------------------------------------------

    fpr, tpr, roc_thresholds = roc_curve(
        y_test,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {roc_auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "03_roc_curve.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 8. Actual vs Predicted Probability Distribution
    # --------------------------------------------------------

    probability_df = pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted_Probability": probabilities
    })

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=probability_df,
        x="Predicted_Probability",
        hue="Actual",
        bins=40,
        stat="density",
        common_norm=False,
        element="step"
    )

    plt.axvline(
        threshold,
        linestyle="--",
        label=f"Threshold = {threshold:.2f}"
    )

    plt.title("Predicted Probability Distribution")
    plt.xlabel("Predicted Repeat Purchase Probability")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "04_probability_distribution.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 9. Logistic Regression Feature Coefficients
    # --------------------------------------------------------

    classifier = model.named_steps["model"]

    coefficients = classifier.coef_[0]

    feature_importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Coefficient": coefficients,
        "Absolute_Coefficient": np.abs(coefficients)
    })

    feature_importance = feature_importance.sort_values(
        "Absolute_Coefficient",
        ascending=True
    )

    feature_importance.to_csv(
        OUTPUT_DIR / "feature_coefficients.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        feature_importance["Feature"],
        feature_importance["Coefficient"]
    )

    plt.axvline(0, linestyle="--")

    plt.title("Logistic Regression Feature Coefficients")
    plt.xlabel("Coefficient")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "05_feature_coefficients.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 10. Actual vs Predicted Counts
    # --------------------------------------------------------

    count_df = pd.DataFrame({
        "Category": ["Actual", "Actual", "Predicted", "Predicted"],
        "Class": [
            "No Repeat",
            "Repeat",
            "No Repeat",
            "Repeat"
        ],
        "Count": [
            int((y_test == 0).sum()),
            int((y_test == 1).sum()),
            int((predictions == 0).sum()),
            int((predictions == 1).sum())
        ]
    })

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=count_df,
        x="Category",
        y="Count",
        hue="Class"
    )

    plt.title("Actual vs Predicted Class Distribution")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "06_actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 11. Save prediction-level results
    # --------------------------------------------------------

    prediction_output = pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions,
        "Predicted_Probability": probabilities
    })

    prediction_output.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # 12. Final summary
    # --------------------------------------------------------

    print("\nFEATURE COEFFICIENTS")
    print(feature_importance.to_string(index=False))

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nALL EVALUATION FILES SAVED")
    print("Output directory:", OUTPUT_DIR)

    print("\nSTEP 19 COMPLETED")


if __name__ == "__main__":
    evaluate_model()
