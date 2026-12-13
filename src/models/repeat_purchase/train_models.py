
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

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

from prepare_data import prepare_dataset
from xgboost import XGBClassifier


# =====================================================
# NEXUS 2.0 - STEP 16
# REPEAT PURCHASE MODEL TRAINING
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[3]

ARTIFACT_DIR = (
    BASE_DIR / "artifacts" / "models" / "repeat_purchase"
)

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def get_models(y_train):

    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)

    if positives == 0:
        raise ValueError("No positive labels in training data.")

    scale_pos_weight = negatives / positives

    return {

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }


def calculate_metrics(y_true, probabilities, threshold=0.5):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Accuracy": accuracy_score(
            y_true, predictions
        )
    }


def find_best_threshold(y_true, probabilities):

    thresholds = np.arange(0.01, 0.91, 0.01)

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        results.append((score, threshold))

    best_f1, best_threshold = max(results)

    return float(best_threshold), float(best_f1)


def main():

    print("=" * 60)
    print("NEXUS 2.0 - REPEAT PURCHASE MODEL TRAINING")
    print("=" * 60)

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = prepare_dataset()

    print("\nTRAINING RECORDS:", len(X_train))
    print("VALIDATION RECORDS:", len(X_val))
    print("TEST RECORDS:", len(X_test))

    models = get_models(y_train)

    comparison = []
    trained_models = {}

    # Model training and validation
    for name, model in models.items():

        print("\n" + "-" * 60)
        print("TRAINING:", name)
        print("-" * 60)

        model.fit(X_train, y_train)

        val_probabilities = model.predict_proba(
            X_val
        )[:, 1]

        metrics = calculate_metrics(
            y_val,
            val_probabilities
        )

        metrics["Model"] = name

        comparison.append(metrics)
        trained_models[name] = model

        for metric, value in metrics.items():
            if metric != "Model":
                print(f"{metric}: {value:.4f}")

    # Compare models using validation PR-AUC
    comparison_df = pd.DataFrame(comparison)

    comparison_df = comparison_df.sort_values(
        "PR_AUC",
        ascending=False
    )

    comparison_df.to_csv(
        ARTIFACT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(comparison_df.to_string(index=False))

    best_model_name = comparison_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    print("\nSELECTED MODEL:", best_model_name)

    # Threshold selection using validation data
    val_probabilities = best_model.predict_proba(
        X_val
    )[:, 1]

    best_threshold, validation_f1 = find_best_threshold(
        y_val,
        val_probabilities
    )

    print("\nSELECTED THRESHOLD:", best_threshold)
    print("VALIDATION F1:", round(validation_f1, 4))

    # Final test evaluation
    test_probabilities = best_model.predict_proba(
        X_test
    )[:, 1]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        threshold=best_threshold
    )

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    print("\nFINAL TEST RESULTS")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, test_predictions))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0
    ))

    # Save model and results
    joblib.dump(
        best_model,
        ARTIFACT_DIR / "best_repeat_purchase_model.joblib"
    )

    results = {
        "selected_model": best_model_name,
        "decision_threshold": best_threshold,
        "validation_f1": validation_f1,
        "test_metrics": test_metrics
    }

    with open(
        ARTIFACT_DIR / "model_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nMODEL SAVED SUCCESSFULLY")
    print("OUTPUT:", ARTIFACT_DIR)
    print("\nSTEP 16 COMPLETED")


if __name__ == "__main__":
    main()
