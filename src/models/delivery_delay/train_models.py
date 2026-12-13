
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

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

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "delivery_delay"
    / "prepared"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "delivery_delay"
    / "models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

THRESHOLD = 0.50


# ============================================================
# 2. LOAD PREPARED DATA
# ============================================================

def load_prepared_data():

    print("=" * 70)
    print("NEXUS 2.0 - DELIVERY DELAY MODEL TRAINING")
    print("=" * 70)

    required_files = [
        "X_train.npz",
        "X_validation.npz",
        "y_train.csv",
        "y_validation.csv"
    ]

    for filename in required_files:

        if not (DATA_DIR / filename).exists():
            raise FileNotFoundError(
                f"Required file missing: {filename}"
            )

    X_train = load_npz(DATA_DIR / "X_train.npz")

    X_validation = load_npz(
        DATA_DIR / "X_validation.npz"
    )

    y_train = pd.read_csv(
        DATA_DIR / "y_train.csv"
    )["target"].values

    y_validation = pd.read_csv(
        DATA_DIR / "y_validation.csv"
    )["target"].values

    print("\nDATASET INFORMATION")
    print("-" * 50)

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)

    print(
        "Training positive rate:",
        round(y_train.mean() * 100, 2), "%"
    )

    print(
        "Validation positive rate:",
        round(y_validation.mean() * 100, 2), "%"
    )

    return (
        X_train,
        X_validation,
        y_train,
        y_validation
    )


# ============================================================
# 3. DEFINE MODELS
# ============================================================

def build_models(y_train):

    print("\n1. BUILDING MODELS")
    print("-" * 50)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = (
        negative_count / positive_count
    )

    print(
        "XGBoost scale_pos_weight:",
        round(scale_pos_weight, 2)
    )

    models = {

        "Logistic_Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE
        ),

        "Random_Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    }

    try:

        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE
        )

    except ImportError:

        print(
            "\nXGBoost is not installed. "
            "Install it using: python -m pip install xgboost"
        )

    for name in models:
        print("Model:", name)

    return models


# ============================================================
# 4. EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    X,
    y,
    model_name,
    dataset_name
):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    metrics = {

        "model": model_name,

        "dataset": dataset_name,

        "PR_AUC": average_precision_score(
            y,
            probabilities
        ),

        "ROC_AUC": roc_auc_score(
            y,
            probabilities
        ),

        "precision": precision_score(
            y,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y,
            predictions,
            zero_division=0
        ),

        "accuracy": accuracy_score(
            y,
            predictions
        )
    }

    return metrics, probabilities, predictions


# ============================================================
# 5. TRAIN AND COMPARE MODELS
# ============================================================

def train_and_compare(
    models,
    X_train,
    X_validation,
    y_train,
    y_validation
):

    print("\n2. MODEL TRAINING AND VALIDATION")
    print("-" * 50)

    results = []
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(
            X_train,
            y_train
        )

        metrics, probabilities, predictions = (
            evaluate_model(
                model,
                X_validation,
                y_validation,
                name,
                "validation"
            )
        )

        results.append(metrics)

        trained_models[name] = model

        print("\nValidation metrics:")

        for metric, value in metrics.items():

            if isinstance(value, (float, np.floating)):
                print(f"{metric}: {value:.6f}")

        print("\nConfusion matrix:")

        print(
            confusion_matrix(
                y_validation,
                predictions
            )
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "PR_AUC",
        ascending=False
    ).reset_index(drop=True)

    print("\nMODEL COMPARISON")
    print("-" * 70)

    print(
        results_df.to_string(index=False)
    )

    results_df.to_csv(
        OUTPUT_DIR / "validation_model_comparison.csv",
        index=False
    )

    return results_df, trained_models


# ============================================================
# 6. SELECT BEST MODEL
# ============================================================

def select_best_model(
    results_df,
    trained_models,
    X_validation,
    y_validation
):

    print("\n3. MODEL SELECTION")
    print("-" * 50)

    best_model_name = results_df.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    print("Selected model:", best_model_name)

    print(
        "Validation PR-AUC:",
        round(
            results_df.iloc[0]["PR_AUC"],
            6
        )
    )

    metrics, probabilities, predictions = (
        evaluate_model(
            best_model,
            X_validation,
            y_validation,
            best_model_name,
            "validation"
        )
    )

    print("\nVALIDATION CLASSIFICATION REPORT")

    print(
        classification_report(
            y_validation,
            predictions,
            target_names=["On Time", "Late"],
            zero_division=0
        )
    )

    print("Validation confusion matrix:")

    print(
        confusion_matrix(
            y_validation,
            predictions
        )
    )

    return best_model_name, best_model, metrics


# ============================================================
# 7. SAVE BEST MODEL
# ============================================================

def save_best_model(
    model_name,
    model,
    metrics
):

    print("\n4. SAVING BEST MODEL")
    print("-" * 50)

    model_path = (
        OUTPUT_DIR / "best_delivery_delay_model.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    metadata = {

        "project": "NEXUS 2.0",

        "task": "Delivery Delay Prediction",

        "selected_model": model_name,

        "selection_metric": "Validation PR-AUC",

        "validation_metrics": {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        },

        "classification_threshold": THRESHOLD,

        "random_state": RANDOM_STATE,

        "status": "Research candidate - not production approved",

        "test_data_used_for_selection": False
    }

    with open(
        OUTPUT_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("Model saved:", model_path)

    print(
        "Metadata saved:",
        OUTPUT_DIR / "model_metadata.json"
    )


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    (
        X_train,
        X_validation,
        y_train,
        y_validation
    ) = load_prepared_data()

    models = build_models(y_train)

    results_df, trained_models = train_and_compare(
        models,
        X_train,
        X_validation,
        y_train,
        y_validation
    )

    best_model_name, best_model, best_metrics = (
        select_best_model(
            results_df,
            trained_models,
            X_validation,
            y_validation
        )
    )

    save_best_model(
        best_model_name,
        best_model,
        best_metrics
    )

    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    print("Best model:", best_model_name)

    print(
        "Best validation PR-AUC:",
        round(best_metrics["PR_AUC"], 6)
    )


if __name__ == "__main__":
    main()
