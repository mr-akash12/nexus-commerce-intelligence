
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
    accuracy_score
)

from xgboost import XGBClassifier


# ============================================================
# NEXUS 2.0
# STEP 22: ENGINEERED FEATURE MODEL TRAINING
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = (
    BASE_DIR / "artifacts" / "features"
    / "repeat_purchase" / "repeat_purchase_engineered.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "models"
    / "repeat_purchase_engineered"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "orders_30d",
    "orders_90d",
    "orders_180d",
    "days_since_last_order",
    "historical_revenue_180d",
    "average_order_value_180d",
    "purchase_frequency_ratio",
    "recent_purchase_intensity",
    "purchase_recency_score",
    "recent_activity_flag",
    "repeat_history_flag",
    "customer_activity_score",
    "revenue_per_order",
    "revenue_activity_ratio"
]

TARGET = "target"


def load_and_split_data():

    print("\nLoading engineered dataset...")

    df = pd.read_csv(DATA_PATH)

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"]
    )

    if df[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(df[FEATURES].to_numpy()).all():
        raise ValueError("Infinite feature values detected.")

    train = df[
        df["snapshot_date"] <= "2017-12-03"
    ].copy()

    validation = df[
        df["snapshot_date"] == "2018-03-03"
    ].copy()

    test = df[
        df["snapshot_date"] == "2018-07-03"
    ].copy()

    splits = {
        "TRAIN": train,
        "VALIDATION": validation,
        "TEST": test
    }

    for name, data in splits.items():

        if data.empty or data[TARGET].nunique() != 2:
            raise ValueError(
                f"{name} split must contain both classes."
            )

        print(
            f"{name}: {len(data)} records | "
            f"Positive: {int(data[TARGET].sum())} | "
            f"Rate: {data[TARGET].mean() * 100:.3f}%"
        )

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_models(y_train):

    positive = int(y_train.sum())
    negative = int(len(y_train) - positive)

    scale_pos_weight = negative / positive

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


def select_threshold(y_true, probabilities):

    thresholds = np.arange(0.01, 0.91, 0.01)

    results = []

    for threshold in thresholds:

        metrics = calculate_metrics(
            y_true,
            probabilities,
            threshold
        )

        results.append((
            metrics["F1"],
            threshold
        ))

    best_f1, best_threshold = max(results)

    return float(best_threshold), float(best_f1)


def main():

    print("=" * 65)
    print("NEXUS 2.0 - ENGINEERED FEATURE MODEL TRAINING")
    print("=" * 65)

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = load_and_split_data()

    print("\nNumber of features:", len(FEATURES))

    models = build_models(y_train)

    trained_models = {}
    comparison = []

    # --------------------------------------------------------
    # Train and validate models
    # --------------------------------------------------------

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

        for key, value in metrics.items():

            if key != "Model":
                print(f"{key}: {value:.4f}")

    # --------------------------------------------------------
    # Compare validation results
    # --------------------------------------------------------

    comparison_df = pd.DataFrame(comparison)

    comparison_df = comparison_df.sort_values(
        "PR_AUC",
        ascending=False
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "engineered_model_comparison.csv",
        index=False
    )

    print("\nENGINEERED MODEL COMPARISON")
    print(comparison_df.to_string(index=False))

    best_name = comparison_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    print("\nSELECTED MODEL:", best_name)

    # --------------------------------------------------------
    # Select threshold on validation data
    # --------------------------------------------------------

    val_probabilities = best_model.predict_proba(
        X_val
    )[:, 1]

    threshold, validation_f1 = select_threshold(
        y_val,
        val_probabilities
    )

    print("\nVALIDATION THRESHOLD:", threshold)
    print("VALIDATION F1:", round(validation_f1, 4))

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    test_probabilities = best_model.predict_proba(
        X_test
    )[:, 1]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        threshold
    )

    print("\nFINAL TEST RESULTS")

    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}")

    # --------------------------------------------------------
    # Save model and results
    # --------------------------------------------------------

    joblib.dump(
        best_model,
        OUTPUT_DIR / "best_engineered_model.joblib"
    )

    results = {
        "selected_model": best_name,
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "decision_threshold": threshold,
        "validation_f1": validation_f1,
        "test_metrics": test_metrics
    }

    with open(
        OUTPUT_DIR / "engineered_model_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nMODEL SAVED SUCCESSFULLY")
    print("Output directory:", OUTPUT_DIR)

    print("\nSTEP 22 COMPLETED")


if __name__ == "__main__":
    main()
