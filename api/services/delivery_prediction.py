import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "delivery_delay"

MODEL_PATH = ARTIFACT_DIR / "models" / "best_delivery_delay_model.joblib"
PREPROCESSOR_PATH = ARTIFACT_DIR / "prepared" / "preprocessor.joblib"
THRESHOLD_PATH = ARTIFACT_DIR / "models" / "optimal_threshold.json"


model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

with open(THRESHOLD_PATH, encoding="utf-8") as file:
    threshold = float(json.load(file)["optimal_threshold"])


def predict_delivery_delay(features: dict):

    input_df = pd.DataFrame([features])

    transformed = preprocessor.transform(input_df)

    probability = float(model.predict_proba(transformed)[0, 1])

    prediction = int(probability >= threshold)

    return {
        "delay_probability": round(probability, 4),
        "prediction": prediction,
        "risk_level": "High" if prediction == 1 else "Low",
        "classification_threshold": threshold,
        "model_status": "Research candidate - not production approved"
    }
