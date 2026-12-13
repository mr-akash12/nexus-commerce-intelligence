import json
import joblib
from pathlib import Path

base = Path("artifacts/delivery_delay")

model = joblib.load(base / "models" / "best_delivery_delay_model.joblib")
preprocessor = joblib.load(base / "prepared" / "preprocessor.joblib")

with open(base / "prepared" / "feature_names.json", encoding="utf-8") as f:
    feature_names = json.load(f)

print("\n--- MODEL TYPE ---")
print(type(model))

print("\n--- PREPROCESSOR TYPE ---")
print(type(preprocessor))

print("\n--- FEATURE COUNT ---")
print(len(feature_names))

print("\n--- FEATURE NAMES ---")
print(feature_names)

print("\n--- MODEL THRESHOLD ---")
with open(base / "models" / "optimal_threshold.json", encoding="utf-8") as f:
    print(json.load(f)["optimal_threshold"])
