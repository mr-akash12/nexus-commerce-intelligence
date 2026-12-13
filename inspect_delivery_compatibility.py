import joblib
from pathlib import Path

base = Path("artifacts/delivery_delay")

model = joblib.load(
    base / "models" / "best_delivery_delay_model.joblib"
)

preprocessor = joblib.load(
    base / "prepared" / "preprocessor.joblib"
)

print("MODEL TYPE:", type(model).__name__)
print("PREPROCESSOR TYPE:", type(preprocessor).__name__)

print("MODEL INPUT FEATURES:",
      getattr(model, "n_features_in_", "Not available"))

print("MODEL CLASSES:",
      getattr(model, "classes_", "Not available"))

print("PREPROCESSOR INPUT FEATURES:",
      getattr(preprocessor, "n_features_in_", "Not available"))

print("PREPROCESSOR OUTPUT FEATURES:",
      getattr(preprocessor, "get_feature_names_out", lambda: [])().shape[0])

