import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.inspection import permutation_importance

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

BASE_DIR = ROOT_DIR / "artifacts" / "delivery_delay"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "prepared"
OUTPUT_DIR = BASE_DIR / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD MODEL AND TEST DATA
# --------------------------------------------------

print("\nNEXUS 2.0 - FEATURE IMPORTANCE ANALYSIS")
print("=" * 55)

model = joblib.load(
    MODEL_DIR / "best_delivery_delay_model.joblib"
)

X_test = load_npz(DATA_DIR / "X_test.npz")

y_df = pd.read_csv(DATA_DIR / "y_test.csv")

if y_df.shape[1] == 1:
    y_test = y_df.iloc[:, 0].astype(int).to_numpy()
else:
    candidates = ["is_late", "target", "late_delivery", "delivery_delay"]
    target_col = next(
        (c for c in candidates if c in y_df.columns),
        None
    )

    if target_col is None:
        raise ValueError(f"Target not identified: {list(y_df.columns)}")

    y_test = y_df[target_col].astype(int).to_numpy()

with open(DATA_DIR / "feature_names.json", "r") as f:
    feature_names = json.load(f)

if len(feature_names) != X_test.shape[1]:
    raise ValueError("Feature names and matrix columns do not match.")

# --------------------------------------------------
# 3. CREATE REPRODUCIBLE SAMPLE
# --------------------------------------------------

print("\nOriginal test shape:", X_test.shape)

rng = np.random.default_rng(42)

sample_size = min(3000, X_test.shape[0])

sample_indices = rng.choice(
    X_test.shape[0],
    size=sample_size,
    replace=False
)

X_sample_sparse = X_test[sample_indices]
y_sample = y_test[sample_indices]

# Convert only the sample to dense
X_sample = X_sample_sparse.toarray()

print("Sample shape:", X_sample.shape)
print("Sample late rate:", round(y_sample.mean() * 100, 2), "%")

# --------------------------------------------------
# 4. PERMUTATION IMPORTANCE
# --------------------------------------------------

print("\nCalculating permutation importance...")
print("Using 3,000 test observations and 3 repeats.")

importance = permutation_importance(
    model,
    X_sample,
    y_sample,
    scoring="average_precision",
    n_repeats=3,
    random_state=42,
    n_jobs=-1
)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False
)

output_path = OUTPUT_DIR / "permutation_feature_importance.csv"

importance_df.to_csv(output_path, index=False)

print("\nTOP 15 FEATURES")

print(
    importance_df.head(15).to_string(index=False)
)

print("\nSaved:", output_path)
print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED.")

