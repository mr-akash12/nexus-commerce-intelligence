
"""
NEXUS 2.0
Customer RFM Analytics
Module: Data Extraction and RFM Scoring
"""

import os
import pandas as pd
import numpy as np

from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# =====================================================
# SECTION 1: DATABASE CONNECTION
# =====================================================

load_dotenv()

DB_URL = os.getenv("DATABASE_URL")

if not DB_URL:
    raise ValueError("DATABASE_URL missing in .env file")

engine = create_engine(DB_URL)

# =====================================================
# SECTION 2: FETCH RFM DATA
# =====================================================

query = """
SELECT
    customer_key,
    recency_days,
    frequency,
    monetary
FROM mart.customer_rfm;
"""

with engine.connect() as connection:
    rfm_df = pd.read_sql(text(query), connection)

print("NEXUS 2.0 - RFM Data Extraction")
print("--------------------------------")
print("Total customers:", len(rfm_df))
print("\nFirst 5 records:")
print(rfm_df.head())

print("\nMissing values:")
print(rfm_df.isnull().sum())

# =====================================================
# SECTION 3: RFM SCORING
# =====================================================

rfm_df["R_Score"] = pd.qcut(
    rfm_df["recency_days"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

rfm_df["F_Score"] = np.select(
    [
        rfm_df["frequency"] == 1,
        rfm_df["frequency"] == 2,
        rfm_df["frequency"] == 3,
        rfm_df["frequency"].between(4, 5),
        rfm_df["frequency"] >= 6
    ],
    [1, 2, 3, 4, 5],
    default=0
).astype(int)

rfm_df["M_Score"] = pd.qcut(
    rfm_df["monetary"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm_df["RFM_Score"] = (
    rfm_df["R_Score"].astype(str)
    + rfm_df["F_Score"].astype(str)
    + rfm_df["M_Score"].astype(str)
)

# =====================================================
# SECTION 4: DISPLAY SCORING RESULTS
# =====================================================

print("\nRFM Scoring Results")
print("-------------------")

print(
    rfm_df[
        ["customer_key", "R_Score", "F_Score",
         "M_Score", "RFM_Score"]
    ].head(10)
)

print("\nRFM Score Distribution:")
print(rfm_df[["R_Score", "F_Score", "M_Score"]].describe())

engine.dispose()





# =====================================================
# SECTION 5: K-MEANS DATA PREPARATION
# =====================================================
# =====================================================
# SECTION 5: FREQUENCY DISTRIBUTION ANALYSIS
# =====================================================

print("\nFrequency Distribution")
print("----------------------")

print(
    rfm_df["frequency"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nFrequency Percentiles:")
print(
    rfm_df["frequency"]
    .quantile([0, 0.25, 0.50, 0.75, 0.90, 0.95, 1.00])
)

# =====================================================
# SECTION 6: RECENCY AND MONETARY SCORE VALIDATION
# =====================================================

print("\nRFM Score Validation")
print("--------------------")

print("\nRecency Score Distribution:")
print(
    rfm_df.groupby("R_Score")["recency_days"]
    .agg(["count", "min", "max", "mean"])
)

print("\nMonetary Score Distribution:")
print(
    rfm_df.groupby("M_Score")["monetary"]
    .agg(["count", "min", "max", "mean"])
)

print("\nUnique Values:")
print("Recency:", rfm_df["recency_days"].nunique())
print("Monetary:", rfm_df["monetary"].nunique())




# =====================================================
# SECTION 7: LOG TRANSFORMATION
# =====================================================

from sklearn.preprocessing import StandardScaler

rfm_features = rfm_df[
    ["recency_days", "frequency", "monetary"]
].copy()

rfm_log = np.log1p(rfm_features)

print("\nLog Transformation")
print("------------------")
print(rfm_log.describe())

# =====================================================
# SECTION 8: FEATURE SCALING
# =====================================================

scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(rfm_log)

print("\nK-Means Preparation")
print("-------------------")
print("Scaled data shape:", rfm_scaled.shape)
print("Missing values:", np.isnan(rfm_scaled).sum())
print("Feature means:", np.round(rfm_scaled.mean(axis=0), 4))
print("Feature standard deviations:", np.round(rfm_scaled.std(axis=0), 4))



# =====================================================
# SECTION 9: OPTIMAL CLUSTER SELECTION
# =====================================================

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import matplotlib.pyplot as plt

inertia_values = []
silhouette_values = []

k_values = range(2, 9)

# Sample for faster silhouette calculation
sample_size = 10000
rng = np.random.RandomState(42)

sample_indices = rng.choice(
    len(rfm_scaled),
    size=sample_size,
    replace=False
)

rfm_sample = rfm_scaled[sample_indices]

print("\nOptimal Cluster Selection")
print("-------------------------")

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(rfm_scaled)

    inertia_values.append(kmeans.inertia_)

    sample_labels = kmeans.predict(rfm_sample)

    score = silhouette_score(
        rfm_sample,
        sample_labels
    )

    silhouette_values.append(score)

    print(
        f"K={k} | "
        f"Inertia={kmeans.inertia_:.2f} | "
        f"Silhouette={score:.4f}"
    )

# Elbow plot
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertia_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method - NEXUS 2.0")
plt.xticks(list(k_values))
plt.grid(True)
plt.savefig("elbow_method.png", dpi=300, bbox_inches="tight")
plt.close()

# Silhouette plot
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), silhouette_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis - NEXUS 2.0")
plt.xticks(list(k_values))
plt.grid(True)
plt.savefig("silhouette_analysis.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nBoth graphs saved successfully!")


# =====================================================
# SECTION 10: CLUSTER SIZE AND CUSTOMER PROFILE ANALYSIS
# =====================================================

print("\nCluster Size and Customer Profile Analysis")
print("------------------------------------------")

for k in [2, 3, 4]:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = model.fit_predict(rfm_scaled)

    profile_df = rfm_features.copy()
    profile_df["cluster"] = cluster_labels

    print(f"\n========== K = {k} ==========")

    print("\nCluster Sizes:")
    print(
        profile_df["cluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nCluster Percentages:")
    print(
        (profile_df["cluster"].value_counts(normalize=True)
         .sort_index() * 100).round(2).to_string()
    )

    print("\nCustomer Profiles (Original RFM Values):")
    print(
        profile_df.groupby("cluster")[
            ["recency_days", "frequency", "monetary"]
        ].mean().round(2)
    )
    
    
    
# =====================================================
# SECTION 11: K-MEANS CLUSTER STABILITY TEST
# =====================================================

print("\nCluster Stability Testing")
print("--------------------------")

stability_results = {}

for seed in [21, 42, 100]:

    model = KMeans(
        n_clusters=4,
        random_state=seed,
        n_init=10
    )

    labels = model.fit_predict(rfm_scaled)

    profile = rfm_features.copy()
    profile["cluster"] = labels

    cluster_summary = profile.groupby("cluster").agg(
        customers=("frequency", "count"),
        avg_recency=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean")
    ).round(2)

    stability_results[seed] = cluster_summary

    print(f"\nRandom Seed: {seed}")
    print(cluster_summary)





# =====================================================
# SECTION 12: FINAL CUSTOMER SEGMENTATION MODEL
# =====================================================

print("\nFinal Customer Segmentation")
print("---------------------------")

final_kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

rfm_df["cluster_id"] = final_kmeans.fit_predict(rfm_scaled)

# Business segment mapping based on validated profiles
segment_mapping = {
    0: "Repeat Customers",
    1: "Low-Spending Inactive Buyers",
    2: "Recent One-Time Buyers",
    3: "High-Spending Inactive Buyers"
}

rfm_df["customer_segment"] = (
    rfm_df["cluster_id"].map(segment_mapping)
)

print("\nCustomer Segment Distribution:")
print(
    rfm_df["customer_segment"]
    .value_counts()
    .to_string()
)

print("\nFinal Segment Profiles:")

print(
    rfm_df.groupby("customer_segment").agg(
        customers=("customer_key", "count"),
        avg_recency=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean")
    ).round(2)
)

print("\nMissing Segment Labels:")
print(rfm_df["customer_segment"].isnull().sum())




# =====================================================
# SECTION 13: SAVE CUSTOMER SEGMENTS TO POSTGRESQL
# =====================================================

print("\nSaving Customer Segments to PostgreSQL")
print("--------------------------------------")

final_columns = [
    "customer_key",
    "recency_days",
    "frequency",
    "monetary",
    "R_Score",
    "F_Score",
    "M_Score",
    "RFM_Score",
    "cluster_id",
    "customer_segment"
]

customer_segments_df = rfm_df[final_columns].copy()

# Save the final segmentation table
customer_segments_df.to_sql(
    name="customer_segments",
    con=engine,
    schema="analytics",
    if_exists="replace",
    index=False,
    chunksize=5000,
    method="multi"
)

print("Customer segments saved successfully!")

# Verify saved records
with engine.connect() as connection:

    result = connection.execute(
        text("""
            SELECT
                COUNT(*) AS total_customers,
                COUNT(DISTINCT customer_key) AS unique_customers,
                COUNT(*) FILTER (
                    WHERE customer_segment IS NULL
                ) AS missing_segments
            FROM analytics.customer_segments;
        """)
    )

    print("\nPostgreSQL Validation:")
    for row in result:
        print(row)

engine.dispose()
