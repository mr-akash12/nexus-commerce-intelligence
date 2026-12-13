
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from prepare_data import prepare_dataset


# ============================================================
# NEXUS 2.0
# STEP 20: ADVANCED MODEL DIAGNOSTICS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    BASE_DIR / "artifacts" / "diagnostics" / "repeat_purchase"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "orders_30d",
    "orders_90d",
    "orders_180d",
    "days_since_last_order",
    "historical_revenue_180d",
    "average_order_value_180d"
]

sns.set_theme(style="whitegrid")


def load_diagnostic_data():

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = prepare_dataset()

    # Combine only the train and validation data
    # for diagnostic exploration.
    X = pd.concat([X_train, X_val], axis=0)
    y = pd.concat([y_train, y_val], axis=0)

    df = X.copy()
    df["target"] = y.values

    return df


def target_distribution(df):

    counts = df["target"].value_counts().sort_index()

    summary = pd.DataFrame({
        "Target": counts.index,
        "Customer_Count": counts.values,
        "Percentage": (
            counts.values / len(df) * 100
        )
    })

    summary.to_csv(
        OUTPUT_DIR / "target_distribution.csv",
        index=False
    )

    plt.figure(figsize=(8, 6))

    sns.countplot(
        data=df,
        x="target"
    )

    plt.title("Repeat Purchase Target Distribution")
    plt.xlabel("Target (0 = No Repeat, 1 = Repeat)")
    plt.ylabel("Customer Snapshots")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_target_distribution.png",
        dpi=300
    )

    plt.close()

    print("\nTARGET DISTRIBUTION")
    print(summary.to_string(index=False))


def feature_distribution(df):

    for feature in FEATURES:

        plt.figure(figsize=(9, 6))

        sns.histplot(
            data=df,
            x=feature,
            hue="target",
            bins=40,
            stat="density",
            common_norm=False,
            element="step"
        )

        plt.title(
            f"{feature} Distribution by Target"
        )

        plt.xlabel(feature)
        plt.ylabel("Density")

        plt.tight_layout()

        filename = (
            feature.replace("/", "_")
            + "_distribution.png"
        )

        plt.savefig(
            OUTPUT_DIR / filename,
            dpi=300
        )

        plt.close()


def target_feature_statistics(df):

    summary = df.groupby("target")[FEATURES].agg(
        ["mean", "median", "std", "min", "max"]
    )

    summary.to_csv(
        OUTPUT_DIR / "target_feature_statistics.csv"
    )

    print("\nFEATURE STATISTICS BY TARGET")
    print(summary)


def zero_revenue_analysis(df):

    revenue_columns = [
        "historical_revenue_180d",
        "average_order_value_180d"
    ]

    results = []

    for feature in revenue_columns:

        for target in [0, 1]:

            subset = df[df["target"] == target]

            zero_count = (
                subset[feature] == 0
            ).sum()

            results.append({
                "Feature": feature,
                "Target": target,
                "Total_Records": len(subset),
                "Zero_Records": int(zero_count),
                "Zero_Percentage": (
                    zero_count / len(subset) * 100
                    if len(subset) else 0
                )
            })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "zero_revenue_analysis.csv",
        index=False
    )

    print("\nZERO REVENUE ANALYSIS")
    print(result_df.to_string(index=False))

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=result_df,
        x="Feature",
        y="Zero_Percentage",
        hue="Target"
    )

    plt.title("Zero Revenue Percentage by Target")
    plt.ylabel("Zero Values (%)")
    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "08_zero_revenue_analysis.png",
        dpi=300
    )

    plt.close()


def correlation_analysis(df):

    correlation = df[FEATURES].corr()

    correlation.to_csv(
        OUTPUT_DIR / "feature_correlation.csv"
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title("Feature Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "09_feature_correlation.png",
        dpi=300
    )

    plt.close()


def outlier_analysis(df):

    for feature in FEATURES:

        plt.figure(figsize=(9, 5))

        sns.boxplot(
            data=df,
            x="target",
            y=feature
        )

        plt.title(
            f"{feature} Outlier Analysis"
        )

        plt.xlabel("Target")
        plt.ylabel(feature)

        plt.tight_layout()

        filename = (
            feature.replace("/", "_")
            + "_outliers.png"
        )

        plt.savefig(
            OUTPUT_DIR / filename,
            dpi=300
        )

        plt.close()


def feature_separation_analysis(df):

    results = []

    for feature in FEATURES:

        positive = df.loc[
            df["target"] == 1,
            feature
        ]

        negative = df.loc[
            df["target"] == 0,
            feature
        ]

        results.append({
            "Feature": feature,
            "Positive_Mean": positive.mean(),
            "Negative_Mean": negative.mean(),
            "Positive_Median": positive.median(),
            "Negative_Median": negative.median(),
            "Mean_Difference": (
                positive.mean() - negative.mean()
            )
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "feature_separation.csv",
        index=False
    )

    print("\nFEATURE SEPARATION ANALYSIS")
    print(result_df.to_string(index=False))


def main():

    print("=" * 65)
    print("NEXUS 2.0 - ADVANCED MODEL DIAGNOSTICS")
    print("=" * 65)

    df = load_diagnostic_data()

    print("\nDiagnostic dataset shape:", df.shape)

    print("\nFeature columns:", FEATURES)

    print("\nGenerating diagnostic reports...")

    target_distribution(df)

    feature_distribution(df)

    target_feature_statistics(df)

    zero_revenue_analysis(df)

    correlation_analysis(df)

    outlier_analysis(df)

    feature_separation_analysis(df)

    print("\n" + "=" * 65)
    print("STEP 20 COMPLETED")
    print("=" * 65)

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
