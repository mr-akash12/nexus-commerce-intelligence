
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_training_data


# ============================================================
# NEXUS 2.0
# REPEAT PURCHASE PREDICTION
# STEP 14: EXPLORATORY DATA ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = BASE_DIR / "artifacts" / "eda" / "repeat_purchase"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (12, 7)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 160


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def main():

    print("=" * 65)
    print("NEXUS 2.0 | REPEAT PURCHASE | EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load and prepare data
    # --------------------------------------------------------

    print("\nLoading training dataset...")

    df = load_training_data()

    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

    features = [
        "orders_30d",
        "orders_90d",
        "orders_180d",
        "days_since_last_order",
        "historical_revenue_180d",
        "average_order_value_180d"
    ]

    print("\nDataset shape:", df.shape)
    print("Unique customers:", df["customer_key"].nunique())
    print("Date range:",
          df["snapshot_date"].min(),
          "to",
          df["snapshot_date"].max())

    # --------------------------------------------------------
    # 2. Target distribution
    # --------------------------------------------------------

    target_counts = df["target"].value_counts().sort_index()

    plt.figure(figsize=(9, 6))
    ax = sns.barplot(
        x=target_counts.index.astype(str),
        y=target_counts.values
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=4)

    plt.title("Repeat Purchase Target Distribution",
              fontsize=16, weight="bold")
    plt.xlabel("Target (0 = No Purchase, 1 = Repeat Purchase)")
    plt.ylabel("Number of Customer Snapshots")

    save_plot("01_target_distribution.png")

    # --------------------------------------------------------
    # 3. Target percentage
    # --------------------------------------------------------

    target_pct = df["target"].value_counts(normalize=True) * 100

    plt.figure(figsize=(8, 8))
    plt.pie(
        target_pct.values,
        labels=["No Repeat Purchase", "Repeat Purchase"],
        autopct="%1.2f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white"}
    )
    plt.title("Repeat Purchase Class Distribution",
              fontsize=16, weight="bold")

    save_plot("02_target_percentage.png")

    # --------------------------------------------------------
    # 4. Monthly repeat purchase rate
    # --------------------------------------------------------

    monthly = (
        df.groupby("snapshot_date")
        .agg(
            total_snapshots=("target", "size"),
            positive_snapshots=("target", "sum")
        )
        .reset_index()
    )

    monthly["repeat_rate"] = (
        monthly["positive_snapshots"]
        / monthly["total_snapshots"] * 100
    )

    plt.figure(figsize=(14, 6))
    sns.lineplot(
        data=monthly,
        x="snapshot_date",
        y="repeat_rate",
        marker="o",
        linewidth=2.5
    )

    plt.title("Monthly Repeat Purchase Rate",
              fontsize=16, weight="bold")
    plt.xlabel("Snapshot Date")
    plt.ylabel("Repeat Purchase Rate (%)")
    plt.xticks(rotation=45)

    save_plot("03_monthly_repeat_rate.png")

    # --------------------------------------------------------
    # 5. Purchase frequency distributions
    # --------------------------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, col in zip(
        axes,
        ["orders_30d", "orders_90d", "orders_180d"]
    ):
        sns.histplot(
            data=df,
            x=col,
            bins=25,
            kde=True,
            ax=ax
        )
        ax.set_title(f"{col} Distribution")
        ax.set_xlabel("Number of Orders")

    fig.suptitle(
        "Customer Purchase Frequency Analysis",
        fontsize=17,
        weight="bold"
    )

    save_plot("04_purchase_frequency.png")

    # --------------------------------------------------------
    # 6. Recency distribution
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=df,
        x="days_since_last_order",
        bins=40,
        kde=True
    )

    plt.title("Customer Recency Distribution",
              fontsize=16, weight="bold")
    plt.xlabel("Days Since Last Purchase")
    plt.ylabel("Customer Snapshots")

    save_plot("05_recency_distribution.png")

    # --------------------------------------------------------
    # 7. Revenue distribution
    # --------------------------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.histplot(
        data=df,
        x="historical_revenue_180d",
        bins=50,
        ax=axes[0]
    )
    axes[0].set_title("Historical Revenue Distribution")

    sns.histplot(
        data=df,
        x=np.log1p(df["historical_revenue_180d"]),
        bins=50,
        kde=True,
        ax=axes[1]
    )
    axes[1].set_title("Log-Transformed Historical Revenue")
    axes[1].set_xlabel("log(1 + Historical Revenue)")

    fig.suptitle(
        "Customer Historical Spending Analysis",
        fontsize=17,
        weight="bold"
    )

    save_plot("06_revenue_distribution.png")

    # --------------------------------------------------------
    # 8. Average order value
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=df,
        x="average_order_value_180d",
        bins=50,
        kde=True
    )

    plt.title("Average Order Value Distribution",
              fontsize=16, weight="bold")
    plt.xlabel("Average Order Value (BRL)")
    plt.ylabel("Customer Snapshots")

    save_plot("07_average_order_value.png")

    # --------------------------------------------------------
    # 9. Correlation heatmap
    # --------------------------------------------------------

    correlation = df[features].corr()

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5
    )

    plt.title("Feature Correlation Heatmap",
              fontsize=16, weight="bold")

    save_plot("08_correlation_heatmap.png")

    # --------------------------------------------------------
    # 10. Positive vs negative behaviour
    # --------------------------------------------------------

    comparison = df.groupby("target")[features].mean().T

    comparison.columns = [
        "No Repeat Purchase",
        "Repeat Purchase"
    ]

    comparison.plot(
        kind="bar",
        figsize=(14, 7),
        width=0.8
    )

    plt.title(
        "Average Customer Behaviour: Target Comparison",
        fontsize=16,
        weight="bold"
    )
    plt.xlabel("Features")
    plt.ylabel("Average Value")
    plt.xticks(rotation=25, ha="right")
    plt.legend(title="Target")

    save_plot("09_target_feature_comparison.png")

    # --------------------------------------------------------
    # 11. Outlier analysis
    # --------------------------------------------------------

    outlier_features = [
        "orders_180d",
        "days_since_last_order",
        "historical_revenue_180d",
        "average_order_value_180d"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    for ax, col in zip(axes.flatten(), outlier_features):
        sns.boxplot(
            data=df,
            x=col,
            ax=ax
        )
        ax.set_title(f"Outlier Analysis: {col}")

    fig.suptitle(
        "Customer Feature Outlier Analysis",
        fontsize=17,
        weight="bold"
    )

    save_plot("10_outlier_analysis.png")

    # --------------------------------------------------------
    # 12. Zero revenue investigation
    # --------------------------------------------------------

    zero_analysis = (
        df.assign(
            zero_revenue=df["historical_revenue_180d"] == 0
        )
        .groupby("target")
        .agg(
            total_records=("target", "size"),
            zero_revenue_records=("zero_revenue", "sum")
        )
    )

    zero_analysis["zero_revenue_percentage"] = (
        zero_analysis["zero_revenue_records"]
        / zero_analysis["total_records"] * 100
    )

    print("\nZero Revenue Analysis:")
    print(zero_analysis)

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=zero_analysis.reset_index(),
        x="target",
        y="zero_revenue_percentage"
    )

    plt.title(
        "Zero Historical Revenue by Target",
        fontsize=16,
        weight="bold"
    )
    plt.xlabel("Target (0 = No Repeat, 1 = Repeat)")
    plt.ylabel("Zero Revenue Records (%)")

    save_plot("11_zero_revenue_analysis.png")

    # --------------------------------------------------------
    # 13. Save analytical summaries
    # --------------------------------------------------------

    summary = df[features + ["target"]].describe().T
    summary.to_csv(OUTPUT_DIR / "feature_summary.csv")

    monthly.to_csv(
        OUTPUT_DIR / "monthly_repeat_purchase_rate.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nTotal visualizations: 11")
    print("Output directory:", OUTPUT_DIR)

    print("\nImportant findings to investigate:")
    print("1. Severe target class imbalance.")
    print("2. Revenue distribution and outliers.")
    print("3. Zero historical revenue records.")
    print("4. Differences between positive and negative classes.")
    print("5. Monthly repeat purchase rate variation.")


if __name__ == "__main__":
    main()
