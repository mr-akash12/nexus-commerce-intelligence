
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "delivery_delay"
    / "delivery_delay_raw.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "delivery_delay"
    / "eda"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("=" * 65)
    print("NEXUS 2.0 - DELIVERY DELAY EDA")
    print("=" * 65)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    date_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date"
    ]

    for column in date_columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce"
        )

    print("\nDATASET INFORMATION")
    print("-" * 50)

    print("Dataset shape:", df.shape)
    print("Total rows:", df.shape[0])
    print("Total columns:", df.shape[1])

    return df


# ============================================================
# 3. DATA QUALITY REPORT
# ============================================================

def data_quality_report(df):

    print("\n1. DATA QUALITY REPORT")
    print("-" * 50)

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print(
        "Duplicate order IDs:",
        df["order_id"].duplicated().sum()
    )

    missing = df.isnull().sum()

    missing_report = pd.DataFrame({
        "missing_count": missing,
        "missing_percentage": (
            missing / len(df) * 100
        ).round(2)
    })

    print("\nMissing values:")
    print(
        missing_report[
            missing_report["missing_count"] > 0
        ]
    )

    missing_report.to_csv(
        OUTPUT_DIR / "missing_values_report.csv"
    )

    print("\nTarget distribution:")

    print(
        df["target"].value_counts().sort_index()
    )

    print("\nTarget percentages:")

    print(
        (
            df["target"].value_counts(
                normalize=True
            ).sort_index() * 100
        ).round(2)
    )


# ============================================================
# 4. NUMERICAL FEATURE ANALYSIS
# ============================================================

def numerical_analysis(df):

    print("\n2. NUMERICAL FEATURE ANALYSIS")
    print("-" * 50)

    numerical_columns = [
        "purchase_hour",
        "purchase_day_of_week",
        "purchase_month",
        "approval_delay_hours",
        "item_count",
        "seller_count",
        "total_product_value",
        "total_freight_value",
        "average_item_price",
        "category_count",
        "average_product_weight"
    ]

    summary = df[numerical_columns].describe().T

    print(summary.round(2))

    summary.to_csv(
        OUTPUT_DIR / "numerical_summary.csv"
    )

    # Compare average values by target
    target_summary = (
        df.groupby("target")[numerical_columns]
        .mean()
        .T
    )

    target_summary.columns = [
        "on_time_average",
        "late_average"
    ]

    print("\nFeature averages by delivery status:")

    print(target_summary.round(2))

    target_summary.to_csv(
        OUTPUT_DIR / "feature_comparison_by_target.csv"
    )


# ============================================================
# 5. TARGET DISTRIBUTION
# ============================================================

def plot_target_distribution(df):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="target",
        hue="target",
        palette="Set2",
        legend=False
    )

    plt.title("On-Time vs Late Delivery Orders")
    plt.xlabel("0 = On Time, 1 = Late")
    plt.ylabel("Number of Orders")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "target_distribution.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 6. NUMERICAL DISTRIBUTIONS
# ============================================================

def plot_numerical_distributions(df):

    columns = [
        "approval_delay_hours",
        "item_count",
        "seller_count",
        "total_product_value",
        "total_freight_value",
        "average_item_price",
        "average_product_weight"
    ]

    for column in columns:

        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=column,
            bins=40,
            kde=True
        )

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{column}_distribution.png",
            dpi=250
        )

        plt.close()


# ============================================================
# 7. OUTLIER ANALYSIS
# ============================================================

def outlier_analysis(df):

    print("\n3. OUTLIER ANALYSIS")
    print("-" * 50)

    columns = [
        "approval_delay_hours",
        "item_count",
        "seller_count",
        "total_product_value",
        "total_freight_value",
        "average_item_price",
        "average_product_weight"
    ]

    results = []

    for column in columns:

        series = df[column].dropna()

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (series < lower_bound)
            | (series > upper_bound)
        ).sum()

        results.append({
            "feature": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": outliers,
            "outlier_percentage": (
                outliers / len(series) * 100
            )
        })

    outlier_df = pd.DataFrame(results)

    print(
        outlier_df.round(2).to_string(index=False)
    )

    outlier_df.to_csv(
        OUTPUT_DIR / "outlier_analysis.csv",
        index=False
    )


# ============================================================
# 8. CATEGORICAL ANALYSIS
# ============================================================

def categorical_analysis(df):

    print("\n4. CATEGORICAL FEATURE ANALYSIS")
    print("-" * 50)

    columns = [
        "customer_state",
        "seller_state",
        "purchase_day_of_week",
        "purchase_month"
    ]

    for column in columns:

        result = (
            df.groupby(column, dropna=False)
            .agg(
                total_orders=("target", "size"),
                late_orders=("target", "sum"),
                late_rate=("target", "mean")
            )
            .reset_index()
        )

        result["late_rate"] = (
            result["late_rate"] * 100
        ).round(2)

        result = result.sort_values(
            "late_rate",
            ascending=False
        )

        print(f"\nLate delivery by {column}:")

        print(
            result.head(15).to_string(index=False)
        )

        result.to_csv(
            OUTPUT_DIR / f"{column}_late_rate.csv",
            index=False
        )


# ============================================================
# 9. FEATURE COMPARISON
# ============================================================

def plot_feature_comparison(df):

    print("\n5. FEATURE COMPARISON PLOTS")
    print("-" * 50)

    columns = [
        "approval_delay_hours",
        "item_count",
        "seller_count",
        "total_product_value",
        "total_freight_value",
        "average_product_weight"
    ]

    for column in columns:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="target",
            y=column,
            hue="target",
            palette="Set2",
            showfliers=False,
            legend=False
        )

        plt.title(f"{column} vs Delivery Delay")
        plt.xlabel("0 = On Time, 1 = Late")

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{column}_vs_target.png",
            dpi=250
        )

        plt.close()


# ============================================================
# 10. CORRELATION ANALYSIS
# ============================================================

def correlation_analysis(df):

    print("\n6. CORRELATION ANALYSIS")
    print("-" * 50)

    columns = [
        "purchase_hour",
        "purchase_day_of_week",
        "purchase_month",
        "approval_delay_hours",
        "item_count",
        "seller_count",
        "total_product_value",
        "total_freight_value",
        "average_item_price",
        "category_count",
        "average_product_weight",
        "target"
    ]

    correlation = df[columns].corr(
        method="spearman"
    )

    print(
        correlation["target"].sort_values(
            ascending=False
        )
    )

    correlation.to_csv(
        OUTPUT_DIR / "spearman_correlation.csv"
    )

    plt.figure(figsize=(13, 9))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title("Spearman Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 11. OVERALL BUSINESS SUMMARY
# ============================================================

def overall_summary(df):

    total_orders = len(df)

    on_time_orders = (
        df["target"] == 0
    ).sum()

    late_orders = (
        df["target"] == 1
    ).sum()

    late_rate = (
        late_orders / total_orders * 100
    )

    summary = pd.DataFrame({
        "metric": [
            "total_orders",
            "on_time_orders",
            "late_orders",
            "on_time_rate_percentage",
            "late_delivery_rate_percentage"
        ],
        "value": [
            total_orders,
            on_time_orders,
            late_orders,
            round(on_time_orders / total_orders * 100, 2),
            round(late_rate, 2)
        ]
    })

    summary.to_csv(
        OUTPUT_DIR / "overall_summary.csv",
        index=False
    )

    print("\n7. OVERALL BUSINESS SUMMARY")
    print("-" * 50)

    print(summary.to_string(index=False))


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    df = load_data()

    data_quality_report(df)

    numerical_analysis(df)

    plot_target_distribution(df)

    plot_numerical_distributions(df)

    outlier_analysis(df)

    categorical_analysis(df)

    plot_feature_comparison(df)

    correlation_analysis(df)

    overall_summary(df)

    print("\n" + "=" * 65)
    print("EDA COMPLETED SUCCESSFULLY!")
    print("=" * 65)

    print("\nAll reports saved at:")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
