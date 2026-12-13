
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")


def main():
    reviews = pd.read_csv(
        RAW_DIR / "olist_order_reviews_dataset.csv"
    )

    products = pd.read_csv(
        RAW_DIR / "olist_products_dataset.csv"
    )

    translations = pd.read_csv(
        RAW_DIR / "product_category_name_translation.csv"
    )

    print("=" * 65)
    print("NEXUS 2.0 - DATA ISSUE INVESTIGATION")
    print("=" * 65)

    # 1. Investigate duplicate review IDs
    print("\n1. REVIEW ID INVESTIGATION")

    duplicate_reviews = reviews[
        reviews.duplicated(subset=["review_id"], keep=False)
    ].sort_values("review_id")

    print("Rows having duplicate review_id:",
          len(duplicate_reviews))

    print("\nDuplicate review ID examples:")
    print(
        duplicate_reviews[
            ["review_id", "order_id", "review_score"]
        ].head(20).to_string(index=False)
    )

    composite_duplicates = reviews.duplicated(
        subset=["review_id", "order_id"]
    ).sum()

    exact_duplicates = reviews.duplicated().sum()

    print("\nDuplicate review_id + order_id rows:",
          composite_duplicates)

    print("Exact duplicate rows:", exact_duplicates)

    # 2. Investigate unmatched product categories
    print("\n2. PRODUCT CATEGORY INVESTIGATION")

    product_categories = set(
        products["product_category_name"].dropna()
    )

    translated_categories = set(
        translations["product_category_name"].dropna()
    )

    unmatched = sorted(
        product_categories - translated_categories
    )

    print("Unmatched category count:", len(unmatched))
    print("\nUnmatched category names:")

    for category in unmatched:
        print("-", category)

    missing_categories = products[
        products["product_category_name"].isna()
    ]

    print("\nProducts with missing category:",
          len(missing_categories))

    print("\nINVESTIGATION COMPLETED")


if __name__ == "__main__":
    main()
