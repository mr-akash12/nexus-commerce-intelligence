
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")


def load_csv(filename):
    return pd.read_csv(RAW_DIR / filename)


def check_primary_key(df, columns, table_name):
    duplicates = df.duplicated(subset=columns).sum()
    nulls = df[columns].isnull().any(axis=1).sum()

    status = "PASS" if duplicates == 0 and nulls == 0 else "CHECK"

    print(f"\n{table_name}")
    print(f"Candidate key: {columns}")
    print(f"Duplicate key rows: {duplicates:,}")
    print(f"Rows with null key: {nulls:,}")
    print(f"Status: {status}")


def check_foreign_key(child_df, child_column,
                      parent_df, parent_column, relationship):

    parent_values = set(parent_df[parent_column].dropna())
    child_values = child_df[child_column].dropna()

    orphan_count = (~child_values.isin(parent_values)).sum()

    status = "PASS" if orphan_count == 0 else "CHECK"

    print(f"\n{relationship}")
    print(f"Orphan records: {orphan_count:,}")
    print(f"Status: {status}")


def main():
    print("=" * 70)
    print("NEXUS 2.0 - PRIMARY KEY & FOREIGN KEY VALIDATION")
    print("=" * 70)

    customers = load_csv("olist_customers_dataset.csv")
    orders = load_csv("olist_orders_dataset.csv")
    items = load_csv("olist_order_items_dataset.csv")
    payments = load_csv("olist_order_payments_dataset.csv")
    reviews = load_csv("olist_order_reviews_dataset.csv")
    products = load_csv("olist_products_dataset.csv")
    sellers = load_csv("olist_sellers_dataset.csv")
    translations = load_csv("product_category_name_translation.csv")

    print("\n========== PRIMARY KEY CHECKS ==========")

    check_primary_key(customers, ["customer_id"], "CUSTOMERS")
    check_primary_key(orders, ["order_id"], "ORDERS")
    check_primary_key(products, ["product_id"], "PRODUCTS")
    check_primary_key(sellers, ["seller_id"], "SELLERS")

    check_primary_key(
        items, ["order_id", "order_item_id"], "ORDER ITEMS"
    )

    check_primary_key(
        payments, ["order_id", "payment_sequential"], "PAYMENTS"
    )

    check_primary_key(reviews, ["review_id"], "REVIEWS")

    check_primary_key(
        translations, ["product_category_name"], "CATEGORY TRANSLATIONS"
    )

    print("\n========== FOREIGN KEY CHECKS ==========")

    check_foreign_key(
        orders, "customer_id",
        customers, "customer_id",
        "ORDERS -> CUSTOMERS"
    )

    check_foreign_key(
        items, "order_id",
        orders, "order_id",
        "ORDER ITEMS -> ORDERS"
    )

    check_foreign_key(
        items, "product_id",
        products, "product_id",
        "ORDER ITEMS -> PRODUCTS"
    )

    check_foreign_key(
        items, "seller_id",
        sellers, "seller_id",
        "ORDER ITEMS -> SELLERS"
    )

    check_foreign_key(
        payments, "order_id",
        orders, "order_id",
        "PAYMENTS -> ORDERS"
    )

    check_foreign_key(
        reviews, "order_id",
        orders, "order_id",
        "REVIEWS -> ORDERS"
    )

    check_foreign_key(
        products, "product_category_name",
        translations, "product_category_name",
        "PRODUCTS -> CATEGORY TRANSLATIONS"
    )

    print("\n" + "=" * 70)
    print("RELATIONSHIP VALIDATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
