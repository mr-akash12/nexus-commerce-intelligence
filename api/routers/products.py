from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.core.database import get_db

router = APIRouter(prefix="/products", tags=["Products"])


@router.get("/overview")
def product_overview(db: Session = Depends(get_db)):

    query = text("""
        SELECT
            COUNT(DISTINCT p.product_key) AS total_products,
            COUNT(DISTINCT COALESCE(
                p.category_english,
                p.product_category_name
            )) AS total_categories,
            COALESCE(SUM(i.price), 0) AS total_revenue,
            COUNT(*) AS total_units_sold
        FROM mart.fact_order_items i
        JOIN mart.dim_products p
            ON i.product_key = p.product_key
    """)

    try:
        result = db.execute(query).mappings().one()

        return {
            "total_products": int(result["total_products"]),
            "total_categories": int(result["total_categories"]),
            "total_revenue": float(result["total_revenue"]),
            "total_units_sold": int(result["total_units_sold"]),
            "currency": "BRL"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Product overview failed: " + str(error)
        )


@router.get("/top-categories")
def top_product_categories(db: Session = Depends(get_db)):

    query = text("""
        SELECT
            COALESCE(
                p.category_english,
                p.product_category_name,
                'Unknown'
            ) AS category,
            COUNT(*) AS units_sold,
            COUNT(DISTINCT i.order_id) AS total_orders,
            ROUND(SUM(i.price), 2) AS revenue
        FROM mart.fact_order_items i
        JOIN mart.dim_products p
            ON i.product_key = p.product_key
        GROUP BY 1
        ORDER BY revenue DESC
        LIMIT 10
    """)

    try:
        rows = db.execute(query).mappings().all()

        return {
            "currency": "BRL",
            "categories": [
                {
                    "category": row["category"],
                    "units_sold": int(row["units_sold"]),
                    "total_orders": int(row["total_orders"]),
                    "revenue": float(row["revenue"])
                }
                for row in rows
            ]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Top categories query failed: " + str(error)
        )
