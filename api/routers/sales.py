
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.core.database import get_db

router = APIRouter(prefix="/sales", tags=["Sales"])


def fetch_rows(db: Session, query: str):
    try:
        rows = db.execute(text(query)).mappings().all()
        return [dict(row) for row in rows]
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


def serialize_rows(rows):
    output = []

    for row in rows:
        item = {}

        for key, value in row.items():
            if hasattr(value, "isoformat"):
                item[key] = value.isoformat()
            elif value is None:
                item[key] = None
            elif isinstance(value, (int, float)):
                item[key] = value
            else:
                try:
                    item[key] = float(value)
                except (TypeError, ValueError):
                    item[key] = value

        output.append(item)

    return output


@router.get("/overview")
def sales_overview(db: Session = Depends(get_db)):
    query = """
        WITH order_sales AS (
            SELECT
                order_id,
                customer_key,
                SUM(price) AS product_revenue,
                SUM(freight_value) AS freight_revenue
            FROM mart.fact_order_items
            GROUP BY order_id, customer_key
        )
        SELECT
            COUNT(*) AS total_orders,
            COUNT(DISTINCT customer_key) AS total_customers,
            ROUND(COALESCE(SUM(product_revenue), 0)::NUMERIC, 2)
                AS total_product_revenue,
            ROUND(COALESCE(SUM(freight_revenue), 0)::NUMERIC, 2)
                AS total_freight,
            ROUND(COALESCE(
                SUM(product_revenue + freight_revenue), 0
            )::NUMERIC, 2) AS total_sales,
            ROUND(COALESCE(
                AVG(product_revenue + freight_revenue), 0
            )::NUMERIC, 2) AS average_order_value
        FROM order_sales
    """

    rows = fetch_rows(db, query)
    result = serialize_rows(rows)[0]

    return {**result, "currency": "BRL"}


@router.get("/monthly-trend")
def monthly_sales_trend(db: Session = Depends(get_db)):
    query = """
        WITH monthly_sales AS (
            SELECT
                DATE_TRUNC('month', d.full_date)::DATE AS sales_month,
                COUNT(DISTINCT f.order_id) AS total_orders,
                SUM(f.price) AS product_revenue,
                SUM(f.freight_value) AS freight_revenue
            FROM mart.fact_order_items f
            JOIN mart.dim_date d
                ON f.purchase_date_key = d.date_key
            GROUP BY 1
        ),
        growth AS (
            SELECT *,
                LAG(product_revenue + freight_revenue)
                OVER (ORDER BY sales_month) AS previous_revenue
            FROM monthly_sales
        )
        SELECT
            sales_month,
            TO_CHAR(sales_month, 'Mon YYYY') AS month_name,
            total_orders,
            ROUND(product_revenue::NUMERIC, 2) AS monthly_revenue,
            ROUND(freight_revenue::NUMERIC, 2) AS monthly_freight,
            ROUND((product_revenue + freight_revenue)::NUMERIC, 2)
                AS total_revenue,
            CASE WHEN previous_revenue > 0 THEN
                ROUND(
                    ((product_revenue + freight_revenue
                    - previous_revenue) / previous_revenue * 100)::NUMERIC,
                    2
                )
            ELSE NULL END AS mom_growth_percentage
        FROM growth
        ORDER BY sales_month
    """

    rows = serialize_rows(fetch_rows(db, query))
    return {"currency": "BRL", "total_months": len(rows), "data": rows}


@router.get("/weekly-trend")
def weekly_sales_trend(db: Session = Depends(get_db)):
    query = """
        WITH weekly_sales AS (
            SELECT
                DATE_TRUNC('week', d.full_date)::DATE AS sales_week,
                COUNT(DISTINCT f.order_id) AS total_orders,
                SUM(f.price) AS product_revenue,
                SUM(f.freight_value) AS freight_revenue
            FROM mart.fact_order_items f
            JOIN mart.dim_date d
                ON f.purchase_date_key = d.date_key
            GROUP BY 1
        ),
        growth AS (
            SELECT *,
                LAG(product_revenue + freight_revenue)
                OVER (ORDER BY sales_week) AS previous_revenue
            FROM weekly_sales
        )
        SELECT
            sales_week,
            total_orders,
            ROUND(product_revenue::NUMERIC, 2) AS product_revenue,
            ROUND(freight_revenue::NUMERIC, 2) AS freight_revenue,
            ROUND((product_revenue + freight_revenue)::NUMERIC, 2)
                AS total_revenue,
            CASE WHEN previous_revenue > 0 THEN
                ROUND(
                    ((product_revenue + freight_revenue
                    - previous_revenue) / previous_revenue * 100)::NUMERIC,
                    2
                )
            ELSE NULL END AS wow_growth_percentage
        FROM growth
        ORDER BY sales_week
    """

    rows = serialize_rows(fetch_rows(db, query))
    return {"currency": "BRL", "total_weeks": len(rows), "data": rows}


@router.get("/payment-methods")
def payment_method_analysis(db: Session = Depends(get_db)):
    query = """
        SELECT
            payment_type,
            COUNT(DISTINCT order_id) AS total_orders,
            COUNT(*) AS payment_transactions,
            ROUND(SUM(payment_value)::NUMERIC, 2)
                AS total_payment_value,
            ROUND(
                SUM(payment_value) * 100.0 /
                NULLIF(SUM(SUM(payment_value)) OVER (), 0),
                2
            ) AS payment_percentage,
            ROUND(AVG(payment_value)::NUMERIC, 2)
                AS avg_payment_value
        FROM mart.fact_payments
        GROUP BY payment_type
        ORDER BY total_payment_value DESC
    """

    rows = serialize_rows(fetch_rows(db, query))
    return {"currency": "BRL", "data": rows}


@router.get("/order-status")
def order_status_analysis(db: Session = Depends(get_db)):
    query = """
        SELECT
            order_status,
            COUNT(DISTINCT order_id) AS total_orders,
            ROUND(
                COUNT(DISTINCT order_id) * 100.0 /
                NULLIF(SUM(COUNT(DISTINCT order_id)) OVER (), 0),
                2
            ) AS order_percentage
        FROM mart.fact_orders
        GROUP BY order_status
        ORDER BY total_orders DESC
    """

    rows = serialize_rows(fetch_rows(db, query))
    return {"data": rows}


@router.get("/quarterly-trend")
def quarterly_sales_trend(db: Session = Depends(get_db)):
    query = """
        WITH order_level_sales AS (
            SELECT
                f.order_id,
                f.purchase_date_key,
                SUM(f.price) AS product_revenue,
                SUM(f.freight_value) AS freight_revenue
            FROM mart.fact_order_items f
            GROUP BY f.order_id, f.purchase_date_key
        ),
        quarterly_sales AS (
            SELECT
                DATE_TRUNC('quarter', d.full_date)::DATE AS sales_quarter,
                COUNT(DISTINCT o.order_id) AS total_orders,
                SUM(o.product_revenue) AS product_revenue,
                SUM(o.freight_revenue) AS freight_revenue,
                SUM(o.product_revenue + o.freight_revenue)
                    AS total_revenue
            FROM order_level_sales o
            JOIN mart.dim_date d
                ON o.purchase_date_key = d.date_key
            GROUP BY 1
        ),
        growth AS (
            SELECT *,
                LAG(total_revenue)
                OVER (ORDER BY sales_quarter) AS previous_revenue
            FROM quarterly_sales
        )
        SELECT
            sales_quarter,
            total_orders,
            ROUND(product_revenue::NUMERIC, 2) AS product_revenue,
            ROUND(freight_revenue::NUMERIC, 2) AS freight_revenue,
            ROUND(total_revenue::NUMERIC, 2) AS total_revenue,
            ROUND(
                (total_revenue / NULLIF(total_orders, 0))::NUMERIC, 2
            ) AS average_order_value,
            CASE WHEN previous_revenue > 0 THEN
                ROUND(
                    ((total_revenue - previous_revenue)
                    / previous_revenue * 100)::NUMERIC, 2
                )
            ELSE NULL END AS qoq_growth_percentage
        FROM growth
        ORDER BY sales_quarter
    """

    rows = serialize_rows(fetch_rows(db, query))
    return {"currency": "BRL", "data": rows}


@router.get("/revenue-breakdown")
def revenue_breakdown(db: Session = Depends(get_db)):
    query = """
        SELECT
            DATE_TRUNC('month', d.full_date)::DATE AS sales_month,
            TO_CHAR(
                DATE_TRUNC('month', d.full_date)::DATE, 'Mon YYYY'
            ) AS month_name,
            ROUND(SUM(f.price)::NUMERIC, 2) AS product_revenue,
            ROUND(SUM(f.freight_value)::NUMERIC, 2) AS freight_revenue,
            ROUND(SUM(f.price + f.freight_value)::NUMERIC, 2)
                AS total_sales
        FROM mart.fact_order_items f
        JOIN mart.dim_date d
            ON f.purchase_date_key = d.date_key
        GROUP BY 1
        ORDER BY 1
    """

    rows = serialize_rows(fetch_rows(db, query))
    return {"currency": "BRL", "data": rows}
