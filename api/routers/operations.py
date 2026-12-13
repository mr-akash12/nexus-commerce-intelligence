from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.core.database import get_db

router = APIRouter(prefix="/operations", tags=["Operations"])


@router.get("/delivery-overview")
def delivery_overview(db: Session = Depends(get_db)):

    query = text("""
        SELECT
            COUNT(*) AS total_delivered_orders,

            COUNT(*) FILTER (
                WHERE order_delivered_customer_date
                      <= order_estimated_delivery_date
            ) AS on_time_orders,

            COUNT(*) FILTER (
                WHERE order_delivered_customer_date
                      > order_estimated_delivery_date
            ) AS late_orders,

            ROUND(AVG(delivery_hours)::numeric, 2)
                AS average_delivery_hours

        FROM mart.fact_orders

        WHERE order_delivered_customer_date IS NOT NULL
          AND order_estimated_delivery_date IS NOT NULL
    """)

    try:
        result = db.execute(query).mappings().one()

        total = int(result["total_delivered_orders"])
        on_time = int(result["on_time_orders"])
        late = int(result["late_orders"])

        return {
            "total_delivered_orders": total,
            "on_time_orders": on_time,
            "late_orders": late,
            "on_time_percentage": round(on_time / total * 100, 2) if total else 0,
            "late_percentage": round(late / total * 100, 2) if total else 0,
            "average_delivery_hours": float(result["average_delivery_hours"]),
            "average_delivery_days": round(
                float(result["average_delivery_hours"]) / 24, 2
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Delivery overview failed: " + str(error)
        )
