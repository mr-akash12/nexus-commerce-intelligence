from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.core.database import get_db

router = APIRouter(prefix="/customers", tags=["Customers"])


@router.get("/overview")
def customer_overview(db: Session = Depends(get_db)):
    query = text("""
        SELECT
            COUNT(*) AS total_customers,
            COUNT(*) FILTER (WHERE frequency > 1) AS repeat_customers,
            COUNT(*) FILTER (WHERE frequency = 1) AS one_time_customers,
            ROUND(AVG(recency_days), 2) AS average_recency_days,
            ROUND(AVG(frequency), 2) AS average_frequency,
            ROUND(AVG(monetary), 2) AS average_monetary
        FROM mart.customer_rfm
    """)

    try:
        result = db.execute(query).mappings().one()

        return {
            "total_customers": int(result["total_customers"]),
            "repeat_customers": int(result["repeat_customers"]),
            "one_time_customers": int(result["one_time_customers"]),
            "average_recency_days": float(result["average_recency_days"]),
            "average_frequency": float(result["average_frequency"]),
            "average_monetary": float(result["average_monetary"]),
            "currency": "BRL"
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.get("/segments")
def customer_segments(db: Session = Depends(get_db)):
    query = text("""
        SELECT
            customer_segment,
            COUNT(*) AS customer_count,
            ROUND(
                COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2
            ) AS customer_percentage,
            ROUND(AVG(monetary)::numeric, 2) AS average_monetary,
            ROUND(AVG(recency_days)::numeric, 2) AS average_recency
        FROM analytics.customer_segments
        GROUP BY customer_segment
        ORDER BY customer_count DESC
    """)

    try:
        rows = db.execute(query).mappings().all()

        return {
            "total_customers": sum(int(row["customer_count"]) for row in rows),
            "segments": [
                {
                    "segment": row["customer_segment"],
                    "customer_count": int(row["customer_count"]),
                    "customer_percentage": float(row["customer_percentage"]),
                    "average_monetary": float(row["average_monetary"]),
                    "average_recency": float(row["average_recency"])
                }
                for row in rows
            ]
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
