from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.core.database import get_db

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/database")
def database_health(db: Session = Depends(get_db)):
    try:
        result = db.execute(text("SELECT current_database(), version()"))
        database_name, database_version = result.fetchone()

        return {
            "status": "connected",
            "database": database_name,
            "message": "PostgreSQL connection successful"
        }

    except Exception as error:
        return {
            "status": "error",
            "message": "Database connection failed",
            "detail": str(error)
        }
