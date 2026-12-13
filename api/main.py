from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers.health import router as health_router
from api.routers.sales import router as sales_router
from api.routers.customers import router as customers_router
from api.routers.products import router as products_router
from api.routers.operations import router as operations_router
from api.routers.delivery import router as delivery_router


app = FastAPI(
    title="NEXUS Commerce Intelligence API",
    description="AI-powered Commerce Intelligence and Predictive Analytics Platform",
    version="2.0.0"
)


# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API Routers
app.include_router(health_router, prefix="/api/v1")
app.include_router(sales_router, prefix="/api/v1")
app.include_router(customers_router, prefix="/api/v1")
app.include_router(products_router, prefix="/api/v1")
app.include_router(operations_router, prefix="/api/v1")
app.include_router(delivery_router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "project": "NEXUS Commerce Intelligence",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs"
    }
