from pydantic import BaseModel, Field, ConfigDict


class DeliveryPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purchase_hour_sin: float
    purchase_hour_cos: float
    purchase_dow_sin: float
    purchase_dow_cos: float
    purchase_month_sin: float
    purchase_month_cos: float
    purchase_day: int
    purchase_week: int
    purchase_quarter: int
    estimated_delivery_days: float = Field(gt=0)
    approval_delay_log: float = Field(ge=0)
    item_count: int = Field(ge=1)
    seller_count: int = Field(ge=1)
    total_product_value_log: float = Field(ge=0)
    total_freight_value_log: float = Field(ge=0)
    average_item_price_log: float = Field(ge=0)
    category_count: int = Field(ge=1)
    average_product_weight_log: float = Field(ge=0)
    multi_item_order: int = Field(ge=0, le=1)
    multi_seller_order: int = Field(ge=0, le=1)
    customer_state: str
    customer_city: str
    seller_state: str
    seller_city: str
