from fastapi import APIRouter, HTTPException

from api.schemas.delivery import DeliveryPredictionRequest
from api.services.delivery_prediction import predict_delivery_delay

router = APIRouter(
    prefix="/delivery",
    tags=["Delivery Prediction"]
)


@router.post("/predict-delay")
def predict_delay(request: DeliveryPredictionRequest):

    try:
        result = predict_delivery_delay(
            request.model_dump()
        )

        return {
            "status": "success",
            "data": result
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
