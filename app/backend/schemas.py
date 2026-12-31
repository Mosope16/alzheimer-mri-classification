from typing import List, Optional
from pydantic import BaseModel, Field
import base64


class PredictionRequest(BaseModel):
    image: str = Field(..., min_length=1, max_length=14_000_000, description="Base64 encoded image")
    model_name: str = Field(default="custom_cnn", description="Model to use for inference")


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: dict


class GradCAMRequest(BaseModel):
    image: str = Field(..., min_length=1, max_length=14_000_000, description="Base64 encoded image")
    model_name: str = Field(default="custom_cnn", description="Model to use for Grad-CAM")
    target_class: Optional[int] = Field(default=None, ge=0, le=3, description="Target class index (0-3, optional)")


class GradCAMResponse(BaseModel):
    heatmap: List[List[float]]
    predicted_class: str
    confidence: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
    device: str


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
