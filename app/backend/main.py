from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch

from .schemas import (
    PredictionRequest,
    PredictionResponse,
    GradCAMRequest,
    GradCAMResponse,
    HealthResponse,
    ErrorResponse,
)
from .predictor import predictor


app = FastAPI(
    title="Alzheimer's MRI Classification API",
    description="API for classifying brain MRI images for Alzheimer's disease detection with Grad-CAM explainability",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        models_loaded=predictor.get_available_models(),
        device=str(predictor.device),
    )


@app.get("/models")
async def list_models():
    """List available models."""
    return {"models": predictor.get_available_models()}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Run inference on a brain MRI image."""
    try:
        result = predictor.predict(request.image, request.model_name)
        return PredictionResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


@app.post("/gradcam", response_model=GradCAMResponse)
async def generate_gradcam(request: GradCAMRequest):
    """Generate Grad-CAM heatmap for a brain MRI image."""
    try:
        cam, predicted_class, confidence = predictor.generate_gradcam(
            request.image, request.model_name, request.target_class
        )
        return GradCAMResponse(
            heatmap=cam.tolist(),
            predicted_class=predicted_class,
            confidence=confidence,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Grad-CAM generation failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
