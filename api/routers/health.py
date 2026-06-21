"""
Health check endpoints.
"""

from fastapi import APIRouter
from api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model availability."""
    from api.main import model_registry
    return HealthResponse(
        status="ok",
        models_loaded={
            name: (model is not None)
            for name, model in model_registry.items()
        },
        device="cpu",
        version="1.0.0"
    )


@router.get("/", tags=["Health"])
async def root():
    return {
        "message": "ISRO Cloud Removal API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }