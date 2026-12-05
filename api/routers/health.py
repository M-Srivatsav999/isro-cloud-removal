"""
Health check endpoints.
"""

import torch
from fastapi import APIRouter
from api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and loaded model metadata."""
    from api.main import model_registry, model_info

    return HealthResponse(
        status="ok",
        models_loaded={name: (model is not None) for name, model in model_registry.items()},
        model_details=model_info,
        device="cuda" if torch.cuda.is_available() else "cpu",
        version="2.0.0",
    )


@router.get("/", tags=["Health"])
async def root():
    return {
        "message": "ISRO Cloud Removal API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
    }
