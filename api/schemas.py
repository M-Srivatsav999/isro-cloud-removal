"""
Pydantic schemas for FastAPI request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from enum import Enum


class ModelType(str, Enum):
    baseline = "baseline"
    hybrid = "hybrid"


class InferenceRequest(BaseModel):
    model_type: ModelType = ModelType.baseline
    mask_threshold: float = Field(
        default=0.5,
        ge=0.0, le=1.0,
        description="Cloud mask threshold (0-1)"
    )
    return_mask: bool = Field(
        default=True,
        description="Include cloud mask in response"
    )
    return_metrics: bool = Field(
        default=False,
        description="Compute and return quality metrics"
    )


class MetricsResponse(BaseModel):
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    sam: Optional[float] = None
    rmse: Optional[float] = None
    mae: Optional[float] = None
    cloud_coverage_pct: float = 0.0


class InferenceResponse(BaseModel):
    status: str = "success"
    model_used: str
    cloud_coverage_pct: float
    processing_time_ms: float
    output_filename: str
    mask_filename: Optional[str] = None
    metrics: Optional[MetricsResponse] = None
    message: str = ""


class HealthResponse(BaseModel):
    status: str = "ok"
    models_loaded: Dict[str, bool] = {}
    device: str = "cpu"
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    status: str = "error"
    message: str
    detail: Optional[str] = None