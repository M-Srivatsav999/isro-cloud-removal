"""
Pydantic schemas for FastAPI request/response validation.
"""

from enum import Enum
from typing import Optional, Dict, Any

from pydantic import BaseModel, ConfigDict, Field


class ModelType(str, Enum):
    baseline = "baseline"
    hybrid = "hybrid"


class InferenceRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_type: ModelType = ModelType.baseline
    mask_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    return_mask: bool = Field(default=True)
    return_metrics: bool = Field(default=False)


class MetricsResponse(BaseModel):
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    sam: Optional[float] = None
    rmse: Optional[float] = None
    mae: Optional[float] = None
    ndvi_mae: Optional[float] = None
    cloud_coverage_pct: float = 0.0


class InferenceResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str = "success"
    model_used: str
    checkpoint_loaded: bool = False
    cloud_coverage_pct: float
    processing_time_ms: float
    output_filename: str
    geotiff_filename: Optional[str] = None
    mask_filename: Optional[str] = None
    metrics: Optional[MetricsResponse] = None
    geospatial_crs: Optional[str] = None
    message: str = ""


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str = "ok"
    models_loaded: Dict[str, bool] = {}
    model_details: Dict[str, Dict[str, Any]] = {}
    device: str = "cpu"
    version: str = "2.0.0"


class ErrorResponse(BaseModel):
    status: str = "error"
    message: str
    detail: Optional[str] = None
