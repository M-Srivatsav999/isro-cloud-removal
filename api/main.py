"""
FastAPI application entry point.
Auto-loads trained checkpoints (matching any encoder feature progression),
registers health and inference routers, and configures CORS.
"""

import os
import sys
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import health, inference
from src.models.factory import load_model_from_checkpoint

model_registry: Dict[str, Optional[torch.nn.Module]] = {
    "cloud_mask": None,
    "baseline": None,
    "hybrid": None,
}
model_info: Dict[str, Dict[str, Any]] = {}


def _resolve_checkpoint(candidates) -> Optional[str]:
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def load_models() -> None:
    """Load all available trained models into registry using shape auto-detection."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    specs = {
        "cloud_mask": [
            "models/checkpoints/cloud_mask/best_model.pt",
        ],
        "baseline": [
            "models/checkpoints/real_baseline/best_model.pt",
            "models/checkpoints/baseline_recon/best_model.pt",
        ],
        "hybrid": [
            "models/checkpoints/real_hybrid/best_model.pt",
            "models/checkpoints/hybrid_recon/best_model.pt",
        ],
    }

    for name, candidates in specs.items():
        ckpt_path = _resolve_checkpoint(candidates)
        if ckpt_path:
            model, info = load_model_from_checkpoint(name, ckpt_path, device=device)
            model_registry[name] = model
            model_info[name] = {
                "loaded": True,
                "checkpoint": ckpt_path,
                "epoch": info.get("epoch"),
                "features": info.get("features"),
                "params": model.count_parameters() if hasattr(model, "count_parameters") else 0,
            }
            print(f"  Loaded {name} from {ckpt_path} (epoch={info.get('epoch')}, features={info.get('features')})")
        else:
            model_registry[name] = None
            model_info[name] = {"loaded": False, "checkpoint": None}
            print(f"  {name} checkpoint not found")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\nLoading models...")
    load_models()
    loaded = sum(1 for v in model_registry.values() if v is not None)
    print(f"  {loaded}/{len(model_registry)} models loaded.\n")
    yield
    print("Shutting down...")


app = FastAPI(
    title="ISRO Cloud Removal API",
    description=(
        "Generative AI-based cloud detection and reconstruction for LISS-IV "
        "and multispectral satellite imagery with GeoTIFF CRS preservation."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(inference.router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
