"""
FastAPI application entry point.

Loads models at startup, registers routers,
configures CORS for Streamlit frontend.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routers import health, inference

# ─────────────────────────────────────────────
# Global model registry
# ─────────────────────────────────────────────
model_registry = {
    "cloud_mask": None,
    "baseline":   None,
    "hybrid":     None
}


def load_models() -> None:
    """Load all available trained models into registry."""
    device = "cpu"

    # Cloud mask model
    mask_ckpt = "models/checkpoints/cloud_mask/best_model.pt"
    if os.path.exists(mask_ckpt):
        from src.models.cloud_mask.unet import CloudMaskUNet
        model = CloudMaskUNet(features=[32, 64, 128, 256])
        ckpt = torch.load(mask_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        model_registry["cloud_mask"] = model
        print(f"  Loaded cloud_mask from epoch {ckpt.get('epoch', '?')}")
    else:
        print(f"  cloud_mask checkpoint not found: {mask_ckpt}")

    # Baseline reconstruction model
    baseline_ckpt = "models/checkpoints/baseline_recon/best_model.pt"
    if os.path.exists(baseline_ckpt):
        from src.models.reconstruction.baseline_unet import (
            BaselineReconstructionUNet
        )
        model = BaselineReconstructionUNet(features=[32, 64, 128, 256])
        ckpt = torch.load(baseline_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        model_registry["baseline"] = model
        print(f"  Loaded baseline from epoch {ckpt.get('epoch', '?')}")
    else:
        print(f"  baseline checkpoint not found: {baseline_ckpt}")

    # Hybrid model
    hybrid_ckpt = "models/checkpoints/hybrid_recon/best_model.pt"
    if os.path.exists(hybrid_ckpt):
        from src.models.reconstruction.hybrid import HybridCloudRemovalModel
        model = HybridCloudRemovalModel(
            features=[32, 64, 128, 256],
            embed_dim=128, num_heads=4
        )
        ckpt = torch.load(hybrid_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        model_registry["hybrid"] = model
        print(f"  Loaded hybrid from epoch {ckpt.get('epoch', '?')}")
    else:
        print(f"  hybrid checkpoint not found: {hybrid_ckpt}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    print("\nLoading models...")
    load_models()
    loaded = sum(1 for v in model_registry.values() if v is not None)
    print(f"  {loaded}/{len(model_registry)} models loaded.\n")
    yield
    print("Shutting down...")


# ─────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────
app = FastAPI(
    title="ISRO Cloud Removal API",
    description=(
        "Generative AI-based cloud removal and reconstruction "
        "for LISS-IV satellite imagery."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# CORS — allow Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Routers
app.include_router(health.router)
app.include_router(inference.router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )