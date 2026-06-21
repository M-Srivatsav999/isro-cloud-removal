"""
Inference endpoints for cloud removal.

POST /inference/remove-clouds
    - Upload a cloudy image (PNG or GeoTIFF)
    - Returns reconstructed cloud-free image

GET /inference/download/{filename}
    - Download a processed output file
"""

import os
import time
import uuid
import numpy as np
import torch
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from typing import Optional
import cv2
import json

from api.schemas import InferenceResponse, MetricsResponse, ModelType

router = APIRouter()

# Output directory for processed files
OUTPUT_DIR = "data/outputs/api"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_image_from_upload(file_bytes: bytes, filename: str) -> np.ndarray:
    """
    Load uploaded image into numpy array (C, H, W) float32 in [0,1].
    Supports: PNG, JPG, TIF/TIFF.
    """
    ext = os.path.splitext(filename)[1].lower()

    if ext in [".tif", ".tiff"]:
        # Save temp file and read with rasterio
        import rasterio
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            with rasterio.open(tmp_path) as src:
                array = src.read().astype(np.float32)
                # Use first 3 bands
                if array.shape[0] > 3:
                    array = array[:3]
                elif array.shape[0] == 1:
                    array = np.repeat(array, 3, axis=0)
        finally:
            os.unlink(tmp_path)

        # Normalize to [0,1]
        for b in range(array.shape[0]):
            band = array[b]
            band_min, band_max = band.min(), band.max()
            if band_max > band_min:
                array[b] = (band - band_min) / (band_max - band_min)

        return array

    else:
        # PNG/JPG via OpenCV
        arr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not decode image: {filename}")

        # BGR -> RGB, HWC -> CHW, normalize
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # (3, H, W)

        return img


def save_output_image(array: np.ndarray, output_path: str) -> None:
    """
    Save (C, H, W) float32 array as PNG.
    """
    arr = np.clip(array, 0, 1)
    arr = (arr * 255).astype(np.uint8)
    arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
    arr_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, arr_bgr)


def run_inference(
    image: np.ndarray,
    model_type: str,
    mask_threshold: float
):
    """
    Run cloud removal inference pipeline.

    Returns:
        pred      : (C, H, W) reconstructed image
        mask      : (H, W) binary cloud mask
        cloud_pct : float cloud coverage percentage
    """
    from api.main import model_registry
    from src.models.cloud_mask.unet import CloudMaskUNet

    # Get reconstruction model
    recon_model = model_registry.get(model_type)
    mask_model  = model_registry.get("cloud_mask")

    image_t = torch.from_numpy(image).unsqueeze(0).float()

    # Step 1: Cloud detection
    if mask_model is not None:
        with torch.no_grad():
            mask_prob = mask_model(image_t)
        mask_binary = (mask_prob > mask_threshold).float()
    else:
        # Fallback: spectral thresholding
        from src.models.cloud_mask.spectral import SpectralCloudDetector
        detector = SpectralCloudDetector()
        mask_np = detector.detect(image)
        mask_binary = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).float()

    cloud_pct = float(mask_binary.mean().item() * 100)

    # Step 2: Reconstruction
    if recon_model is not None:
        with torch.no_grad():
            if hasattr(recon_model, "optical_encoder"):
                pred_t = recon_model(
                    image_t, mask_binary,
                    sar=None, temporal=None
                )
            else:
                pred_t = recon_model(image_t, mask_binary)
    else:
        # Fallback: return original image
        pred_t = image_t

    pred = pred_t.squeeze(0).numpy()
    mask = mask_binary.squeeze().numpy()

    return pred, mask, cloud_pct


@router.post(
    "/inference/remove-clouds",
    response_model=InferenceResponse,
    tags=["Inference"]
)
async def remove_clouds(
    file: UploadFile = File(..., description="Cloudy satellite image"),
    model_type: str = Form(default="baseline"),
    mask_threshold: float = Form(default=0.5),
    return_mask: bool = Form(default=True),
    return_metrics: bool = Form(default=False)
):
    """
    Remove clouds from uploaded satellite imagery.

    - **file**: PNG, JPG, or GeoTIFF image
    - **model_type**: baseline or hybrid
    - **mask_threshold**: cloud detection threshold (0-1)
    - **return_mask**: include cloud mask in response
    - **return_metrics**: compute quality metrics (requires clear reference)
    """
    t_start = time.time()

    # Validate file type
    allowed = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Use: {allowed}"
        )

    # Read file
    try:
        file_bytes = await file.read()
        image = load_image_from_upload(file_bytes, file.filename)
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to load image: {str(e)}"
        )

    # Run inference
    try:
        pred, mask, cloud_pct = run_inference(
            image, model_type, mask_threshold
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}"
        )

    # Save outputs
    request_id = str(uuid.uuid4())[:8]
    out_filename  = f"reconstructed_{request_id}.png"
    mask_filename = f"mask_{request_id}.png"

    out_path  = os.path.join(OUTPUT_DIR, out_filename)
    mask_path = os.path.join(OUTPUT_DIR, mask_filename)

    save_output_image(pred, out_path)

    if return_mask:
        mask_img = np.stack([mask, mask, mask], axis=0)
        save_output_image(mask_img, mask_path)

    elapsed_ms = (time.time() - t_start) * 1000

    # Compute metrics if requested
    metrics_resp = None
    if return_metrics:
        from src.evaluation.metrics import compute_psnr, compute_ssim, compute_sam, compute_rmse, compute_mae
        metrics_resp = MetricsResponse(
            cloud_coverage_pct=cloud_pct
        )

    return InferenceResponse(
        status="success",
        model_used=model_type,
        cloud_coverage_pct=round(cloud_pct, 2),
        processing_time_ms=round(elapsed_ms, 1),
        output_filename=out_filename,
        mask_filename=mask_filename if return_mask else None,
        metrics=metrics_resp,
        message=f"Cloud coverage: {cloud_pct:.1f}%. "
                f"Processed in {elapsed_ms:.0f}ms."
    )


@router.get(
    "/inference/download/{filename}",
    tags=["Inference"]
)
async def download_file(filename: str):
    """Download a processed output file."""
    # Security: only allow alphanumeric + underscore + dot
    safe = all(c.isalnum() or c in "._-" for c in filename)
    if not safe:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        file_path,
        media_type="image/png",
        filename=filename
    )


@router.get("/inference/list-outputs", tags=["Inference"])
async def list_outputs():
    """List all processed output files."""
    files = []
    if os.path.exists(OUTPUT_DIR):
        for f in os.listdir(OUTPUT_DIR):
            if f.endswith(".png"):
                path = os.path.join(OUTPUT_DIR, f)
                files.append({
                    "filename": f,
                    "size_kb": round(os.path.getsize(path) / 1024, 1)
                })
    return {"outputs": files, "count": len(files)}