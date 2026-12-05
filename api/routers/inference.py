"""
Inference endpoints for cloud removal.

POST /inference/remove-clouds
    - Upload a cloudy image (PNG, JPG, GeoTIFF) + optional clear reference
    - Runs tiled cloud detection and reconstruction
    - Preserves geospatial CRS & transform when GeoTIFF is uploaded
GET /inference/download/{filename}
    - Download PNG or GeoTIFF output
"""

import os
import tempfile
import time
import uuid
from typing import Optional, Tuple, Dict, Any

import cv2
import numpy as np
import torch
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse

from api.schemas import InferenceResponse, MetricsResponse
from src.models.factory import tiled_cloud_mask, tiled_reconstruct
from src.utils.geospatial import normalize_image, write_geotiff

router = APIRouter()

OUTPUT_DIR = "data/outputs/api"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_image_from_upload(
    file_bytes: bytes,
    filename: str
) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    """
    Load uploaded image into (C, H, W) float32 in [0, 1] plus optional GeoTIFF metadata.
    """
    ext = os.path.splitext(filename)[1].lower()

    if ext in [".tif", ".tiff"]:
        import rasterio

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            with rasterio.open(tmp_path) as src:
                array = src.read().astype(np.float32)
                meta = src.meta.copy()
                meta["crs"] = src.crs
                meta["transform"] = src.transform
                if array.shape[0] > 3:
                    array = array[:3]
                elif array.shape[0] == 1:
                    array = np.repeat(array, 3, axis=0)
        finally:
            os.unlink(tmp_path)

        return normalize_image(array, method="minmax", clip_percentile=1.0, nodata_value=None), meta

    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {filename}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(img, (2, 0, 1)), None


def save_output_image(array: np.ndarray, output_path: str) -> None:
    arr = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    arr_hwc = np.transpose(arr, (1, 2, 0))
    cv2.imwrite(output_path, cv2.cvtColor(arr_hwc, cv2.COLOR_RGB2BGR))


def run_inference(
    image: np.ndarray,
    model_type: str,
    mask_threshold: float,
    use_spectral_blend: bool = True,
    use_onnx: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """
    Run tiled cloud detection and reconstruction for arbitrary image dimensions.
    Supports PyTorch checkpoints or fast CPU ONNX Runtime execution when exported.
    """
    from api.main import model_registry
    from src.models.onnx_runner import ONNXModelRunner, find_onnx_path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    recon_model = model_registry.get(model_type)
    mask_model = model_registry.get("cloud_mask")

    mask_onnx = find_onnx_path("cloud_mask") if use_onnx else None
    recon_onnx = find_onnx_path(model_type) if use_onnx else None

    if mask_onnx is not None:
        prob = ONNXModelRunner(mask_onnx).predict_mask(image, patch_size=256, overlap=32)
        if use_spectral_blend:
            from src.models.cloud_mask.spectral import SpectralCloudDetector
            spec = SpectralCloudDetector().detect(image)
            prob = np.clip(0.7 * prob + 0.3 * spec, 0.0, 1.0)
        mask = (prob > mask_threshold).astype(np.float32)
    elif mask_model is not None:
        prob = tiled_cloud_mask(mask_model, image, patch_size=256, overlap=32, device=device)
        if use_spectral_blend:
            from src.models.cloud_mask.spectral import SpectralCloudDetector
            spec = SpectralCloudDetector().detect(image)
            prob = np.clip(0.7 * prob + 0.3 * spec, 0.0, 1.0)
        mask = (prob > mask_threshold).astype(np.float32)
    else:
        from src.models.cloud_mask.spectral import SpectralCloudDetector
        mask = SpectralCloudDetector().detect(image)

    cloud_pct = float((mask > 0.5).mean() * 100.0)

    if recon_onnx is not None:
        pred = ONNXModelRunner(recon_onnx).predict_reconstruction(image, mask, patch_size=256, overlap=32)
        checkpoint_loaded = True
    elif recon_model is not None:
        pred = tiled_reconstruct(
            recon_model, image, mask, patch_size=256, overlap=32, device=device
        )
        checkpoint_loaded = True
    else:
        pred = image.copy()
        checkpoint_loaded = False

    return pred, mask, cloud_pct, checkpoint_loaded


@router.post("/inference/remove-clouds", response_model=InferenceResponse, tags=["Inference"])
async def remove_clouds(
    file: UploadFile = File(..., description="Cloudy satellite image (PNG, JPG, GeoTIFF)"),
    reference_file: Optional[UploadFile] = File(default=None, description="Optional clear reference for ground-truth metrics"),
    model_type: str = Form(default="baseline"),
    mask_threshold: float = Form(default=0.5),
    use_spectral_blend: bool = Form(default=True),
    use_onnx: bool = Form(default=False),
    return_mask: bool = Form(default=True),
):
    """Remove clouds from uploaded satellite imagery with optional GeoTIFF CRS preservation."""
    t_start = time.time()

    if model_type not in ("baseline", "hybrid"):
        raise HTTPException(status_code=400, detail="model_type must be 'baseline' or 'hybrid'")

    allowed = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}. Use: {allowed}")

    try:
        file_bytes = await file.read()
        image, geo_meta = load_image_from_upload(file_bytes, file.filename or "upload.png")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to load image: {e}")

    try:
        pred, mask, cloud_pct, checkpoint_loaded = run_inference(
            image, model_type, mask_threshold, use_spectral_blend=use_spectral_blend, use_onnx=use_onnx
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    request_id = str(uuid.uuid4())[:8]
    out_filename = f"reconstructed_{request_id}.png"
    out_path = os.path.join(OUTPUT_DIR, out_filename)
    save_output_image(pred, out_path)

    geotiff_filename = None
    crs_str = None
    if geo_meta is not None:
        geotiff_filename = f"reconstructed_{request_id}.tif"
        write_geotiff(os.path.join(OUTPUT_DIR, geotiff_filename), pred, geo_meta)
        crs_str = str(geo_meta.get("crs")) if geo_meta.get("crs") else None

    mask_filename = None
    if return_mask:
        mask_filename = f"mask_{request_id}.png"
        mask_img = np.stack([mask, mask, mask], axis=0)
        save_output_image(mask_img, os.path.join(OUTPUT_DIR, mask_filename))

    metrics_resp = None
    if reference_file is not None:
        try:
            ref_bytes = await reference_file.read()
            ref_img, _ = load_image_from_upload(ref_bytes, reference_file.filename or "ref.png")
            if ref_img.shape == pred.shape:
                from src.evaluation.metrics import (
                    compute_psnr, compute_ssim, compute_sam,
                    compute_rmse, compute_mae, compute_ndvi_error
                )
                metrics_resp = MetricsResponse(
                    psnr=round(compute_psnr(pred, ref_img), 3),
                    ssim=round(compute_ssim(pred, ref_img), 4),
                    sam=round(compute_sam(pred, ref_img), 3),
                    rmse=round(compute_rmse(pred, ref_img), 4),
                    mae=round(compute_mae(pred, ref_img), 4),
                    ndvi_mae=round(compute_ndvi_error(pred, ref_img), 4),
                    cloud_coverage_pct=round(cloud_pct, 2),
                )
        except Exception:
            pass

    elapsed_ms = (time.time() - t_start) * 1000.0
    note = "" if checkpoint_loaded else " (WARNING: no trained checkpoint loaded; returned input)"

    return InferenceResponse(
        status="success",
        model_used=model_type,
        checkpoint_loaded=checkpoint_loaded,
        cloud_coverage_pct=round(cloud_pct, 2),
        processing_time_ms=round(elapsed_ms, 1),
        output_filename=out_filename,
        geotiff_filename=geotiff_filename,
        mask_filename=mask_filename,
        metrics=metrics_resp,
        geospatial_crs=crs_str,
        message=f"Cloud coverage: {cloud_pct:.1f}%. Processed in {elapsed_ms:.0f}ms.{note}",
    )


@router.get("/inference/download/{filename}", tags=["Inference"])
async def download_file(filename: str):
    """Download a processed PNG or GeoTIFF output file."""
    safe = all(c.isalnum() or c in "._-" for c in filename) and ".." not in filename
    if not safe:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    media_type = "image/tiff" if filename.lower().endswith((".tif", ".tiff")) else "image/png"
    return FileResponse(file_path, media_type=media_type, filename=filename)


@router.get("/inference/list-outputs", tags=["Inference"])
async def list_outputs():
    """List all processed PNG and GeoTIFF output files."""
    files = []
    if os.path.exists(OUTPUT_DIR):
        for f in sorted(os.listdir(OUTPUT_DIR)):
            if f.endswith((".png", ".tif", ".tiff")):
                path = os.path.join(OUTPUT_DIR, f)
                files.append({
                    "filename": f,
                    "size_kb": round(os.path.getsize(path) / 1024.0, 1),
                })
    return {"outputs": files, "count": len(files)}
