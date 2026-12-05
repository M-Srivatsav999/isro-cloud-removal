"""
Geospatial utility functions for LISS-IV and Sentinel imagery processing.
Handles CRS, reprojection, normalization, seamless overlapping tiling,
spectral indices, and GeoTIFF I/O.
"""

import os
from typing import Tuple, Dict, Any, List, Optional

import numpy as np

try:
    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from rasterio.crs import CRS
    _HAS_RASTERIO = True
except ImportError:
    rasterio = None  # type: ignore
    _HAS_RASTERIO = False


def _require_rasterio():
    if not _HAS_RASTERIO:
        raise ImportError("rasterio is required for GeoTIFF I/O and reprojection. Install with: pip install rasterio")


def read_geotiff(path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Read a GeoTIFF file and return float32 array + spatial metadata.
    Returns array of shape (bands, height, width).
    """
    _require_rasterio()
    with rasterio.open(path) as src:
        array = src.read().astype(np.float32)
        meta = src.meta.copy()
        meta["bounds"] = src.bounds
        meta["crs"] = src.crs
        meta["transform"] = src.transform
        meta["nodata"] = src.nodata
    return array, meta


def write_geotiff(
    path: str,
    array: np.ndarray,
    meta: Dict[str, Any],
    compress: str = "lzw"
) -> None:
    """
    Write array to GeoTIFF preserving spatial metadata (CRS, affine transform).
    Array shape: (bands, height, width).
    """
    _require_rasterio()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    out_meta = meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": array.shape[0],
        "height": array.shape[1],
        "width": array.shape[2],
        "compress": compress,
    })
    for key in ["bounds", "nodata"]:
        out_meta.pop(key, None)

    with rasterio.open(path, "w", **out_meta) as dst:
        dst.write(array.astype(np.float32))


def reproject_to_utm(
    array: np.ndarray,
    meta: Dict[str, Any],
    target_resolution: float = 10.0
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Reproject image to auto-selected UTM CRS at target resolution.
    """
    _require_rasterio()
    src_crs = meta.get("crs") or CRS.from_epsg(4326)

    bounds = meta["bounds"]
    lon_center = (bounds.left + bounds.right) / 2.0
    lat_center = (bounds.bottom + bounds.top) / 2.0

    utm_zone = int((lon_center + 180.0) / 6.0) + 1
    hemisphere = "north" if lat_center >= 0 else "south"
    epsg = (32600 if hemisphere == "north" else 32700) + utm_zone
    dst_crs = CRS.from_epsg(epsg)

    transform, width, height = calculate_default_transform(
        src_crs, dst_crs,
        array.shape[2], array.shape[1],
        left=bounds.left, bottom=bounds.bottom,
        right=bounds.right, top=bounds.top,
        resolution=target_resolution
    )

    reprojected = np.zeros((array.shape[0], height, width), dtype=np.float32)

    for i in range(array.shape[0]):
        reproject(
            source=array[i],
            destination=reprojected[i],
            src_transform=meta["transform"],
            src_crs=src_crs,
            dst_transform=transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear
        )

    new_meta = meta.copy()
    new_meta.update({
        "crs": dst_crs,
        "transform": transform,
        "width": width,
        "height": height,
        "bounds": rasterio.transform.array_bounds(height, width, transform)
    })

    return reprojected, new_meta


def normalize_image(
    array: np.ndarray,
    method: str = "minmax",
    clip_percentile: float = 2.0,
    bit_depth: int = 10,
    nodata_value: Optional[float] = 0.0
) -> np.ndarray:
    """
    Normalize image array to [0, 1] (or zero-mean unit-var for zscore).
    Handles LISS-IV 10-bit, Sentinel-2 16-bit, and constant/all-zero bands safely.
    """
    array = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    normalized = np.zeros_like(array, dtype=np.float32)

    for b in range(array.shape[0]):
        band = array[b].copy()

        if clip_percentile > 0:
            valid = band[band != nodata_value] if nodata_value is not None else band
            if valid.size == 0:
                valid = band
            low = np.percentile(valid, clip_percentile)
            high = np.percentile(valid, 100.0 - clip_percentile)
            if high > low:
                band = np.clip(band, low, high)

        if method == "minmax":
            band_min = float(band.min())
            band_max = float(band.max())
            if band_max - band_min > 1e-8:
                normalized[b] = (band - band_min) / (band_max - band_min)
            else:
                normalized[b] = np.zeros_like(band)

        elif method == "zscore":
            mean = float(band.mean())
            std = float(band.std())
            if std > 1e-8:
                normalized[b] = (band - mean) / std
            else:
                normalized[b] = np.zeros_like(band)

        elif method == "bitdepth":
            max_val = float(2 ** bit_depth - 1)
            normalized[b] = np.clip(band / max_val, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown normalization method: {method}")

    return normalized


def _compute_tile_starts(length: int, patch_size: int, stride: int) -> List[int]:
    """Compute tile start coordinates covering [0, length) including right/bottom edge."""
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def tile_image(
    array: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """
    Tile an image into overlapping patches covering 100% of the spatial extent.
    If the image is smaller than patch_size, reflection-pads it cleanly.
    Returns list of patches (C, patch_size, patch_size) and (row, col) positions.
    """
    _, h, w = array.shape
    if overlap >= patch_size:
        raise ValueError(f"overlap ({overlap}) must be < patch_size ({patch_size})")

    stride = patch_size - overlap
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h > 0 or pad_w > 0:
        array = np.pad(array, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        _, h, w = array.shape

    row_starts = _compute_tile_starts(h, patch_size, stride)
    col_starts = _compute_tile_starts(w, patch_size, stride)

    patches = []
    positions = []
    for row in row_starts:
        for col in col_starts:
            patches.append(array[:, row:row + patch_size, col:col + patch_size])
            positions.append((row, col))

    return patches, positions


def _hann_blend_window(patch_size: int, overlap: int) -> np.ndarray:
    """Create a 2D raised-cosine feathering window to eliminate tile seam artifacts."""
    if overlap <= 0:
        return np.ones((patch_size, patch_size), dtype=np.float32)

    win_1d = np.ones(patch_size, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, overlap + 1) / (overlap + 1)))
    win_1d[:overlap] = ramp
    win_1d[-overlap:] = ramp[::-1]
    window = np.outer(win_1d, win_1d).astype(np.float32)
    return np.maximum(window, 1e-3)


def reconstruct_from_tiles(
    patches: List[np.ndarray],
    positions: List[Tuple[int, int]],
    original_shape: Tuple[int, int, int],
    patch_size: int = 256,
    overlap: int = 32,
    smooth_blend: bool = True
) -> np.ndarray:
    """
    Reconstruct full image from overlapping patches using cosine-feathered blending.
    Handles edge-covering tiles and images smaller than patch_size seamlessly.
    """
    bands, orig_h, orig_w = original_shape
    work_h = max(orig_h, patch_size)
    work_w = max(orig_w, patch_size)

    output = np.zeros((bands, work_h, work_w), dtype=np.float32)
    weight_acc = np.zeros((work_h, work_w), dtype=np.float32)

    window = _hann_blend_window(patch_size, overlap) if smooth_blend else np.ones(
        (patch_size, patch_size), dtype=np.float32
    )

    for patch, (row, col) in zip(patches, positions):
        output[:, row:row + patch_size, col:col + patch_size] += patch * window[np.newaxis, :, :]
        weight_acc[row:row + patch_size, col:col + patch_size] += window

    weight_acc = np.maximum(weight_acc, 1e-6)
    output /= weight_acc[np.newaxis, :, :]

    return output[:, :orig_h, :orig_w]


def compute_cloud_percentage(mask: np.ndarray) -> float:
    """
    Compute percentage of cloud pixels in a binary mask.
    mask: (H, W) binary array where 1 = cloud.
    """
    return float((mask > 0.5).mean() * 100.0)


def compute_ndvi(image: np.ndarray, red_idx: int = 1, nir_idx: int = 2, eps: float = 1e-6) -> np.ndarray:
    """
    Compute Normalized Difference Vegetation Index (NDVI) for LISS-IV / Sentinel-2.
    Assumes band order [Green(0), Red(1), NIR(2)]. Returns values in [-1, 1].
    """
    red = image[red_idx].astype(np.float32)
    nir = image[nir_idx].astype(np.float32)
    return (nir - red) / (nir + red + eps)


def compute_ndwi(image: np.ndarray, green_idx: int = 0, nir_idx: int = 2, eps: float = 1e-6) -> np.ndarray:
    """
    Compute McFeeters Normalized Difference Water Index (NDWI) = (Green - NIR) / (Green + NIR).
    Assumes band order [Green(0), Red(1), NIR(2)]. Returns values in [-1, 1].
    """
    green = image[green_idx].astype(np.float32)
    nir = image[nir_idx].astype(np.float32)
    return (green - nir) / (green + nir + eps)
