"""
Geospatial utility functions for LISS-IV imagery processing.
Handles CRS, reprojection, normalization, and GeoTIFF I/O.
"""

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.crs import CRS
import os
from typing import Tuple, Optional, Dict, Any


def read_geotiff(path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Read a GeoTIFF file and return array + metadata.
    Returns array of shape (bands, height, width).
    """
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
    Write array to GeoTIFF preserving spatial metadata.
    Array shape: (bands, height, width).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out_meta = meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": array.shape[0],
        "height": array.shape[1],
        "width": array.shape[2],
        "compress": compress,
    })
    # Remove keys rasterio doesn't accept in open()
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
    Reproject image to UTM CRS at target resolution.
    Automatically selects the correct UTM zone.
    """
    src_crs = meta["crs"]
    if src_crs is None:
        src_crs = CRS.from_epsg(4326)

    bounds = meta["bounds"]
    lon_center = (bounds.left + bounds.right) / 2
    lat_center = (bounds.bottom + bounds.top) / 2

    # Auto-select UTM zone
    utm_zone = int((lon_center + 180) / 6) + 1
    hemisphere = "north" if lat_center >= 0 else "south"
    epsg = 32600 + utm_zone if hemisphere == "north" else 32700 + utm_zone
    dst_crs = CRS.from_epsg(epsg)

    transform, width, height = calculate_default_transform(
        src_crs, dst_crs,
        array.shape[2], array.shape[1],
        left=bounds.left, bottom=bounds.bottom,
        right=bounds.right, top=bounds.top,
        resolution=target_resolution
    )

    reprojected = np.zeros(
        (array.shape[0], height, width), dtype=np.float32
    )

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
    bit_depth: int = 10
) -> np.ndarray:
    """
    Normalize image array to [0, 1].
    Handles LISS-IV 10-bit and Sentinel-2 16-bit data.
    """
    array = array.astype(np.float32)
    normalized = np.zeros_like(array)

    for b in range(array.shape[0]):
        band = array[b].copy()

        # Clip outliers
        low = np.percentile(band[band > 0], clip_percentile)
        high = np.percentile(band[band > 0], 100 - clip_percentile)
        band = np.clip(band, low, high)

        if method == "minmax":
            band_min = band.min()
            band_max = band.max()
            if band_max - band_min > 0:
                normalized[b] = (band - band_min) / (band_max - band_min)
            else:
                normalized[b] = np.zeros_like(band)

        elif method == "zscore":
            mean = band.mean()
            std = band.std()
            if std > 0:
                normalized[b] = (band - mean) / std
            else:
                normalized[b] = np.zeros_like(band)

        elif method == "bitdepth":
            max_val = float(2 ** bit_depth - 1)
            normalized[b] = band / max_val

    return normalized


def tile_image(
    array: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32
) -> Tuple[list, list]:
    """
    Tile a large image into overlapping patches.
    Returns list of patches and their (row, col) positions.
    """
    _, h, w = array.shape
    stride = patch_size - overlap
    patches = []
    positions = []

    for row in range(0, h - patch_size + 1, stride):
        for col in range(0, w - patch_size + 1, stride):
            patch = array[:, row:row + patch_size, col:col + patch_size]
            patches.append(patch)
            positions.append((row, col))

    return patches, positions


def reconstruct_from_tiles(
    patches: list,
    positions: list,
    original_shape: Tuple[int, int, int],
    patch_size: int = 256,
    overlap: int = 32
) -> np.ndarray:
    """
    Reconstruct full image from overlapping patches using averaging.
    """
    bands, h, w = original_shape
    output = np.zeros((bands, h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    for patch, (row, col) in zip(patches, positions):
        output[:, row:row + patch_size, col:col + patch_size] += patch
        count[row:row + patch_size, col:col + patch_size] += 1

    count = np.maximum(count, 1)
    output /= count[np.newaxis, :, :]

    return output


def compute_cloud_percentage(mask: np.ndarray) -> float:
    """
    Compute percentage of cloud pixels in a binary mask.
    mask: (H, W) binary array where 1 = cloud.
    """
    return float(mask.sum()) / float(mask.size) * 100.0