"""
Real Earth-Observation ingestion utilities for:
1. Sentinel-2 Level-1C/2A (bands B03 Green, B04 Red, B08 NIR -> matching LISS-IV)
2. Sentinel-1 SAR (VV, VH dB -> [0, 1])
3. SEN12MS-CR paired multi-modal dataset builder (S1 + S2 cloudy + S2 clear)
4. NRSC Bhoonidhi LISS-IV 10-bit scene normalization & mask derivation
"""

import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from src.data.preprocessing import IncrementalHDF5Writer, split_dataset
from src.models.cloud_mask.spectral import SpectralCloudDetector
from src.utils.geospatial import read_geotiff, tile_image, compute_cloud_percentage


# Standard Sentinel-2 13-band indices (0-based): B03=2 (Green), B04=3 (Red), B08=7 (NIR)
S2_LISSIV_BAND_INDICES = (2, 3, 7)


def extract_lissiv_equivalent_bands(s2_array: np.ndarray) -> np.ndarray:
    """
    Extract Green, Red, NIR from a multi-band Sentinel-2 stack.
    - If 13 bands (SEN12MS-CR / S2 L1C): selects indices [2, 3, 7] (B03, B04, B08).
    - If 12 bands (S2 L2A): selects indices [2, 3, 7].
    - If already 3 bands: returns as-is.
    """
    if s2_array.shape[0] >= 8:
        return s2_array[list(S2_LISSIV_BAND_INDICES)].astype(np.float32)
    if s2_array.shape[0] >= 3:
        return s2_array[:3].astype(np.float32)
    raise ValueError(f"Expected >=3 bands, got {s2_array.shape[0]}")


def normalize_sentinel2_optical(
    array: np.ndarray,
    reflectance_scale: float = 10000.0,
    max_reflectance: float = 0.5
) -> np.ndarray:
    """
    Normalize Sentinel-2 optical DN/reflectance to [0, 1] preserving inter-band ratios.
    Typical S2 L1C/L2A surface reflectance is scaled by 10000; clear land is ~0-0.5,
    while dense clouds reach 0.8-1.0+.
    """
    arr = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.max() > 1.5:
        arr = arr / reflectance_scale
    return np.clip(arr / max_reflectance, 0.0, 1.0).astype(np.float32)


def normalize_sentinel1_sar(
    sar_array: np.ndarray,
    db_min: float = -25.0,
    db_max: float = 0.0
) -> np.ndarray:
    """
    Normalize Sentinel-1 SAR (VV, VH) from dB [-25, 0] (or linear) into [0, 1].
    """
    sar = np.nan_to_num(sar_array[:2].astype(np.float32), nan=db_min, posinf=db_max, neginf=db_min)
    if sar.min() < 0.0:
        sar = (sar - db_min) / (db_max - db_min)
    elif sar.max() > 1.0:
        sar = sar / (sar.max() + 1e-6)
    return np.clip(sar, 0.0, 1.0).astype(np.float32)


def normalize_lissiv_10bit(array: np.ndarray) -> np.ndarray:
    """Normalize raw 10-bit Resourcesat-2/2A LISS-IV DN [0, 1023] to [0, 1]."""
    arr = np.nan_to_num(array[:3].astype(np.float32), nan=0.0)
    if arr.max() > 1.5:
        arr = arr / 1023.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def derive_cloud_mask_from_pair(
    cloudy: np.ndarray,
    clear: np.ndarray,
    diff_threshold: float = 0.14
) -> np.ndarray:
    """
    Derive binary cloud/haze mask (1, H, W) from paired real cloudy/clear observations
    by combining spectral cloud heuristics with radiometric brightness delta.
    """
    detector = SpectralCloudDetector()
    spec_mask = detector.detect(cloudy)
    brightness_delta = (cloudy.mean(axis=0) - clear.mean(axis=0)) > diff_threshold
    abs_delta = np.abs(cloudy - clear).mean(axis=0) > (diff_threshold * 1.1)
    combined = ((spec_mask > 0.5) | (brightness_delta & abs_delta)).astype(np.float32)
    return combined[np.newaxis, :, :]


def discover_sen12ms_cr_triplets(root_dir: str) -> List[Tuple[str, str, str]]:
    """
    Discover paired (s1, s2_cloudy, s2_clear) GeoTIFF triplets inside a SEN12MS-CR
    directory tree following standard naming (`ROIs*_s1*`, `ROIs*_s2_cloudy*`, `ROIs*_s2*`).
    Returns list of (s1_path, s2_cloudy_path, s2_clear_path).
    """
    cloudy_files = sorted(glob.glob(os.path.join(root_dir, "**", "*s2_cloudy*.tif"), recursive=True))
    triplets: List[Tuple[str, str, str]] = []
    for c_path in cloudy_files:
        clear_path = c_path.replace("s2_cloudy", "s2")
        s1_path = c_path.replace("s2_cloudy", "s1")
        if os.path.exists(clear_path) and os.path.exists(s1_path):
            triplets.append((s1_path, c_path, clear_path))
    return triplets


def build_sen12ms_cr_dataset(
    triplets: List[Tuple[str, str, str]],
    output_dir: str,
    patch_size: int = 256,
    overlap: int = 32,
    min_cloud: float = 0.05,
    max_cloud: float = 0.95,
    flush_every: int = 100
) -> Dict[str, str]:
    """
    Stream paired SEN12MS-CR (S1 + S2 cloudy + S2 clear) GeoTIFF triplets into
    train/val/test HDF5 datasets with LISS-IV-aligned Green/Red/NIR bands + SAR.
    """
    if not triplets:
        raise ValueError("No SEN12MS-CR triplets found.")

    os.makedirs(output_dir, exist_ok=True)
    full_h5 = os.path.join(output_dir, "sen12mscr_full.h5")

    with IncrementalHDF5Writer(
        output_h5_path=full_h5,
        patch_size=patch_size,
        n_bands=3,
        flush_every=flush_every,
        include_aux=True,
    ) as writer:
        for scene_idx, (s1_path, s2_cloudy_path, s2_clear_path) in enumerate(tqdm(triplets, desc="SEN12MS-CR")):
            try:
                s1_raw, _ = read_geotiff(s1_path)
                cloudy_raw, _ = read_geotiff(s2_cloudy_path)
                clear_raw, _ = read_geotiff(s2_clear_path)

                sar = normalize_sentinel1_sar(s1_raw)
                cloudy = normalize_sentinel2_optical(extract_lissiv_equivalent_bands(cloudy_raw))
                clear = normalize_sentinel2_optical(extract_lissiv_equivalent_bands(clear_raw))
                mask = derive_cloud_mask_from_pair(cloudy, clear)

                c_patches, _ = tile_image(cloudy, patch_size, overlap)
                cl_patches, _ = tile_image(clear, patch_size, overlap)
                m_patches, _ = tile_image(mask, patch_size, overlap)
                s_patches, _ = tile_image(sar, patch_size, overlap)

                for cp, clp, mp, sp in zip(c_patches, cl_patches, m_patches, s_patches):
                    pct = compute_cloud_percentage(mp[0])
                    if min_cloud * 100.0 <= pct <= max_cloud * 100.0:
                        writer.add(cp, clp, mp, scene_id=scene_idx, sar=sp, temporal=clp)
            except Exception as e:
                print(f"Skipping scene {s2_cloudy_path}: {e}")
                continue

        total = writer.close()

    if total == 0:
        raise ValueError("No valid SEN12MS-CR patches met cloud coverage thresholds.")

    return split_dataset(full_h5, os.path.join(output_dir, "splits"), chunk_size=flush_every)
