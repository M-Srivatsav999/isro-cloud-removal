"""
Preprocessing pipeline for LISS-IV and Sentinel imagery.
Handles loading, normalization, co-registration, and patch extraction.
"""

import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, calculate_default_transform
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm
import yaml
import h5py

from src.utils.geospatial import (
    read_geotiff,
    write_geotiff,
    normalize_image,
    tile_image,
    compute_cloud_percentage
)


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def resample_to_match(
    source_array: np.ndarray,
    source_meta: dict,
    target_meta: dict
) -> np.ndarray:
    """
    Resample source array to match target spatial resolution and extent.
    Used to align Sentinel-1 SAR with Sentinel-2 optical.
    """
    target_h = target_meta["height"]
    target_w = target_meta["width"]
    n_bands = source_array.shape[0]

    resampled = np.zeros((n_bands, target_h, target_w), dtype=np.float32)

    for i in range(n_bands):
        reproject(
            source=source_array[i],
            destination=resampled[i],
            src_transform=source_meta["transform"],
            src_crs=source_meta["crs"],
            dst_transform=target_meta["transform"],
            dst_crs=target_meta["crs"],
            resampling=Resampling.bilinear
        )

    return resampled


def create_synthetic_dataset(
    clear_image_paths: List[str],
    output_h5_path: str,
    config: dict,
    cloud_simulator=None
) -> None:
    """
    Build an HDF5 dataset from clear images by:
    1. Loading each clear image
    2. Normalizing it
    3. Generating a synthetic cloud mask
    4. Applying clouds to create cloudy version
    5. Tiling into patches
    6. Saving to HDF5

    HDF5 structure:
        /cloudy   : (N, C, H, W) float32
        /clear    : (N, C, H, W) float32
        /mask     : (N, 1, H, W) float32
    """
    from src.data.synthetic_clouds import CloudSimulator

    if cloud_simulator is None:
        cloud_simulator = CloudSimulator()

    patch_size = config["data"]["patches"]["size"]
    overlap = config["data"]["patches"]["overlap"]
    min_cloud = config["data"]["patches"]["min_cloud_coverage"]
    max_cloud = config["data"]["patches"]["max_cloud_coverage"]

    all_cloudy = []
    all_clear = []
    all_masks = []

    print(f"Processing {len(clear_image_paths)} images...")

    for img_path in tqdm(clear_image_paths):
        try:
            array, meta = read_geotiff(img_path)

            # Use first 3 bands only (Green, Red, NIR)
            if array.shape[0] > 3:
                array = array[:3]

            # Normalize to [0, 1]
            normalized = normalize_image(
                array,
                method=config["data"]["normalization"]["method"],
                clip_percentile=config["data"]["normalization"]["clip_percentile"]
            )

            # Skip tiny images
            if normalized.shape[1] < patch_size or normalized.shape[2] < patch_size:
                continue

            # Generate synthetic cloud mask
            mask = cloud_simulator.generate_mask(
                height=normalized.shape[1],
                width=normalized.shape[2]
            )

            # Apply clouds to clear image
            cloudy = cloud_simulator.apply_clouds(normalized, mask)

            # Tile into patches
            clear_patches, positions = tile_image(normalized, patch_size, overlap)
            cloudy_patches, _ = tile_image(cloudy, patch_size, overlap)
            mask_patches, _ = tile_image(
                mask[np.newaxis, :, :], patch_size, overlap
            )

            for cp, clp, mp in zip(cloudy_patches, clear_patches, mask_patches):
                cloud_pct = compute_cloud_percentage(mp[0])

                # Only keep patches with meaningful cloud coverage
                if min_cloud * 100 <= cloud_pct <= max_cloud * 100:
                    all_cloudy.append(cp)
                    all_clear.append(clp)
                    all_masks.append(mp)

        except Exception as e:
            print(f"  Skipping {img_path}: {e}")
            continue

    if len(all_cloudy) == 0:
        raise ValueError("No valid patches generated. Check input images.")

    # Stack into arrays
    cloudy_arr = np.stack(all_cloudy, axis=0).astype(np.float32)
    clear_arr = np.stack(all_clear, axis=0).astype(np.float32)
    mask_arr = np.stack(all_masks, axis=0).astype(np.float32)

    print(f"\nGenerated {len(all_cloudy)} patches")
    print(f"  Cloudy shape : {cloudy_arr.shape}")
    print(f"  Clear shape  : {clear_arr.shape}")
    print(f"  Mask shape   : {mask_arr.shape}")

    # Save to HDF5
    os.makedirs(os.path.dirname(output_h5_path), exist_ok=True)
    with h5py.File(output_h5_path, "w") as f:
        f.create_dataset("cloudy", data=cloudy_arr, compression="gzip")
        f.create_dataset("clear", data=clear_arr, compression="gzip")
        f.create_dataset("mask", data=mask_arr, compression="gzip")
        f.attrs["n_samples"] = len(all_cloudy)
        f.attrs["patch_size"] = patch_size
        f.attrs["n_bands"] = 3

    print(f"\nDataset saved to: {output_h5_path}")


def split_dataset(
    h5_path: str,
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, str]:
    """
    Split HDF5 dataset into train/val/test HDF5 files.
    Returns dict of split name -> file path.
    """
    np.random.seed(seed)

    with h5py.File(h5_path, "r") as f:
        n = f["cloudy"].shape[0]
        indices = np.random.permutation(n)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits = {
            "train": indices[:n_train],
            "val": indices[n_train:n_train + n_val],
            "test": indices[n_train + n_val:]
        }

        output_paths = {}
        os.makedirs(output_dir, exist_ok=True)

        for split_name, split_indices in splits.items():
            split_indices = np.sort(split_indices)
            out_path = os.path.join(output_dir, f"{split_name}.h5")

            with h5py.File(out_path, "w") as out_f:
                out_f.create_dataset(
                    "cloudy",
                    data=f["cloudy"][split_indices],
                    compression="gzip"
                )
                out_f.create_dataset(
                    "clear",
                    data=f["clear"][split_indices],
                    compression="gzip"
                )
                out_f.create_dataset(
                    "mask",
                    data=f["mask"][split_indices],
                    compression="gzip"
                )
                out_f.attrs["n_samples"] = len(split_indices)
                out_f.attrs["split"] = split_name

            output_paths[split_name] = out_path
            print(f"  {split_name}: {len(split_indices)} samples -> {out_path}")

    return output_paths


def verify_h5_dataset(h5_path: str) -> None:
    """Print dataset statistics for verification."""
    with h5py.File(h5_path, "r") as f:
        print(f"\nDataset: {h5_path}")
        print(f"  Samples : {f.attrs.get('n_samples', '?')}")
        for key in ["cloudy", "clear", "mask"]:
            if key in f:
                d = f[key]
                print(f"  {key:8s}: shape={d.shape}, "
                      f"min={d[0].min():.3f}, max={d[0].max():.3f}")