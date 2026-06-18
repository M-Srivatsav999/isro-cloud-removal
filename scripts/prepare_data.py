"""
Data preparation script.
Generates a synthetic training dataset from sample clear images.

Usage:
    python scripts/prepare_data.py

What it does:
1. Creates sample clear images (synthetic, for testing pipeline)
2. Applies synthetic cloud simulation
3. Tiles into 256x256 patches
4. Saves train/val/test HDF5 files
"""

import os
import sys
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessing import (
    create_synthetic_dataset,
    split_dataset,
    verify_h5_dataset,
    load_config
)
from src.utils.geospatial import write_geotiff
from rasterio.transform import from_bounds
from rasterio.crs import CRS


def create_sample_clear_images(
    output_dir: str,
    n_images: int = 20,
    height: int = 512,
    width: int = 512
) -> list:
    """
    Generate synthetic clear images that mimic LISS-IV spectral properties.
    Used when real data is not yet available.

    Simulates:
    - Band 2 (Green): vegetation + soil reflectance
    - Band 3 (Red):   vegetation red-edge
    - Band 4 (NIR):   high vegetation reflectance
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = []

    print(f"Generating {n_images} synthetic clear images...")

    for i in range(n_images):
        np.random.seed(i * 7)

        # Simulate land cover patches
        image = np.zeros((3, height, width), dtype=np.float32)

        # Background: bare soil
        image[0] = np.random.uniform(0.3, 0.5, (height, width))  # Green
        image[1] = np.random.uniform(0.25, 0.45, (height, width)) # Red
        image[2] = np.random.uniform(0.2, 0.35, (height, width))  # NIR

        # Add vegetation patches (high NIR, low Red)
        n_veg_patches = np.random.randint(3, 8)
        for _ in range(n_veg_patches):
            r = np.random.randint(0, height - 80)
            c = np.random.randint(0, width - 80)
            h = np.random.randint(40, 80)
            w = np.random.randint(40, 80)
            image[0, r:r+h, c:c+w] = np.random.uniform(0.1, 0.2)  # low Green
            image[1, r:r+h, c:c+w] = np.random.uniform(0.05, 0.15) # low Red
            image[2, r:r+h, c:c+w] = np.random.uniform(0.4, 0.7)   # high NIR

        # Add water bodies (low all bands)
        n_water = np.random.randint(1, 4)
        for _ in range(n_water):
            r = np.random.randint(0, height - 60)
            c = np.random.randint(0, width - 60)
            h = np.random.randint(20, 60)
            w = np.random.randint(20, 60)
            image[0, r:r+h, c:c+w] = np.random.uniform(0.02, 0.08)
            image[1, r:r+h, c:c+w] = np.random.uniform(0.02, 0.06)
            image[2, r:r+h, c:c+w] = np.random.uniform(0.01, 0.05)

        # Add urban areas (high all bands, grey-ish)
        n_urban = np.random.randint(1, 3)
        for _ in range(n_urban):
            r = np.random.randint(0, height - 50)
            c = np.random.randint(0, width - 50)
            h = np.random.randint(20, 50)
            w = np.random.randint(20, 50)
            val = np.random.uniform(0.4, 0.7)
            image[0, r:r+h, c:c+w] = val
            image[1, r:r+h, c:c+w] = val * 0.95
            image[2, r:r+h, c:c+w] = val * 0.9

        # Add smooth spatial variation
        from scipy.ndimage import gaussian_filter
        for b in range(3):
            image[b] = gaussian_filter(image[b], sigma=3.0)

        # Clip to valid range
        image = np.clip(image, 0.0, 1.0)

        # Save as GeoTIFF with dummy georeference (India region)
        path = os.path.join(output_dir, f"clear_{i:03d}.tif")

        # Dummy transform: small area in India
        lon_min = 77.0 + i * 0.1
        lat_min = 17.0 + i * 0.05
        lon_max = lon_min + 0.05
        lat_max = lat_min + 0.05

        transform = from_bounds(lon_min, lat_min, lon_max, lat_max, width, height)

        meta = {
            "crs": CRS.from_epsg(4326),
            "transform": transform,
            "width": width,
            "height": height,
            "count": 3,
            "dtype": "float32",
            "driver": "GTiff",
            "bounds": (lon_min, lat_min, lon_max, lat_max)
        }

        write_geotiff(path, image, meta)
        paths.append(path)

    print(f"  Saved {len(paths)} images to {output_dir}")
    return paths


def main():
    print("=" * 60)
    print("ISRO Cloud Removal — Data Preparation")
    print("=" * 60)

    # Load config
    config = load_config("configs/data.yaml")

    # Step 1: Create sample clear images
    sample_dir = "data/raw/sample_clear"
    image_paths = create_sample_clear_images(
        output_dir=sample_dir,
        n_images=20,
        height=512,
        width=512
    )

    # Step 2: Build full HDF5 dataset
    full_h5 = "data/processed/full_dataset.h5"
    os.makedirs("data/processed", exist_ok=True)

    print("\nBuilding HDF5 dataset with synthetic clouds...")
    create_synthetic_dataset(
        clear_image_paths=image_paths,
        output_h5_path=full_h5,
        config=config
    )

    # Step 3: Split into train/val/test
    print("\nSplitting into train/val/test...")
    split_paths = split_dataset(
        h5_path=full_h5,
        output_dir="data/processed/splits",
        train_ratio=config["data"]["splits"]["train"],
        val_ratio=config["data"]["splits"]["val"]
    )

    # Step 4: Verify all splits
    print("\nVerifying splits...")
    for split_name, path in split_paths.items():
        verify_h5_dataset(path)

    print("\n" + "=" * 60)
    print("Data preparation complete.")
    print("=" * 60)
    print("\nFiles created:")
    print(f"  {full_h5}")
    for split_name, path in split_paths.items():
        print(f"  {path}")
    print("\nNext: Phase 2 — Cloud Mask Model")


if __name__ == "__main__":
    main()