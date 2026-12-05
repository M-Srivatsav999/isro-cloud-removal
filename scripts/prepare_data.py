"""
Data preparation script.
Generates a synthetic LISS-IV-like training dataset from sample clear images.
Uses GeoTIFF when rasterio is installed, or falls back cleanly to .npy scenes
so the full pipeline can run in lightweight CPU environments too.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --n_images 10 --aux
"""

import argparse
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessing import (
    IncrementalHDF5Writer,
    split_dataset,
    verify_h5_dataset,
    load_config,
)
from src.data.synthetic_clouds import CloudSimulator
from src.utils.geospatial import tile_image, compute_cloud_percentage


def _generate_clear_array(seed: int, height: int = 512, width: int = 512) -> np.ndarray:
    rng = np.random.RandomState(seed)
    image = np.zeros((3, height, width), dtype=np.float32)

    for b in range(3):
        base = rng.rand(height, width).astype(np.float32)
        image[b] = gaussian_filter(base, sigma=18.0) * 0.35 + 0.12

    for _ in range(int(rng.randint(3, 8))):
        r = int(rng.randint(0, height - 80))
        c = int(rng.randint(0, width - 80))
        h = int(rng.randint(40, 80))
        w = int(rng.randint(40, 80))
        image[0, r:r + h, c:c + w] = rng.uniform(0.10, 0.22)
        image[1, r:r + h, c:c + w] = rng.uniform(0.05, 0.14)
        image[2, r:r + h, c:c + w] = rng.uniform(0.45, 0.72)

    for _ in range(int(rng.randint(1, 4))):
        r = int(rng.randint(0, height - 60))
        c = int(rng.randint(0, width - 60))
        h = int(rng.randint(20, 60))
        w = int(rng.randint(20, 60))
        image[0, r:r + h, c:c + w] = rng.uniform(0.03, 0.08)
        image[1, r:r + h, c:c + w] = rng.uniform(0.02, 0.06)
        image[2, r:r + h, c:c + w] = rng.uniform(0.01, 0.04)

    for _ in range(int(rng.randint(1, 4))):
        r = int(rng.randint(0, height - 50))
        c = int(rng.randint(0, width - 50))
        h = int(rng.randint(20, 50))
        w = int(rng.randint(20, 50))
        val = rng.uniform(0.40, 0.68)
        image[0, r:r + h, c:c + w] = val
        image[1, r:r + h, c:c + w] = val * 0.95
        image[2, r:r + h, c:c + w] = val * 0.90

    for b in range(3):
        image[b] = gaussian_filter(image[b], sigma=2.5)
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def create_sample_clear_images(
    output_dir: str,
    n_images: int = 20,
    height: int = 512,
    width: int = 512
) -> list:
    os.makedirs(output_dir, exist_ok=True)
    try:
        from rasterio.crs import CRS
        from rasterio.transform import from_bounds
        from src.utils.geospatial import write_geotiff
        has_rasterio = True
    except ImportError:
        has_rasterio = False

    paths = []
    print(f"Generating {n_images} synthetic clear images (geotiff={has_rasterio})...")
    for i in range(n_images):
        image = _generate_clear_array(i * 13 + 7, height=height, width=width)
        if has_rasterio:
            path = os.path.join(output_dir, f"clear_{i:03d}.tif")
            lon_min = 77.0 + i * 0.08
            lat_min = 17.0 + i * 0.05
            transform = from_bounds(lon_min, lat_min, lon_min + 0.05, lat_min + 0.05, width, height)
            meta = {
                "crs": CRS.from_epsg(4326),
                "transform": transform,
                "width": width,
                "height": height,
                "count": 3,
                "dtype": "float32",
                "driver": "GTiff",
            }
            write_geotiff(path, image, meta)
        else:
            path = os.path.join(output_dir, f"clear_{i:03d}.npy")
            np.save(path, image)
        paths.append(path)

    print(f"  Saved {len(paths)} images to {output_dir}")
    return paths


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images", type=int, default=20)
    parser.add_argument("--aux", action="store_true", help="Include synthetic SAR & temporal modalities")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 60)
    print("ISRO Cloud Removal — Data Preparation")
    print("=" * 60)

    config = load_config("configs/data.yaml")
    sample_dir = "data/raw/sample_clear"
    image_paths = create_sample_clear_images(output_dir=sample_dir, n_images=args.n_images)

    full_h5 = os.path.join(args.output_dir, "full_dataset.h5")
    os.makedirs(args.output_dir, exist_ok=True)

    patch_size = config["data"]["patches"]["size"]
    overlap = config["data"]["patches"]["overlap"]
    min_cloud = config["data"]["patches"]["min_cloud_coverage"]
    max_cloud = config["data"]["patches"]["max_cloud_coverage"]
    simulator = CloudSimulator(seed=42)

    with IncrementalHDF5Writer(full_h5, patch_size=patch_size, flush_every=100, include_aux=args.aux) as writer:
        for scene_idx, path in enumerate(image_paths):
            if path.endswith(".npy"):
                clear = np.load(path).astype(np.float32)
            else:
                from src.utils.geospatial import read_geotiff
                clear, _ = read_geotiff(path)
                clear = np.clip(clear[:3], 0.0, 1.0)

            mask = simulator.generate_mask(clear.shape[1], clear.shape[2])
            cloudy = simulator.apply_clouds(clear, mask)

            c_patches, _ = tile_image(cloudy, patch_size, overlap)
            cl_patches, _ = tile_image(clear, patch_size, overlap)
            m_patches, _ = tile_image(mask[np.newaxis, :, :], patch_size, overlap)

            if args.aux:
                aux = simulator.simulate_auxiliary_modalities(clear)
                s_patches, _ = tile_image(aux["sar"], patch_size, overlap)
                t_patches, _ = tile_image(aux["temporal"], patch_size, overlap)
            else:
                s_patches = [None] * len(c_patches)
                t_patches = [None] * len(c_patches)

            for cp, clp, mp, sp, tp in zip(c_patches, cl_patches, m_patches, s_patches, t_patches):
                pct = compute_cloud_percentage(mp[0])
                if min_cloud * 100.0 <= pct <= max_cloud * 100.0:
                    writer.add(cp, clp, mp, scene_id=scene_idx, sar=sp, temporal=tp)

        total = writer.close()

    print(f"\nGenerated {total} patches -> {full_h5}")
    split_paths = split_dataset(
        h5_path=full_h5,
        output_dir=os.path.join(args.output_dir, "splits"),
        train_ratio=config["data"]["splits"]["train"],
        val_ratio=config["data"]["splits"]["val"],
    )
    for _, p in split_paths.items():
        verify_h5_dataset(p)


if __name__ == "__main__":
    main()
