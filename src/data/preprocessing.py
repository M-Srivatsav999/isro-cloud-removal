"""
Preprocessing pipeline for LISS-IV, Sentinel-2, and EuroSAT imagery.
Handles loading, normalization, co-registration, streaming HDF5 creation
(OOM-safe for Colab), and leak-free train/val/test splitting.
"""

import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import h5py
import numpy as np
import yaml
from tqdm import tqdm

from src.utils.geospatial import (
    read_geotiff,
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
    Used to align Sentinel-1 SAR with Sentinel-2 / LISS-IV optical.
    """
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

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


class IncrementalHDF5Writer:
    """
    Memory-safe streaming HDF5 dataset writer.
    Appends buffered batches into resizable chunked datasets and flushes
    periodically so RAM usage stays bounded (~<150 MB regardless of dataset size).
    """

    def __init__(
        self,
        output_h5_path: str,
        patch_size: int = 256,
        n_bands: int = 3,
        flush_every: int = 100,
        include_aux: bool = False,
        compression: str = "gzip"
    ):
        self.output_h5_path = output_h5_path
        self.patch_size = patch_size
        self.n_bands = n_bands
        self.flush_every = flush_every
        self.include_aux = include_aux
        self.compression = compression

        parent = os.path.dirname(output_h5_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        self._h5 = h5py.File(output_h5_path, "w")
        self._datasets = {
            "cloudy": self._create_ds("cloudy", (0, n_bands, patch_size, patch_size)),
            "clear": self._create_ds("clear", (0, n_bands, patch_size, patch_size)),
            "mask": self._create_ds("mask", (0, 1, patch_size, patch_size)),
            "scene_id": self._h5.create_dataset(
                "scene_id", shape=(0,), maxshape=(None,), dtype="int32", chunks=(256,)
            ),
        }
        if include_aux:
            self._datasets["sar"] = self._create_ds("sar", (0, 2, patch_size, patch_size))
            self._datasets["temporal"] = self._create_ds("temporal", (0, n_bands, patch_size, patch_size))

        self._buffers: Dict[str, list] = {k: [] for k in self._datasets}
        self.total_written = 0
        self._closed = False

    def _create_ds(self, name: str, init_shape: Tuple[int, ...]):
        return self._h5.create_dataset(
            name,
            shape=init_shape,
            maxshape=(None, *init_shape[1:]),
            dtype="float32",
            chunks=(min(16, self.flush_every), *init_shape[1:]),
            compression=self.compression,
            compression_opts=4 if self.compression == "gzip" else None,
        )

    def add(
        self,
        cloudy: np.ndarray,
        clear: np.ndarray,
        mask: np.ndarray,
        scene_id: int = 0,
        sar: Optional[np.ndarray] = None,
        temporal: Optional[np.ndarray] = None
    ) -> None:
        self._buffers["cloudy"].append(cloudy.astype(np.float32, copy=False))
        self._buffers["clear"].append(clear.astype(np.float32, copy=False))
        self._buffers["mask"].append(mask.astype(np.float32, copy=False))
        self._buffers["scene_id"].append(int(scene_id))
        if self.include_aux:
            if sar is None or temporal is None:
                raise ValueError("sar and temporal must be provided when include_aux=True")
            self._buffers["sar"].append(sar.astype(np.float32, copy=False))
            self._buffers["temporal"].append(temporal.astype(np.float32, copy=False))

        if len(self._buffers["cloudy"]) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        n_buf = len(self._buffers["cloudy"])
        if n_buf == 0:
            return

        new_total = self.total_written + n_buf
        for key, buf in self._buffers.items():
            ds = self._datasets[key]
            ds.resize(new_total, axis=0)
            arr = np.array(buf, dtype="int32" if key == "scene_id" else "float32")
            ds[self.total_written:new_total] = arr
            buf.clear()

        self.total_written = new_total
        self._h5.flush()

    def close(self) -> int:
        if self._closed:
            return self.total_written
        self.flush()
        self._h5.attrs["n_samples"] = self.total_written
        self._h5.attrs["patch_size"] = self.patch_size
        self._h5.attrs["n_bands"] = self.n_bands
        self._h5.attrs["include_aux"] = self.include_aux
        self._h5.close()
        self._closed = True
        return self.total_written

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.close()
        elif not self._closed:
            self._h5.close()
            self._closed = True


def create_synthetic_dataset(
    clear_image_paths: List[str],
    output_h5_path: str,
    config: dict,
    cloud_simulator=None,
    flush_every: int = 100,
    include_aux: bool = False
) -> int:
    """
    Streamingly build an HDF5 dataset from clear GeoTIFF images.
    Never holds all patches in RAM — safe for large datasets and Colab free tier.
    """
    from src.data.synthetic_clouds import CloudSimulator

    if cloud_simulator is None:
        cloud_simulator = CloudSimulator()

    patch_size = config["data"]["patches"]["size"]
    overlap = config["data"]["patches"]["overlap"]
    min_cloud = config["data"]["patches"]["min_cloud_coverage"]
    max_cloud = config["data"]["patches"]["max_cloud_coverage"]

    print(f"Processing {len(clear_image_paths)} images (streaming HDF5)...")

    with IncrementalHDF5Writer(
        output_h5_path=output_h5_path,
        patch_size=patch_size,
        n_bands=3,
        flush_every=flush_every,
        include_aux=include_aux
    ) as writer:
        for scene_idx, img_path in enumerate(tqdm(clear_image_paths)):
            try:
                array, _ = read_geotiff(img_path)
                if array.shape[0] > 3:
                    array = array[:3]
                elif array.shape[0] == 1:
                    array = np.repeat(array, 3, axis=0)

                normalized = normalize_image(
                    array,
                    method=config["data"]["normalization"]["method"],
                    clip_percentile=config["data"]["normalization"]["clip_percentile"]
                )

                if normalized.shape[1] < patch_size or normalized.shape[2] < patch_size:
                    continue

                mask = cloud_simulator.generate_mask(
                    height=normalized.shape[1],
                    width=normalized.shape[2]
                )
                cloudy = cloud_simulator.apply_clouds(normalized, mask)

                clear_patches, _ = tile_image(normalized, patch_size, overlap)
                cloudy_patches, _ = tile_image(cloudy, patch_size, overlap)
                mask_patches, _ = tile_image(mask[np.newaxis, :, :], patch_size, overlap)

                if include_aux:
                    aux = cloud_simulator.simulate_auxiliary_modalities(normalized)
                    sar_patches, _ = tile_image(aux["sar"], patch_size, overlap)
                    temp_patches, _ = tile_image(aux["temporal"], patch_size, overlap)
                else:
                    sar_patches = [None] * len(clear_patches)
                    temp_patches = [None] * len(clear_patches)

                for cp, clp, mp, sp, tp in zip(
                    cloudy_patches, clear_patches, mask_patches, sar_patches, temp_patches
                ):
                    cloud_pct = compute_cloud_percentage(mp[0])
                    if min_cloud * 100.0 <= cloud_pct <= max_cloud * 100.0:
                        writer.add(cp, clp, mp, scene_id=scene_idx, sar=sp, temporal=tp)

            except Exception as e:
                print(f"  Skipping {img_path}: {e}")
                continue

        total = writer.close()

    if total == 0:
        raise ValueError("No valid patches generated. Check input images.")

    print(f"\nGenerated {total} patches -> {output_h5_path}")
    return total


def create_eurosat_dataset(
    root_dir: str,
    output_h5_path: str,
    max_samples: int = 5000,
    patch_size: int = 256,
    min_cloud: float = 0.10,
    max_cloud: float = 0.85,
    flush_every: int = 100,
    seed: int = 42,
    download: bool = True,
    include_aux: bool = False
) -> int:
    """
    Build a streaming HDF5 dataset from torchvision's EuroSAT Sentinel-2 dataset.
    Flushes to disk every `flush_every` samples so RAM stays < 300 MB on Colab.
    """
    from torchvision import datasets, transforms
    from src.data.synthetic_clouds import CloudSimulator

    dataset = datasets.EuroSAT(
        root=root_dir,
        download=download,
        transform=transforms.Compose([
            transforms.Resize((patch_size, patch_size)),
            transforms.ToTensor()
        ])
    )

    rng = np.random.RandomState(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    indices = indices[:min(max_samples, len(dataset))]

    simulator = CloudSimulator(seed=seed)
    print(f"Building EuroSAT HDF5 ({len(indices)} candidate images, flush_every={flush_every})...")

    with IncrementalHDF5Writer(
        output_h5_path=output_h5_path,
        patch_size=patch_size,
        n_bands=3,
        flush_every=flush_every,
        include_aux=include_aux
    ) as writer:
        for i, idx in enumerate(tqdm(indices, desc="EuroSAT")):
            img_t, _ = dataset[int(idx)]
            img = img_t.numpy().astype(np.float32)

            # Per-image contrast normalization preserving spectral balance
            img = normalize_image(img, method="minmax", clip_percentile=1.0, nodata_value=None)
            cloudy, mask, clear = simulator.generate_sample(img)
            cloud_frac = float(mask[0].mean())

            if min_cloud <= cloud_frac <= max_cloud:
                aux = simulator.simulate_auxiliary_modalities(clear) if include_aux else {}
                writer.add(
                    cloudy, clear, mask,
                    scene_id=int(idx),
                    sar=aux.get("sar"),
                    temporal=aux.get("temporal")
                )

        total = writer.close()

    if total == 0:
        raise ValueError("No EuroSAT patches satisfied cloud coverage bounds.")

    print(f"\nSaved {total} EuroSAT samples -> {output_h5_path}")
    return total


def split_dataset(
    h5_path: str,
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    chunk_size: int = 100,
    group_by_scene: bool = True
) -> Dict[str, str]:
    """
    Chunk-copy HDF5 dataset into train/val/test HDF5 files without loading
    the entire dataset into RAM.
    When `group_by_scene=True` and `/scene_id` has > 1 unique scene, splits at
    the scene level so overlapping patches from the same image never leak across splits.
    """
    rng = np.random.RandomState(seed)

    with h5py.File(h5_path, "r") as f:
        n = f["cloudy"].shape[0]
        if n == 0:
            raise ValueError(f"Empty dataset: {h5_path}")

        has_scene = "scene_id" in f
        unique_scenes = np.unique(f["scene_id"][:]) if has_scene else np.array([])

        if group_by_scene and has_scene and len(unique_scenes) >= 3:
            scenes = unique_scenes.copy()
            rng.shuffle(scenes)
            n_tr_s = max(1, int(len(scenes) * train_ratio))
            n_va_s = max(1, int(len(scenes) * val_ratio))
            if n_tr_s + n_va_s >= len(scenes):
                n_va_s = max(1, len(scenes) - n_tr_s - 1)

            scene_splits = {
                "train": set(scenes[:n_tr_s].tolist()),
                "val": set(scenes[n_tr_s:n_tr_s + n_va_s].tolist()),
                "test": set(scenes[n_tr_s + n_va_s:].tolist()),
            }
            all_scene_ids = f["scene_id"][:]
            splits = {
                k: np.where(np.isin(all_scene_ids, list(s_set)))[0]
                for k, s_set in scene_splits.items()
            }
        else:
            indices = rng.permutation(n)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            splits = {
                "train": np.sort(indices[:n_train]),
                "val": np.sort(indices[n_train:n_train + n_val]),
                "test": np.sort(indices[n_train + n_val:])
            }

        data_keys = [k for k in ["cloudy", "clear", "mask", "sar", "temporal", "scene_id"] if k in f]
        output_paths = {}
        os.makedirs(output_dir, exist_ok=True)

        for split_name, split_indices in splits.items():
            split_indices = np.sort(split_indices)
            out_path = os.path.join(output_dir, f"{split_name}.h5")
            n_split = len(split_indices)

            with h5py.File(out_path, "w") as out_f:
                for key in data_keys:
                    src_ds = f[key]
                    out_ds = out_f.create_dataset(
                        key,
                        shape=(n_split, *src_ds.shape[1:]),
                        dtype=src_ds.dtype,
                        chunks=(min(16, max(1, n_split)), *src_ds.shape[1:]) if n_split > 0 else None,
                        compression="gzip" if key != "scene_id" else None
                    )
                    for start in range(0, n_split, chunk_size):
                        end = min(start + chunk_size, n_split)
                        batch_idx = split_indices[start:end]
                        out_ds[start:end] = src_ds[batch_idx]

                out_f.attrs["n_samples"] = n_split
                out_f.attrs["split"] = split_name
                out_f.attrs["patch_size"] = f.attrs.get("patch_size", 256)
                out_f.attrs["include_aux"] = "sar" in data_keys

            output_paths[split_name] = out_path
            print(f"  {split_name}: {n_split} samples -> {out_path}")

    return output_paths


def verify_h5_dataset(h5_path: str) -> None:
    """Print dataset statistics for verification."""
    with h5py.File(h5_path, "r") as f:
        print(f"\nDataset: {h5_path}")
        print(f"  Samples : {f.attrs.get('n_samples', '?')}")
        for key in ["cloudy", "clear", "mask", "sar", "temporal"]:
            if key in f and f[key].shape[0] > 0:
                d = f[key]
                print(
                    f"  {key:8s}: shape={d.shape}, "
                    f"min={d[0].min():.3f}, max={d[0].max():.3f}"
                )
