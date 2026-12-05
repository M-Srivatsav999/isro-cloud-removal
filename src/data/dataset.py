"""
PyTorch Dataset classes for cloud removal training and inference.

Dataset modes:
1. HDF5Dataset      - loads from preprocessed .h5 file (supports optional SAR & temporal)
2. OnTheFlyDataset  - generates synthetic clouds on-the-fly from clear GeoTIFFs
3. InferenceDataset - tiles raw GeoTIFFs for seamless large-scene inference
"""

import os
from typing import Optional, Tuple, Dict, List

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:
    import albumentations as A
    _HAS_ALBUMENTATIONS = True
except ImportError:
    A = None  # type: ignore
    _HAS_ALBUMENTATIONS = False

from src.data.synthetic_clouds import CloudSimulator
from src.utils.geospatial import read_geotiff, normalize_image, tile_image


class _NumpyGeoAugmenter:
    """Lightweight deterministic-safe flip/rotate fallback when albumentations is absent."""

    def __call__(self, **kwargs):
        out = dict(kwargs)
        if np.random.rand() < 0.5:
            out = {k: np.flip(v, axis=1).copy() for k, v in out.items()}
        if np.random.rand() < 0.5:
            out = {k: np.flip(v, axis=0).copy() for k, v in out.items()}
        k_rot = int(np.random.randint(0, 4))
        if k_rot > 0:
            out = {k: np.rot90(v, k=k_rot, axes=(0, 1)).copy() for k, v in out.items()}
        return out


def get_train_transforms(patch_size: int = 256, include_aux: bool = False):
    """
    Training geometric augmentations applied identically to all spatial tensors.
    """
    if not _HAS_ALBUMENTATIONS:
        return _NumpyGeoAugmenter()

    additional_targets = {"clear": "image", "mask": "image"}
    if include_aux:
        additional_targets["sar"] = "image"
        additional_targets["temporal"] = "image"

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Transpose(p=0.3),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=15,
            p=0.3,
            border_mode=0
        ),
    ], additional_targets=additional_targets)


def get_val_transforms(include_aux: bool = False):
    """Validation: no augmentation."""
    if not _HAS_ALBUMENTATIONS:
        return lambda **kwargs: kwargs
    additional_targets = {"clear": "image", "mask": "image"}
    if include_aux:
        additional_targets["sar"] = "image"
        additional_targets["temporal"] = "image"
    return A.Compose([], additional_targets=additional_targets)


class HDF5Dataset(Dataset):
    """
    Loads cloud removal training pairs from HDF5 file.

    HDF5 structure expected:
        /cloudy   : (N, C, H, W) float32
        /clear    : (N, C, H, W) float32
        /mask     : (N, 1, H, W) float32
        /sar      : optional (N, 2, H, W) float32
        /temporal : optional (N, C, H, W) float32
    """

    def __init__(
        self,
        h5_path: str,
        split: str = "train",
        augment: bool = True,
        patch_size: int = 256
    ):
        super().__init__()
        assert os.path.exists(h5_path), f"HDF5 file not found: {h5_path}"

        self.h5_path = h5_path
        self.split = split
        self.augment = augment
        self.patch_size = patch_size

        with h5py.File(h5_path, "r") as f:
            self.length = f["cloudy"].shape[0]
            self.has_sar = "sar" in f
            self.has_temporal = "temporal" in f

        self.include_aux = self.has_sar and self.has_temporal
        self.transform = (
            get_train_transforms(patch_size, include_aux=self.include_aux)
            if augment else get_val_transforms(include_aux=self.include_aux)
        )

        print(
            f"HDF5Dataset [{split}]: {self.length} samples from {h5_path}"
            + (" (with SAR+temporal)" if self.include_aux else "")
        )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        with h5py.File(self.h5_path, "r") as f:
            cloudy = f["cloudy"][idx]
            clear = f["clear"][idx]
            mask = f["mask"][idx]
            sar = f["sar"][idx] if self.has_sar else None
            temporal = f["temporal"][idx] if self.has_temporal else None

        cloudy_hwc = np.transpose(cloudy, (1, 2, 0))
        clear_hwc = np.transpose(clear, (1, 2, 0))
        mask_hwc = np.transpose(mask, (1, 2, 0))

        if self.augment:
            kwargs = {"image": cloudy_hwc, "clear": clear_hwc, "mask": mask_hwc}
            if self.include_aux:
                kwargs["sar"] = np.transpose(sar, (1, 2, 0))
                kwargs["temporal"] = np.transpose(temporal, (1, 2, 0))
            transformed = self.transform(**kwargs)
            cloudy_hwc = transformed["image"]
            clear_hwc = transformed["clear"]
            mask_hwc = transformed["mask"]
            if self.include_aux:
                sar = np.transpose(transformed["sar"], (2, 0, 1))
                temporal = np.transpose(transformed["temporal"], (2, 0, 1))

        item = {
            "cloudy": torch.from_numpy(np.transpose(cloudy_hwc, (2, 0, 1))).float(),
            "clear": torch.from_numpy(np.transpose(clear_hwc, (2, 0, 1))).float(),
            "mask": torch.from_numpy((np.transpose(mask_hwc, (2, 0, 1)) > 0.5).astype(np.float32)).float()
        }
        if sar is not None:
            item["sar"] = torch.from_numpy(np.ascontiguousarray(sar)).float()
        if temporal is not None:
            item["temporal"] = torch.from_numpy(np.ascontiguousarray(temporal)).float()
        return item


class OnTheFlyDataset(Dataset):
    """
    Generates training samples on-the-fly from clear GeoTIFF images.
    """

    def __init__(
        self,
        image_paths: List[str],
        patch_size: int = 256,
        patches_per_image: int = 16,
        augment: bool = True,
        seed: int = 42
    ):
        super().__init__()
        self.image_paths = image_paths
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment
        self.simulator = CloudSimulator(seed=seed)
        self.transform = (
            get_train_transforms(patch_size)
            if augment else get_val_transforms()
        )
        self.index = [
            (img_idx, patch_idx)
            for img_idx in range(len(image_paths))
            for patch_idx in range(patches_per_image)
        ]

        print(
            f"OnTheFlyDataset: {len(self.index)} samples "
            f"({len(image_paths)} images × {patches_per_image} patches)"
        )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_idx, _ = self.index[idx]
        path = self.image_paths[img_idx]

        array, _ = read_geotiff(path)
        if array.shape[0] > 3:
            array = array[:3]

        normalized = normalize_image(array, method="minmax")

        _, H, W = normalized.shape
        if H < self.patch_size or W < self.patch_size:
            pad_h = max(0, self.patch_size - H)
            pad_w = max(0, self.patch_size - W)
            normalized = np.pad(
                normalized, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect"
            )
            _, H, W = normalized.shape

        row = np.random.randint(0, H - self.patch_size + 1)
        col = np.random.randint(0, W - self.patch_size + 1)
        patch = normalized[:, row:row + self.patch_size, col:col + self.patch_size]

        cloudy, mask, clear = self.simulator.generate_sample(patch)

        if self.augment:
            transformed = self.transform(
                image=np.transpose(cloudy, (1, 2, 0)),
                clear=np.transpose(clear, (1, 2, 0)),
                mask=np.transpose(mask, (1, 2, 0))
            )
            cloudy = np.transpose(transformed["image"], (2, 0, 1))
            clear = np.transpose(transformed["clear"], (2, 0, 1))
            mask = np.transpose(transformed["mask"], (2, 0, 1))

        return {
            "cloudy": torch.from_numpy(cloudy).float(),
            "clear": torch.from_numpy(clear).float(),
            "mask": torch.from_numpy(mask).float()
        }


class InferenceDataset(Dataset):
    """
    For running tiled inference on real cloudy GeoTIFF images of any size.
    """

    def __init__(
        self,
        image_path: str,
        patch_size: int = 256,
        overlap: int = 32
    ):
        super().__init__()
        self.image_path = image_path
        self.patch_size = patch_size
        self.overlap = overlap

        array, self.meta = read_geotiff(image_path)
        if array.shape[0] > 3:
            array = array[:3]
        elif array.shape[0] == 1:
            array = np.repeat(array, 3, axis=0)

        self.original_shape = array.shape
        self.normalized = normalize_image(array, method="minmax")
        self.patches, self.positions = tile_image(
            self.normalized, patch_size, overlap
        )

        print(
            f"InferenceDataset: {len(self.patches)} patches "
            f"from {os.path.basename(image_path)}"
        )

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> Dict:
        patch = self.patches[idx]
        row, col = self.positions[idx]
        return {
            "patch": torch.from_numpy(patch).float(),
            "row": row,
            "col": col
        }


def get_dataloaders(
    train_h5: str,
    val_h5: str,
    batch_size: int = 8,
    patch_size: int = 256,
    num_workers: int = 0,
    pin_memory: bool = False
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and val DataLoaders from HDF5 files.
    """
    train_ds = HDF5Dataset(train_h5, split="train", augment=True, patch_size=patch_size)
    val_ds = HDF5Dataset(val_h5, split="val", augment=False, patch_size=patch_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader
