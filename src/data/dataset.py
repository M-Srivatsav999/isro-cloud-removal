"""
PyTorch Dataset classes for cloud removal training.

Two dataset modes:
1. HDF5Dataset     - loads from preprocessed .h5 file (fast, for training)
2. InferenceDataset - loads raw GeoTIFF for inference (no labels needed)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import os
from typing import Optional, Tuple, Dict, List
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.data.synthetic_clouds import CloudSimulator
from src.utils.geospatial import read_geotiff, normalize_image, tile_image


# ─────────────────────────────────────────────
# Augmentation pipelines
# ─────────────────────────────────────────────

def get_train_transforms(patch_size: int = 256) -> A.Compose:
    """
    Training augmentations.
    Applied identically to cloudy, clear, and mask.
    """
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
    ], additional_targets={
        "clear": "image",
        "mask": "image"
    })


def get_val_transforms() -> A.Compose:
    """Validation: no augmentation."""
    return A.Compose([],
        additional_targets={
            "clear": "image",
            "mask": "image"
        }
    )


# ─────────────────────────────────────────────
# HDF5 Dataset (training + validation)
# ─────────────────────────────────────────────

class HDF5Dataset(Dataset):
    """
    Loads cloud removal training pairs from HDF5 file.

    HDF5 structure expected:
        /cloudy : (N, C, H, W) float32
        /clear  : (N, C, H, W) float32
        /mask   : (N, 1, H, W) float32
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

        # Open once to get length, then close
        # (reopen per worker in __getitem__ for multiprocessing safety)
        with h5py.File(h5_path, "r") as f:
            self.length = f["cloudy"].shape[0]

        self.transform = (
            get_train_transforms(patch_size)
            if augment else get_val_transforms()
        )

        print(f"HDF5Dataset [{split}]: {self.length} samples from {h5_path}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Open HDF5 per call (safe for DataLoader multiprocessing)
        with h5py.File(self.h5_path, "r") as f:
            cloudy = f["cloudy"][idx]   # (C, H, W)
            clear = f["clear"][idx]     # (C, H, W)
            mask = f["mask"][idx]       # (1, H, W)

        # Convert to HWC for albumentations
        cloudy_hwc = np.transpose(cloudy, (1, 2, 0))  # (H, W, C)
        clear_hwc = np.transpose(clear, (1, 2, 0))    # (H, W, C)
        mask_hwc = np.transpose(mask, (1, 2, 0))      # (H, W, 1)

        if self.augment:
            transformed = self.transform(
                image=cloudy_hwc,
                clear=clear_hwc,
                mask=mask_hwc
            )
            cloudy_hwc = transformed["image"]
            clear_hwc = transformed["clear"]
            mask_hwc = transformed["mask"]

        # Back to CHW tensors
        cloudy_t = torch.from_numpy(
            np.transpose(cloudy_hwc, (2, 0, 1))
        ).float()
        clear_t = torch.from_numpy(
            np.transpose(clear_hwc, (2, 0, 1))
        ).float()
        mask_t = torch.from_numpy(
            np.transpose(mask_hwc, (2, 0, 1))
        ).float()

        return {
            "cloudy": cloudy_t,   # (C, H, W)
            "clear": clear_t,     # (C, H, W)
            "mask": mask_t        # (1, H, W)
        }


# ─────────────────────────────────────────────
# On-the-fly Dataset (no preprocessing needed)
# ─────────────────────────────────────────────

class OnTheFlyDataset(Dataset):
    """
    Generates training samples on-the-fly from clear GeoTIFF images.
    No preprocessing step needed — useful for quick experiments.

    Loads clear images, generates synthetic clouds at runtime.
    Slower than HDF5Dataset but requires no disk preprocessing.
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

        # Build index: (image_idx, patch_idx)
        self.index = [
            (img_idx, patch_idx)
            for img_idx in range(len(image_paths))
            for patch_idx in range(patches_per_image)
        ]

        print(f"OnTheFlyDataset: {len(self.index)} samples "
              f"({len(image_paths)} images × {patches_per_image} patches)")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_idx, patch_idx = self.index[idx]
        path = self.image_paths[img_idx]

        array, _ = read_geotiff(path)
        if array.shape[0] > 3:
            array = array[:3]

        normalized = normalize_image(array, method="minmax")

        # Random crop
        _, H, W = normalized.shape
        if H < self.patch_size or W < self.patch_size:
            # Pad if needed
            pad_h = max(0, self.patch_size - H)
            pad_w = max(0, self.patch_size - W)
            normalized = np.pad(
                normalized,
                ((0, 0), (0, pad_h), (0, pad_w)),
                mode="reflect"
            )
            _, H, W = normalized.shape

        row = np.random.randint(0, H - self.patch_size + 1)
        col = np.random.randint(0, W - self.patch_size + 1)
        patch = normalized[:, row:row + self.patch_size, col:col + self.patch_size]

        # Generate synthetic clouds
        cloudy, mask, clear = self.simulator.generate_sample(patch)

        # Augment
        if self.augment:
            cloudy_hwc = np.transpose(cloudy, (1, 2, 0))
            clear_hwc = np.transpose(clear, (1, 2, 0))
            mask_hwc = np.transpose(mask, (1, 2, 0))

            transformed = self.transform(
                image=cloudy_hwc,
                clear=clear_hwc,
                mask=mask_hwc
            )
            cloudy = np.transpose(transformed["image"], (2, 0, 1))
            clear = np.transpose(transformed["clear"], (2, 0, 1))
            mask = np.transpose(transformed["mask"], (2, 0, 1))

        return {
            "cloudy": torch.from_numpy(cloudy).float(),
            "clear": torch.from_numpy(clear).float(),
            "mask": torch.from_numpy(mask).float()
        }


# ─────────────────────────────────────────────
# Inference Dataset (no labels)
# ─────────────────────────────────────────────

class InferenceDataset(Dataset):
    """
    For running inference on real cloudy GeoTIFF images.
    Tiles the image into patches, returns patches + positions.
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

        self.original_shape = array.shape
        self.normalized = normalize_image(array, method="minmax")
        self.patches, self.positions = tile_image(
            self.normalized, patch_size, overlap
        )

        print(f"InferenceDataset: {len(self.patches)} patches "
              f"from {os.path.basename(image_path)}")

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


# ─────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────

def get_dataloaders(
    train_h5: str,
    val_h5: str,
    batch_size: int = 8,
    patch_size: int = 256,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and val DataLoaders from HDF5 files.
    num_workers=0 for Windows compatibility.
    """
    train_ds = HDF5Dataset(train_h5, split="train", augment=True,
                           patch_size=patch_size)
    val_ds = HDF5Dataset(val_h5, split="val", augment=False,
                         patch_size=patch_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )

    return train_loader, val_loader