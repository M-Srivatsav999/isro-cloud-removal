"""
Fast CPU inference wrapper using ONNX Runtime for exported cloud-mask and
reconstruction models.
"""

import os
from typing import Optional

import numpy as np

from src.utils.geospatial import tile_image, reconstruct_from_tiles


class ONNXModelRunner:
    """Loads an exported .onnx file with ONNX Runtime and runs tiled inference."""

    def __init__(self, onnx_path: str):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        import onnxruntime as ort

        self.onnx_path = onnx_path
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name

    def predict_mask(self, image: np.ndarray, patch_size: int = 256, overlap: int = 32) -> np.ndarray:
        """Predict cloud probability map (H, W) from (C, H, W) image."""
        _, h, w = image.shape
        if h == patch_size and w == patch_size:
            out = self.session.run(
                [self.output_name],
                {self.input_names[0]: image[np.newaxis, ...].astype(np.float32)},
            )[0]
            return np.clip(out[0, 0], 0.0, 1.0)

        patches, positions = tile_image(image, patch_size=patch_size, overlap=overlap)
        prob_patches = []
        for p in patches:
            out = self.session.run(
                [self.output_name],
                {self.input_names[0]: p[np.newaxis, ...].astype(np.float32)},
            )[0]
            prob_patches.append(out[0])
        merged = reconstruct_from_tiles(prob_patches, positions, (1, h, w), patch_size=patch_size, overlap=overlap)
        return np.clip(merged[0], 0.0, 1.0)

    def predict_reconstruction(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        patch_size: int = 256,
        overlap: int = 32,
    ) -> np.ndarray:
        """Reconstruct (C, H, W) image given (H, W) binary cloud mask."""
        c, h, w = image.shape
        if h == patch_size and w == patch_size:
            out = self.session.run(
                [self.output_name],
                {
                    self.input_names[0]: image[np.newaxis, ...].astype(np.float32),
                    self.input_names[1]: mask[np.newaxis, np.newaxis, ...].astype(np.float32),
                },
            )[0]
            return np.clip(out[0], 0.0, 1.0)

        img_patches, positions = tile_image(image, patch_size=patch_size, overlap=overlap)
        msk_patches, _ = tile_image(mask[np.newaxis, :, :], patch_size=patch_size, overlap=overlap)
        out_patches = []
        for ip, mp in zip(img_patches, msk_patches):
            out = self.session.run(
                [self.output_name],
                {
                    self.input_names[0]: ip[np.newaxis, ...].astype(np.float32),
                    self.input_names[1]: mp[np.newaxis, ...].astype(np.float32),
                },
            )[0]
            out_patches.append(out[0])

        merged = reconstruct_from_tiles(out_patches, positions, (c, h, w), patch_size=patch_size, overlap=overlap)
        m3 = mask[np.newaxis, :, :]
        return np.clip(image * (1.0 - m3) + merged * m3, 0.0, 1.0)


def find_onnx_path(model_type: str) -> Optional[str]:
    mapping = {
        "cloud_mask": "models/onnx/cloud_mask.onnx",
        "baseline": "models/onnx/baseline_recon.onnx",
        "hybrid": "models/onnx/hybrid_recon.onnx",
    }
    p = mapping.get(model_type)
    return p if p and os.path.exists(p) else None
