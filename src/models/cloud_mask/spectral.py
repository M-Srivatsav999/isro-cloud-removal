"""
Spectral thresholding baseline for cloud detection.

Uses band ratios and brightness thresholds to detect clouds.
No training required — acts as a fast baseline and prior.

For LISS-IV (Green, Red, NIR):
- Clouds are bright in all bands
- Vegetation has high NIR, low Red (high NDVI)
- Water has low all bands
- Clouds have low NDVI and high brightness
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional


class SpectralCloudDetector:
    """
    Rule-based cloud detector using spectral indices.
    Works directly on normalized [0,1] imagery.

    Band order assumed: [Green(0), Red(1), NIR(2)]
    """

    def __init__(
        self,
        brightness_threshold: float = 0.6,
        ndvi_threshold: float = 0.1,
        nir_threshold: float = 0.5,
        morph_radius: int = 5
    ):
        self.brightness_threshold = brightness_threshold
        self.ndvi_threshold = ndvi_threshold
        self.nir_threshold = nir_threshold
        self.morph_radius = morph_radius

    def compute_ndvi(
        self,
        red: np.ndarray,
        nir: np.ndarray,
        eps: float = 1e-8
    ) -> np.ndarray:
        """NDVI = (NIR - Red) / (NIR + Red). Range [-1, 1]."""
        return (nir - red) / (nir + red + eps)

    def compute_brightness(self, image: np.ndarray) -> np.ndarray:
        """Mean brightness across all bands."""
        return image.mean(axis=0)

    def detect(self, image: np.ndarray) -> np.ndarray:
        """
        Detect clouds in a normalized image.

        image : (C, H, W) float32 in [0, 1]
        Returns binary mask (H, W) where 1 = cloud.
        """
        if image.shape[0] >= 3:
            green = image[0]
            red = image[1]
            nir = image[2]
        else:
            raise ValueError(f"Need at least 3 bands, got {image.shape[0]}")

        # Brightness criterion: clouds are bright
        brightness = self.compute_brightness(image)
        bright_mask = brightness > self.brightness_threshold

        # NDVI criterion: clouds have low NDVI
        ndvi = self.compute_ndvi(red, nir)
        low_ndvi_mask = ndvi < self.ndvi_threshold

        # NIR criterion: clouds are bright in NIR too
        # (distinguishes clouds from bright urban areas)
        high_nir_mask = nir > self.nir_threshold

        # Combine: bright + low NDVI + high NIR = cloud
        cloud_mask = (bright_mask & low_ndvi_mask & high_nir_mask).astype(
            np.float32
        )

        # Morphological cleanup
        import cv2
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.morph_radius, self.morph_radius)
        )
        cloud_mask = cv2.morphologyEx(cloud_mask, cv2.MORPH_CLOSE, kernel)
        cloud_mask = cv2.morphologyEx(cloud_mask, cv2.MORPH_OPEN, kernel)

        return cloud_mask.astype(np.float32)

    def detect_batch(self, images: np.ndarray) -> np.ndarray:
        """
        Detect clouds in a batch of images.

        images : (B, C, H, W)
        Returns: (B, 1, H, W) binary masks
        """
        masks = []
        for i in range(images.shape[0]):
            mask = self.detect(images[i])
            masks.append(mask[np.newaxis])
        return np.stack(masks, axis=0)

    def detect_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """
        PyTorch-compatible detection.
        x : (B, C, H, W) float tensor
        Returns (B, 1, H, W) float tensor
        """
        images = x.cpu().numpy()
        masks = self.detect_batch(images)
        return torch.from_numpy(masks).float().to(x.device)


class HybridCloudDetector:
    """
    Combines spectral thresholding with learned U-Net mask.
    Spectral mask is used as a prior/initializer.
    Final mask is weighted combination of both.
    """

    def __init__(
        self,
        unet_model,
        spectral_weight: float = 0.3,
        unet_weight: float = 0.7,
        device: str = "cpu"
    ):
        self.spectral = SpectralCloudDetector()
        self.unet = unet_model.to(device)
        self.unet.eval()
        self.spectral_weight = spectral_weight
        self.unet_weight = unet_weight
        self.device = device

    def detect(
        self,
        image: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        image : (C, H, W) float32 normalized
        Returns binary mask (H, W)
        """
        # Spectral prior
        spectral_mask = self.spectral.detect(image)

        # U-Net prediction
        x = torch.from_numpy(image).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            unet_prob = self.unet(x).squeeze(0).squeeze(0).cpu().numpy()

        # Weighted combination
        combined = (
            self.spectral_weight * spectral_mask +
            self.unet_weight * unet_prob
        )
        return (combined > threshold).astype(np.float32)