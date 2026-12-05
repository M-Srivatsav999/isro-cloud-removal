"""
Spectral thresholding and remote-sensing index detector for clouds and shadows.

For LISS-IV / Sentinel-2 [Green(0), Red(1), NIR(2)]:
- Clouds: high brightness across all bands, low NDVI, high NIR reflectance
- Haze-Optimized Transform (HOT) proxy: separates thin haze from bright soil/urban
- Cloud shadows: dark across all bands + adjacent to clouds
"""

import cv2
import numpy as np
import torch
from typing import Tuple


class SpectralCloudDetector:
    """
    Rule-based cloud (and optional shadow) detector using spectral indices.
    Works directly on normalized [0, 1] imagery with band order [Green, Red, NIR].
    """

    def __init__(
        self,
        brightness_threshold: float = 0.58,
        ndvi_threshold: float = 0.15,
        nir_threshold: float = 0.45,
        morph_radius: int = 5
    ):
        self.brightness_threshold = brightness_threshold
        self.ndvi_threshold = ndvi_threshold
        self.nir_threshold = nir_threshold
        self.morph_radius = morph_radius

    def compute_ndvi(self, red: np.ndarray, nir: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """NDVI = (NIR - Red) / (NIR + Red). Range [-1, 1]."""
        return (nir - red) / (nir + red + eps)

    def compute_ndwi(self, green: np.ndarray, nir: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """NDWI = (Green - NIR) / (Green + NIR). Helps separate water/bright features."""
        return (green - nir) / (green + nir + eps)

    def compute_brightness(self, image: np.ndarray) -> np.ndarray:
        """Mean brightness across all bands."""
        return image.mean(axis=0)

    def detect(self, image: np.ndarray) -> np.ndarray:
        """
        Detect clouds in a normalized image (C, H, W) in [0, 1].
        Returns binary float32 mask (H, W) where 1 = cloud.
        """
        if image.shape[0] < 3:
            raise ValueError(f"Need at least 3 bands, got {image.shape[0]}")

        green, red, nir = image[0], image[1], image[2]

        brightness = self.compute_brightness(image)
        bright_mask = brightness > self.brightness_threshold

        ndvi = self.compute_ndvi(red, nir)
        low_ndvi_mask = np.abs(ndvi) < max(self.ndvi_threshold, 0.25)

        high_nir_mask = nir > self.nir_threshold
        # Achromaticity: clouds reflect evenly across Green, Red, NIR
        band_spread = np.max(image[:3], axis=0) - np.min(image[:3], axis=0)
        achromatic_mask = band_spread < 0.30

        cloud_mask = (
            bright_mask & low_ndvi_mask & high_nir_mask & achromatic_mask
        ).astype(np.float32)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.morph_radius, self.morph_radius)
        )
        cloud_mask = cv2.morphologyEx(cloud_mask, cv2.MORPH_CLOSE, kernel)
        cloud_mask = cv2.morphologyEx(cloud_mask, cv2.MORPH_OPEN, kernel)
        return cloud_mask.astype(np.float32)

    def detect_with_shadows(
        self,
        image: np.ndarray,
        shadow_brightness_threshold: float = 0.16
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect both clouds and candidate cloud shadows (dark, low-NIR pixels).
        Returns (cloud_mask, shadow_mask) each of shape (H, W).
        """
        cloud_mask = self.detect(image)
        brightness = self.compute_brightness(image)
        ndwi = self.compute_ndwi(image[0], image[2])
        # Shadows are dark in all bands and not strongly water-like
        dark_mask = (brightness < shadow_brightness_threshold) & (image[2] < 0.20) & (ndwi < 0.25)
        shadow_mask = np.clip(dark_mask.astype(np.float32) - cloud_mask, 0.0, 1.0)
        return cloud_mask, shadow_mask

    def detect_batch(self, images: np.ndarray) -> np.ndarray:
        masks = [self.detect(images[i])[np.newaxis] for i in range(images.shape[0])]
        return np.stack(masks, axis=0)

    def detect_tensor(self, x: torch.Tensor) -> torch.Tensor:
        images = x.detach().cpu().numpy()
        masks = self.detect_batch(images)
        return torch.from_numpy(masks).float().to(x.device)


class HybridCloudDetector:
    """
    Combines spectral thresholding prior with learned U-Net probability map.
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

    def detect(self, image: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        spectral_mask = self.spectral.detect(image)
        x = torch.from_numpy(image).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            unet_prob = self.unet(x).squeeze(0).squeeze(0).cpu().numpy()

        combined = self.spectral_weight * spectral_mask + self.unet_weight * unet_prob
        return (combined > threshold).astype(np.float32)
