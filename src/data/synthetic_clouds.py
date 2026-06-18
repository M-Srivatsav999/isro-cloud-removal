"""
Synthetic cloud generator for training data creation.
Generates realistic cloud masks and applies them to clear images.

Approach:
- Perlin-noise-based cloud shapes (realistic, not blocky)
- Random opacity variation (thin cirrus to thick cumulus)
- Shadow generation based on sun angle
- Cloud brightness modeling (clouds are bright in optical)
"""

import numpy as np
from typing import Tuple, Optional
import cv2
from scipy.ndimage import gaussian_filter


class PerlinNoise:
    """
    Lightweight Perlin-like noise using octaved Gaussian filtering.
    Avoids external noise libraries for portability.
    """

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            np.random.seed(seed)

    def generate(
        self,
        height: int,
        width: int,
        scale: float = 0.3,
        octaves: int = 6,
        persistence: float = 0.5,
        lacunarity: float = 2.0
    ) -> np.ndarray:
        """Generate noise field in [0, 1]."""
        noise = np.zeros((height, width), dtype=np.float32)
        amplitude = 1.0
        frequency = 1.0
        max_val = 0.0

        for _ in range(octaves):
            sigma = max(1.0, (min(height, width) * scale) / frequency)
            layer = np.random.rand(height, width).astype(np.float32)
            layer = gaussian_filter(layer, sigma=sigma)
            noise += amplitude * layer
            max_val += amplitude
            amplitude *= persistence
            frequency *= lacunarity

        # Normalize to [0, 1]
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
        return noise


class CloudSimulator:
    """
    Generates realistic synthetic cloud masks and cloudy images.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
        self.noise_gen = PerlinNoise(seed=seed)

    def generate_mask(
        self,
        height: int,
        width: int,
        cloud_fraction: Optional[float] = None
    ) -> np.ndarray:
        """
        Generate binary cloud mask of shape (H, W).
        1 = cloud, 0 = clear.

        cloud_fraction: target fraction of cloudy pixels (0.1 to 0.8).
        If None, randomly sampled.
        """
        if cloud_fraction is None:
            cloud_fraction = self.rng.uniform(0.1, 0.8)

        # Generate base noise field
        scale = self.rng.uniform(0.2, 0.5)
        noise = self.noise_gen.generate(
            height, width,
            scale=scale,
            octaves=self.rng.randint(4, 8),
            persistence=self.rng.uniform(0.4, 0.6)
        )

        # Threshold to get binary mask
        threshold = np.percentile(noise, (1.0 - cloud_fraction) * 100)
        mask = (noise > threshold).astype(np.float32)

        # Morphological smoothing for realistic cloud edges
        kernel_size = self.rng.randint(5, 15)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Smooth edges
        mask = gaussian_filter(mask, sigma=2.0)
        mask = (mask > 0.5).astype(np.float32)

        return mask

    def generate_shadow_mask(
        self,
        cloud_mask: np.ndarray,
        sun_azimuth: float = 135.0,
        shadow_length: int = 20
    ) -> np.ndarray:
        """
        Generate cloud shadow mask based on sun azimuth angle.
        Shifts cloud mask in the direction opposite to sun.
        """
        # Convert azimuth to offset direction
        angle_rad = np.deg2rad(sun_azimuth)
        dx = int(shadow_length * np.sin(angle_rad))
        dy = int(shadow_length * np.cos(angle_rad))

        h, w = cloud_mask.shape
        shadow = np.zeros_like(cloud_mask)

        # Shift cloud mask to create shadow
        src_rows = slice(max(0, -dy), min(h, h - dy))
        src_cols = slice(max(0, -dx), min(w, w - dx))
        dst_rows = slice(max(0, dy), min(h, h + dy))
        dst_cols = slice(max(0, dx), min(w, w + dx))

        shadow[dst_rows, dst_cols] = cloud_mask[src_rows, src_cols]

        # Remove shadow under cloud
        shadow = np.clip(shadow - cloud_mask, 0, 1)

        # Soften shadow edges
        shadow = gaussian_filter(shadow, sigma=3.0)
        shadow = (shadow > 0.3).astype(np.float32)

        return shadow

    def generate_opacity_map(
        self,
        cloud_mask: np.ndarray
    ) -> np.ndarray:
        """
        Generate per-pixel opacity for realistic cloud thickness variation.
        Returns float map in [0.4, 1.0] within cloud regions.
        """
        h, w = cloud_mask.shape
        opacity_noise = self.noise_gen.generate(h, w, scale=0.4, octaves=4)

        # Scale to [0.4, 1.0] — even thin clouds are partially opaque
        opacity = 0.4 + 0.6 * opacity_noise
        opacity = opacity * cloud_mask

        return opacity.astype(np.float32)

    def apply_clouds(
        self,
        clear_image: np.ndarray,
        cloud_mask: np.ndarray,
        add_shadows: bool = True,
        sun_azimuth: Optional[float] = None
    ) -> np.ndarray:
        """
        Apply synthetic clouds to a clear image.

        clear_image : (C, H, W) float32 in [0, 1]
        cloud_mask  : (H, W) binary float32
        Returns     : (C, H, W) float32 cloudy image
        """
        C, H, W = clear_image.shape
        cloudy = clear_image.copy()

        # Cloud appearance: bright white with slight blue tint
        # Approximate typical cloud reflectance values
        cloud_color = np.array([0.85, 0.90, 0.95], dtype=np.float32)
        if C == 3:
            cloud_color = cloud_color[:C]
        else:
            cloud_color = np.full(C, 0.90, dtype=np.float32)

        # Per-pixel opacity variation
        opacity = self.generate_opacity_map(cloud_mask)  # (H, W)

        # Apply shadows first (underneath clouds)
        if add_shadows:
            if sun_azimuth is None:
                sun_azimuth = self.rng.uniform(90, 270)
            shadow_length = self.rng.randint(10, 40)
            shadow_mask = self.generate_shadow_mask(
                cloud_mask, sun_azimuth, shadow_length
            )
            shadow_strength = self.rng.uniform(0.3, 0.6)
            for c in range(C):
                cloudy[c] = cloudy[c] * (1.0 - shadow_mask * shadow_strength)

        # Apply clouds over shadows
        for c in range(C):
            cloudy[c] = (
                clear_image[c] * (1.0 - opacity) +
                cloud_color[c] * opacity
            )

        # Add slight noise to cloud regions (realistic texture)
        noise = self.rng.normal(0, 0.02, (C, H, W)).astype(np.float32)
        cloud_region = cloud_mask[np.newaxis, :, :]
        cloudy = cloudy + noise * cloud_region
        cloudy = np.clip(cloudy, 0.0, 1.0)

        return cloudy

    def generate_sample(
        self,
        clear_image: np.ndarray,
        cloud_fraction: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Full pipeline: given a clear image, generate a complete training sample.

        Returns:
            cloudy_image : (C, H, W) float32
            cloud_mask   : (1, H, W) float32
            clear_image  : (C, H, W) float32 (same as input)
        """
        _, H, W = clear_image.shape

        mask = self.generate_mask(H, W, cloud_fraction)
        cloudy = self.apply_clouds(clear_image, mask)

        return cloudy, mask[np.newaxis, :, :], clear_image