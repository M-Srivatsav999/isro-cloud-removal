"""
Physically grounded synthetic cloud and shadow generator for satellite imagery.

Simulates realistic atmospheric degradation across optical / LISS-IV bands:
- Multi-octave Perlin-like cloud shapes (thin cirrus + dense cumulus)
- Beer-Lambert atmospheric attenuation and semi-transparent haze edges
- Sun-azimuth geometry cloud shadows projected onto clear background
- Subtle spatial texture and spectral variation inside cloud tops
- Optional synthetic SAR (VV/VH backscatter proxy) & temporal prior generator
  for multi-modal ablation and pipeline verification
"""

from typing import Tuple, Optional, Dict

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


class PerlinNoise:
    """
    Lightweight Perlin-like noise using octaved Gaussian filtering.
    Uses an explicit RandomState so multi-worker/reproducible runs don't collide.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)

    def generate(
        self,
        height: int,
        width: int,
        scale: float = 0.3,
        octaves: int = 6,
        persistence: float = 0.5,
        lacunarity: float = 2.0
    ) -> np.ndarray:
        """
        Generate normalized multi-octave noise field in [0, 1].
        Uses multi-resolution downsampling for large Gaussian sigmas (>4px),
        yielding ~50x speedup over full-resolution huge-kernel convolutions.
        """
        noise = np.zeros((height, width), dtype=np.float32)
        amplitude = 1.0
        frequency = 1.0

        for _ in range(octaves):
            sigma = max(1.0, (min(height, width) * scale) / frequency)
            if sigma > 4.0:
                ds = max(1, int(sigma / 3.0))
                gh = max(4, height // ds)
                gw = max(4, width // ds)
                low_res = self.rng.rand(gh, gw).astype(np.float32)
                low_res = gaussian_filter(low_res, sigma=sigma / ds)
                layer = cv2.resize(low_res, (width, height), interpolation=cv2.INTER_CUBIC)
            else:
                layer = self.rng.rand(height, width).astype(np.float32)
                layer = gaussian_filter(layer, sigma=sigma)
            noise += amplitude * layer
            amplitude *= persistence
            frequency *= lacunarity

        n_min, n_max = float(noise.min()), float(noise.max())
        return (noise - n_min) / (n_max - n_min + 1e-8)


class CloudSimulator:
    """
    Generates realistic synthetic clouds, atmospheric haze, shadows, and binary masks.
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
        Generate binary cloud mask of shape (H, W) with values in {0.0, 1.0}.
        """
        if cloud_fraction is None:
            cloud_fraction = float(self.rng.uniform(0.12, 0.78))

        scale = float(self.rng.uniform(0.18, 0.50))
        noise = self.noise_gen.generate(
            height, width,
            scale=scale,
            octaves=int(self.rng.randint(4, 8)),
            persistence=float(self.rng.uniform(0.42, 0.62))
        )

        threshold = np.percentile(noise, (1.0 - cloud_fraction) * 100.0)
        mask = (noise > threshold).astype(np.float32)

        kernel_size = int(self.rng.randint(5, 15))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        mask = gaussian_filter(mask, sigma=2.0)
        return (mask > 0.5).astype(np.float32)

    def generate_shadow_mask(
        self,
        cloud_mask: np.ndarray,
        sun_azimuth: float = 135.0,
        shadow_length: int = 20
    ) -> np.ndarray:
        """
        Generate cloud shadow mask projected opposite to sun azimuth.
        """
        angle_rad = np.deg2rad(sun_azimuth)
        dx = int(shadow_length * np.sin(angle_rad))
        dy = int(shadow_length * np.cos(angle_rad))

        h, w = cloud_mask.shape
        shadow = np.zeros_like(cloud_mask, dtype=np.float32)

        src_rows = slice(max(0, -dy), min(h, h - dy))
        src_cols = slice(max(0, -dx), min(w, w - dx))
        dst_rows = slice(max(0, dy), min(h, h + dy))
        dst_cols = slice(max(0, dx), min(w, w + dx))

        shadow[dst_rows, dst_cols] = cloud_mask[src_rows, src_cols]
        shadow = np.clip(shadow - cloud_mask, 0.0, 1.0)
        shadow = gaussian_filter(shadow, sigma=3.0)
        return np.clip(shadow, 0.0, 1.0).astype(np.float32)

    def generate_opacity_map(
        self,
        cloud_mask: np.ndarray,
        cloud_type: str = "mixed"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate soft alpha opacity map and broader thin-cirrus halo map.
        Returns:
            alpha : (H, W) float32 in [0, 1]
            haze  : (H, W) float32 thin atmospheric halo around cloud edges
        """
        h, w = cloud_mask.shape
        opacity_noise = self.noise_gen.generate(h, w, scale=0.35, octaves=5)

        # Feather cloud edges for natural boundary transmission
        soft_mask = gaussian_filter(cloud_mask, sigma=float(self.rng.uniform(1.5, 4.0)))

        if cloud_type == "cirrus":
            alpha = (0.25 + 0.50 * opacity_noise) * soft_mask
        elif cloud_type == "cumulus":
            alpha = (0.65 + 0.35 * opacity_noise) * soft_mask
        else:  # mixed realistic clouds
            alpha = (0.35 + 0.65 * opacity_noise) * soft_mask

        # Thin cirrus halo slightly extending beyond binary mask
        halo = gaussian_filter(cloud_mask, sigma=float(self.rng.uniform(6.0, 12.0)))
        haze = np.clip(halo * (0.15 + 0.20 * opacity_noise), 0.0, 0.45)

        return np.clip(alpha, 0.0, 1.0).astype(np.float32), haze.astype(np.float32)

    def apply_clouds(
        self,
        clear_image: np.ndarray,
        cloud_mask: np.ndarray,
        add_shadows: bool = True,
        sun_azimuth: Optional[float] = None,
        cloud_type: str = "mixed"
    ) -> np.ndarray:
        """
        Apply physically plausible clouds, cirrus haze, and shadows to clear_image.

        clear_image : (C, H, W) float32 in [0, 1]
        cloud_mask  : (H, W) binary float32
        Returns     : (C, H, W) float32 cloudy image
        """
        C, H, W = clear_image.shape
        cloudy = clear_image.copy()

        alpha, haze = self.generate_opacity_map(cloud_mask, cloud_type=cloud_type)

        # Realistic cloud reflectance: slightly warmer/neutral across Green/Red/NIR
        base_reflectance = float(self.rng.uniform(0.80, 0.96))
        band_jitter = self.rng.uniform(-0.03, 0.03, size=C).astype(np.float32)
        cloud_texture = self.noise_gen.generate(H, W, scale=0.15, octaves=5)

        # 1. Ground shadows projected by clouds
        if add_shadows:
            if sun_azimuth is None:
                sun_azimuth = float(self.rng.uniform(90.0, 270.0))
            shadow_length = int(self.rng.randint(10, 38))
            shadow_mask = self.generate_shadow_mask(cloud_mask, sun_azimuth, shadow_length)
            shadow_strength = float(self.rng.uniform(0.25, 0.55))
            for c in range(C):
                cloudy[c] = cloudy[c] * (1.0 - shadow_mask * shadow_strength)

        # 2. Atmospheric haze + Beer-Lambert cloud scattering
        for c in range(C):
            cloud_albedo = np.clip(
                base_reflectance + band_jitter[c] - 0.12 * (1.0 - cloud_texture),
                0.55, 1.0
            )
            # Haze layer first
            haze_layer = cloudy[c] * (1.0 - haze) + cloud_albedo * haze
            # Dense cloud transmission
            cloudy[c] = haze_layer * (1.0 - alpha) + cloud_albedo * alpha

        # 3. Subtle sensor/cloud-top texture noise inside clouds
        noise = self.rng.normal(0.0, 0.015, (C, H, W)).astype(np.float32)
        cloudy = cloudy + noise * cloud_mask[np.newaxis, :, :]
        return np.clip(cloudy, 0.0, 1.0).astype(np.float32)

    def generate_sample(
        self,
        clear_image: np.ndarray,
        cloud_fraction: Optional[float] = None,
        cloud_type: str = "mixed"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate a paired training sample (cloudy, mask, clear).
        """
        _, H, W = clear_image.shape
        mask = self.generate_mask(H, W, cloud_fraction)
        cloudy = self.apply_clouds(clear_image, mask, cloud_type=cloud_type)
        return cloudy, mask[np.newaxis, :, :], clear_image.astype(np.float32)

    def simulate_auxiliary_modalities(
        self,
        clear_image: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Synthesize cloud-penetrating Sentinel-1 SAR proxy (VV, VH) and
        prior-date temporal image for multi-modal Hybrid model testing/ablation.
        """
        _, H, W = clear_image.shape
        # Structural proxy from spatial edges + backscatter speckle
        gray = clear_image.mean(axis=0)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = np.clip(np.hypot(gx, gy), 0.0, 1.0)

        speckle_vv = self.rng.gamma(shape=4.0, scale=0.25, size=(H, W)).astype(np.float32)
        speckle_vh = self.rng.gamma(shape=4.0, scale=0.25, size=(H, W)).astype(np.float32)

        vv = np.clip(0.55 * gray + 0.35 * edges + 0.10 * speckle_vv, 0.0, 1.0)
        vh = np.clip(0.40 * clear_image[-1] + 0.35 * edges + 0.15 * speckle_vh, 0.0, 1.0)
        sar = np.stack([vv, vh], axis=0).astype(np.float32)

        # Temporal prior: clear scene with slight seasonal radiometric shift
        radiometric_shift = self.rng.uniform(0.92, 1.08, size=(clear_image.shape[0], 1, 1)).astype(np.float32)
        temporal = np.clip(clear_image * radiometric_shift, 0.0, 1.0).astype(np.float32)

        return {"sar": sar, "temporal": temporal}
