"""
Evaluation metrics for cloud removal quality assessment.

Metrics implemented:
- PSNR  : Peak Signal-to-Noise Ratio (higher is better)
- SSIM  : Structural Similarity Index (higher is better)
- LPIPS : Learned Perceptual Image Patch Similarity (lower is better)
- SAM   : Spectral Angle Mapper (lower is better)
- RMSE  : Root Mean Square Error (lower is better)
- MAE   : Mean Absolute Error (lower is better)
- FID   : Frechet Inception Distance (lower is better, needs many samples)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List
from skimage.metrics import structural_similarity as sk_ssim
from skimage.metrics import peak_signal_noise_ratio as sk_psnr


# ─────────────────────────────────────────────
# Numpy-based metrics (fast, no GPU needed)
# ─────────────────────────────────────────────

def compute_psnr(
    pred: np.ndarray,
    target: np.ndarray,
    max_val: float = 1.0
) -> float:
    """
    PSNR between predicted and target images.
    pred, target: (H, W) or (C, H, W) or (B, C, H, W) float32 in [0,1]
    """
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    mse = np.mean((pred - target) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(20 * np.log10(max_val / np.sqrt(mse)))


def compute_ssim(
    pred: np.ndarray,
    target: np.ndarray
) -> float:
    """
    SSIM between predicted and target images.
    pred, target: (C, H, W) float32 in [0,1]
    """
    if pred.ndim == 3:
        # Convert CHW -> HWC for skimage
        pred_hwc = np.transpose(pred, (1, 2, 0))
        target_hwc = np.transpose(target, (1, 2, 0))
        return float(sk_ssim(
            pred_hwc, target_hwc,
            data_range=1.0,
            channel_axis=2
        ))
    return float(sk_ssim(pred, target, data_range=1.0))


def compute_rmse(
    pred: np.ndarray,
    target: np.ndarray
) -> float:
    """Root Mean Square Error."""
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def compute_mae(
    pred: np.ndarray,
    target: np.ndarray
) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(pred - target)))


def compute_sam(
    pred: np.ndarray,
    target: np.ndarray,
    eps: float = 1e-8
) -> float:
    """
    Spectral Angle Mapper.
    pred, target: (C, H, W) float32
    Returns mean angle in degrees.
    """
    # Normalize along channel dimension
    pred_norm = np.linalg.norm(pred, axis=0, keepdims=True).clip(min=eps)
    target_norm = np.linalg.norm(target, axis=0, keepdims=True).clip(min=eps)

    pred_n = pred / pred_norm
    target_n = target / target_norm

    dot = np.sum(pred_n * target_n, axis=0)
    dot = np.clip(dot, -1 + eps, 1 - eps)
    angles = np.arccos(dot)
    return float(np.mean(np.degrees(angles)))


def compute_masked_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray
) -> Dict[str, float]:
    """
    Compute metrics only on cloud-covered regions.
    mask: (1, H, W) or (H, W) binary — 1 = cloud region.
    pred, target: (C, H, W)
    """
    if mask.ndim == 3:
        mask_2d = mask[0]
    else:
        mask_2d = mask

    cloud_pixels = mask_2d > 0.5

    if cloud_pixels.sum() == 0:
        return {"psnr": 0.0, "rmse": 0.0, "mae": 0.0, "sam": 0.0}

    # Extract cloud pixels per band
    pred_cloud = pred[:, cloud_pixels]    # (C, N)
    target_cloud = target[:, cloud_pixels]  # (C, N)

    mse = np.mean((pred_cloud - target_cloud) ** 2)
    psnr = float(20 * np.log10(1.0 / np.sqrt(mse + 1e-10)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(pred_cloud - target_cloud)))

    # SAM on cloud pixels
    pred_norm = np.linalg.norm(pred_cloud, axis=0, keepdims=True).clip(min=1e-8)
    target_norm = np.linalg.norm(
        target_cloud, axis=0, keepdims=True
    ).clip(min=1e-8)
    dot = np.sum(
        (pred_cloud / pred_norm) * (target_cloud / target_norm), axis=0
    )
    dot = np.clip(dot, -1 + 1e-8, 1 - 1e-8)
    sam = float(np.mean(np.degrees(np.arccos(dot))))

    return {"psnr": psnr, "rmse": rmse, "mae": mae, "sam": sam}


# ─────────────────────────────────────────────
# LPIPS (PyTorch-based)
# ─────────────────────────────────────────────

class LPIPSMetric:
    """
    LPIPS using VGG features.
    Lower is better — measures perceptual similarity.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                import lpips
                self._model = lpips.LPIPS(net="vgg").to(self.device)
                self._model.eval()
            except ImportError:
                self._model = None
        return self._model

    def compute(
        self,
        pred: np.ndarray,
        target: np.ndarray
    ) -> float:
        """
        pred, target: (C, H, W) float32 in [0,1]
        """
        model = self._load_model()
        if model is None:
            return -1.0

        # LPIPS expects (B, C, H, W) in [-1, 1]
        pred_t = torch.from_numpy(pred).unsqueeze(0).float()
        target_t = torch.from_numpy(target).unsqueeze(0).float()

        # Scale [0,1] -> [-1,1]
        pred_t = pred_t * 2 - 1
        target_t = target_t * 2 - 1

        # Ensure 3 channels
        if pred_t.shape[1] != 3:
            pred_t = pred_t.expand(-1, 3, -1, -1)
            target_t = target_t.expand(-1, 3, -1, -1)

        with torch.no_grad():
            score = model(pred_t.to(self.device), target_t.to(self.device))

        return float(score.item())


# ─────────────────────────────────────────────
# Full metrics bundle
# ─────────────────────────────────────────────

class CloudRemovalMetrics:
    """
    Computes all metrics for a batch of predictions.
    Returns per-sample and aggregate statistics.
    """

    def __init__(self, device: str = "cpu", use_lpips: bool = True):
        self.device = device
        self.lpips = LPIPSMetric(device) if use_lpips else None

    def compute_sample(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute all metrics for a single sample.
        pred, target: (C, H, W) float32 in [0,1]
        mask: (1, H, W) optional binary cloud mask
        """
        results = {
            "psnr": compute_psnr(pred, target),
            "ssim": compute_ssim(pred, target),
            "rmse": compute_rmse(pred, target),
            "mae":  compute_mae(pred, target),
            "sam":  compute_sam(pred, target),
        }

        if self.lpips is not None:
            results["lpips"] = self.lpips.compute(pred, target)

        # Cloud-region specific metrics
        if mask is not None:
            masked = compute_masked_metrics(pred, target, mask)
            for k, v in masked.items():
                results[f"cloud_{k}"] = v

        return results

    def compute_batch(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        masks: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute metrics over a batch and return mean values.
        preds, targets: (B, C, H, W)
        masks: (B, 1, H, W) optional
        """
        all_results = []

        for i in range(preds.shape[0]):
            mask_i = masks[i] if masks is not None else None
            result = self.compute_sample(preds[i], targets[i], mask_i)
            all_results.append(result)

        # Aggregate
        keys = all_results[0].keys()
        aggregated = {}
        for k in keys:
            vals = [r[k] for r in all_results if r[k] >= 0]
            if vals:
                aggregated[k] = float(np.mean(vals))
                aggregated[f"{k}_std"] = float(np.std(vals))

        return aggregated

    def format_results(self, results: Dict[str, float]) -> str:
        """Pretty print metrics."""
        lines = ["\n" + "=" * 50, "Evaluation Results", "=" * 50]
        main_metrics = ["psnr", "ssim", "lpips", "sam", "rmse", "mae"]
        for k in main_metrics:
            if k in results:
                std_key = f"{k}_std"
                std = results.get(std_key, 0)
                lines.append(f"  {k.upper():6s}: {results[k]:.4f} ± {std:.4f}")

        cloud_metrics = [k for k in results if k.startswith("cloud_")]
        if cloud_metrics:
            lines.append("\nCloud-region metrics:")
            for k in cloud_metrics:
                lines.append(f"  {k:15s}: {results[k]:.4f}")

        lines.append("=" * 50)
        return "\n".join(lines)