"""
Evaluation metrics for satellite cloud removal quality assessment.

Metrics implemented:
- PSNR  : Peak Signal-to-Noise Ratio (higher is better)
- SSIM  : Structural Similarity Index (higher is better)
- LPIPS : Learned Perceptual Image Patch Similarity (lower is better)
- SAM   : Spectral Angle Mapper in degrees (lower is better)
- RMSE  : Root Mean Square Error (lower is better)
- MAE   : Mean Absolute Error (lower is better)
- NDVI_MAE : Vegetation Index preservation error under clouds (lower is better)
- FID   : Frechet Feature Distance across test distribution (lower is better)
"""

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from skimage.metrics import structural_similarity as sk_ssim

from src.utils.geospatial import compute_ndvi


def compute_psnr(pred: np.ndarray, target: np.ndarray, max_val: float = 1.0) -> float:
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    mse = float(np.mean((pred - target) ** 2))
    if mse < 1e-10:
        return 100.0
    return float(20.0 * np.log10(max_val / np.sqrt(mse)))


def compute_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.ndim == 3:
        pred_hwc = np.transpose(pred, (1, 2, 0))
        target_hwc = np.transpose(target, (1, 2, 0))
        return float(sk_ssim(pred_hwc, target_hwc, data_range=1.0, channel_axis=2))
    return float(sk_ssim(pred, target, data_range=1.0))


def compute_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def compute_sam(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Spectral Angle Mapper in degrees (mean across spatial pixels)."""
    pred_norm = np.linalg.norm(pred, axis=0, keepdims=True).clip(min=eps)
    target_norm = np.linalg.norm(target, axis=0, keepdims=True).clip(min=eps)
    dot = np.sum((pred / pred_norm) * (target / target_norm), axis=0)
    dot = np.clip(dot, -1.0 + eps, 1.0 - eps)
    return float(np.mean(np.degrees(np.arccos(dot))))


def compute_ndvi_error(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> float:
    """
    Mean Absolute Error of Normalized Difference Vegetation Index (NDVI).
    Critical remote-sensing check for agricultural/forestry fidelity.
    """
    if pred.shape[0] < 3 or target.shape[0] < 3:
        return 0.0
    ndvi_pred = compute_ndvi(pred)
    ndvi_targ = compute_ndvi(target)
    diff = np.abs(ndvi_pred - ndvi_targ)
    if mask is not None:
        m = mask[0] > 0.5 if mask.ndim == 3 else mask > 0.5
        if m.sum() == 0:
            return 0.0
        return float(diff[m].mean())
    return float(diff.mean())


def compute_masked_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray
) -> Dict[str, float]:
    """Compute fidelity metrics strictly inside cloud-covered regions."""
    mask_2d = mask[0] if mask.ndim == 3 else mask
    cloud_pixels = mask_2d > 0.5

    if cloud_pixels.sum() == 0:
        return {"psnr": 0.0, "rmse": 0.0, "mae": 0.0, "sam": 0.0, "ndvi_mae": 0.0}

    pred_cloud = pred[:, cloud_pixels]
    target_cloud = target[:, cloud_pixels]

    mse = float(np.mean((pred_cloud - target_cloud) ** 2))
    psnr = float(20.0 * np.log10(1.0 / np.sqrt(mse + 1e-10)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(pred_cloud - target_cloud)))

    pred_norm = np.linalg.norm(pred_cloud, axis=0, keepdims=True).clip(min=1e-8)
    target_norm = np.linalg.norm(target_cloud, axis=0, keepdims=True).clip(min=1e-8)
    dot = np.sum((pred_cloud / pred_norm) * (target_cloud / target_norm), axis=0)
    dot = np.clip(dot, -1.0 + 1e-8, 1.0 - 1e-8)
    sam = float(np.mean(np.degrees(np.arccos(dot))))

    ndvi_mae = compute_ndvi_error(pred, target, mask=mask_2d)

    return {"psnr": psnr, "rmse": rmse, "mae": mae, "sam": sam, "ndvi_mae": ndvi_mae}


class LPIPSMetric:
    """LPIPS using VGG features (gracefully returns -1.0 if unavailable/offline)."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._model = None
        self._failed = False

    def _load_model(self):
        if self._model is None and not self._failed:
            try:
                import lpips
                self._model = lpips.LPIPS(net="vgg").to(self.device)
                self._model.eval()
            except Exception:
                self._failed = True
                self._model = None
        return self._model

    def compute(self, pred: np.ndarray, target: np.ndarray) -> float:
        model = self._load_model()
        if model is None:
            return -1.0

        pred_t = torch.from_numpy(pred).unsqueeze(0).float() * 2.0 - 1.0
        target_t = torch.from_numpy(target).unsqueeze(0).float() * 2.0 - 1.0
        if pred_t.shape[1] != 3:
            pred_t = pred_t.expand(-1, 3, -1, -1)
            target_t = target_t.expand(-1, 3, -1, -1)

        with torch.no_grad():
            score = model(pred_t.to(self.device), target_t.to(self.device))
        return float(score.item())


def compute_fid(
    preds: np.ndarray,
    targets: np.ndarray,
    device: str = "cpu",
    batch_size: int = 16
) -> float:
    """
    Compute Fréchet Distance between predicted and clear image distributions
    using Inception-V3 pool features (falls back cleanly to -1.0 if N < 2 or
    pretrained weights cannot be loaded offline).
    """
    if len(preds) < 2 or len(targets) < 2:
        return -1.0

    try:
        from torchvision.models import inception_v3, Inception_V3_Weights
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
        model.fc = nn.Identity()
        model.eval().to(device)
    except Exception:
        return -1.0

    def extract_feats(imgs: np.ndarray) -> np.ndarray:
        feats = []
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                x = torch.from_numpy(imgs[i:i + batch_size]).float().to(device)
                if x.shape[1] != 3:
                    x = x[:, :3]
                x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
                x = (x - mean) / std
                f = model(x).cpu().numpy()
                feats.append(f)
        return np.concatenate(feats, axis=0)

    f1 = extract_feats(preds)
    f2 = extract_feats(targets)

    mu1, sigma1 = f1.mean(axis=0), np.cov(f1, rowvar=False)
    mu2, sigma2 = f2.mean(axis=0), np.cov(f2, rowvar=False)
    eps = 1e-6 * np.eye(sigma1.shape[0])
    covmean, _ = linalg.sqrtm((sigma1 + eps) @ (sigma2 + eps), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


class CloudRemovalMetrics:
    """Computes full-image, cloud-region, NDVI, perceptual, and distributional metrics."""

    def __init__(self, device: str = "cpu", use_lpips: bool = True, use_fid: bool = False):
        self.device = device
        self.lpips = LPIPSMetric(device) if use_lpips else None
        self.use_fid = use_fid

    def compute_sample(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        results = {
            "psnr": compute_psnr(pred, target),
            "ssim": compute_ssim(pred, target),
            "rmse": compute_rmse(pred, target),
            "mae": compute_mae(pred, target),
            "sam": compute_sam(pred, target),
            "ndvi_mae": compute_ndvi_error(pred, target),
        }

        if self.lpips is not None:
            results["lpips"] = self.lpips.compute(pred, target)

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
        all_results = [
            self.compute_sample(preds[i], targets[i], masks[i] if masks is not None else None)
            for i in range(preds.shape[0])
        ]

        keys = all_results[0].keys()
        aggregated: Dict[str, float] = {}
        for k in keys:
            vals = [r[k] for r in all_results if r[k] >= 0]
            if vals:
                aggregated[k] = float(np.mean(vals))
                aggregated[f"{k}_std"] = float(np.std(vals))

        if self.use_fid:
            fid_val = compute_fid(preds, targets, device=self.device)
            if fid_val >= 0:
                aggregated["fid"] = fid_val

        return aggregated

    def format_results(self, results: Dict[str, float]) -> str:
        lines = ["\n" + "=" * 54, "Evaluation Results", "=" * 54]
        main_metrics = ["psnr", "ssim", "lpips", "sam", "rmse", "mae", "ndvi_mae", "fid"]
        for k in main_metrics:
            if k in results:
                std = results.get(f"{k}_std", 0.0)
                lines.append(f"  {k.upper():10s}: {results[k]:.4f} ± {std:.4f}")

        cloud_metrics = [k for k in results if k.startswith("cloud_") and not k.endswith("_std")]
        if cloud_metrics:
            lines.append("\nCloud-region metrics:")
            for k in cloud_metrics:
                lines.append(f"  {k:16s}: {results[k]:.4f}")

        lines.append("=" * 54)
        return "\n".join(lines)
