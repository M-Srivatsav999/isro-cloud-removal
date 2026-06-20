"""
Loss functions for cloud mask detection and image reconstruction.

Cloud mask losses:
- BCEDiceLoss: combines BCE + Dice (standard for segmentation)

Reconstruction losses:
- L1Loss, PerceptualLoss, SSIMLoss, SAMLoss, CombinedLoss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ─────────────────────────────────────────────
# Cloud Mask Losses
# ─────────────────────────────────────────────

class DiceLoss(nn.Module):
    """Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    BCE + Dice loss.
    BCE handles per-pixel accuracy.
    Dice handles class imbalance (clouds are minority pixels).
    """

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


# ─────────────────────────────────────────────
# Reconstruction Losses
# ─────────────────────────────────────────────

class MaskedL1Loss(nn.Module):
    """
    L1 loss computed only on cloud-covered regions.
    This focuses the model on reconstructing under clouds.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if mask is None:
            return F.l1_loss(pred, target)

        # mask: (B, 1, H, W) — 1 = cloud region
        masked_pred = pred * mask
        masked_target = target * mask
        n_pixels = mask.sum().clamp(min=1.0)
        return (masked_pred - masked_target).abs().sum() / n_pixels


class SSIMLoss(nn.Module):
    """
    Structural Similarity loss.
    Encourages perceptually similar reconstructions.
    """

    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size
        self.channel = 1
        self.window = self._create_window(window_size)

    def _create_window(self, window_size: int) -> torch.Tensor:
        def gaussian(window_size, sigma):
            x = torch.arange(window_size).float() - window_size // 2
            g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
            return g / g.sum()

        _1d = gaussian(window_size, 1.5).unsqueeze(1)
        _2d = _1d.mm(_1d.t()).unsqueeze(0).unsqueeze(0)
        return _2d

    def _ssim(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor
    ) -> torch.Tensor:
        _, C, H, W = img1.shape
        window = self.window.expand(C, 1, -1, -1).to(img1.device)

        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=C)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=C)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(
            img1 * img1, window, padding=self.window_size // 2, groups=C
        ) - mu1_sq
        sigma2_sq = F.conv2d(
            img2 * img2, window, padding=self.window_size // 2, groups=C
        ) - mu2_sq
        sigma12 = F.conv2d(
            img1 * img2, window, padding=self.window_size // 2, groups=C
        ) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = (
            (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        ) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        return ssim_map.mean()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        return 1.0 - self._ssim(pred, target)


class SAMLoss(nn.Module):
    """
    Spectral Angle Mapper loss.
    Measures spectral distortion between predicted and target.
    Critical for satellite imagery where spectral accuracy matters.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        eps: float = 1e-8
    ) -> torch.Tensor:
        # pred, target: (B, C, H, W)
        dot = (pred * target).sum(dim=1)  # (B, H, W)
        pred_norm = pred.norm(dim=1).clamp(min=eps)
        target_norm = target.norm(dim=1).clamp(min=eps)
        cos_angle = dot / (pred_norm * target_norm)
        cos_angle = cos_angle.clamp(-1 + eps, 1 - eps)
        angle = torch.acos(cos_angle)
        return angle.mean()


class VGGPerceptualLoss(nn.Module):
    """
    Lightweight perceptual loss using first few VGG layers.
    Captures texture and structure beyond pixel-wise L1.
    Uses only low-level features to keep it CPU-friendly.
    """

    def __init__(self):
        super().__init__()
        import torchvision.models as models

        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)

        # Use only first 8 layers (relu1_2, relu2_2)
        self.features = nn.Sequential(*list(vgg.features.children())[:8])

        for param in self.features.parameters():
            param.requires_grad = False

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        # VGG expects 3-channel input normalized to ImageNet stats
        # Our images are already 3-channel in [0,1]
        pred_feat = self.features(pred)
        target_feat = self.features(target)
        return F.l1_loss(pred_feat, target_feat)


class CombinedReconstructionLoss(nn.Module):
    """
    Combined loss for image reconstruction.
    Weights are configurable via config dict.
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.5,
        sam_weight: float = 0.1,
        perceptual_weight: float = 0.0,
        use_perceptual: bool = False
    ):
        super().__init__()
        self.l1 = MaskedL1Loss()
        self.ssim = SSIMLoss()
        self.sam = SAMLoss()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.sam_weight = sam_weight
        self.perceptual_weight = perceptual_weight
        self.use_perceptual = use_perceptual

        if use_perceptual:
            self.perceptual = VGGPerceptualLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> dict:
        # Clamp inputs to safe range before loss computation
        pred = pred.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)

        l1 = self.l1(pred, target, mask)
        ssim = self.ssim(pred, target)

        # SAM requires nonzero vectors — guard against zero patches
        pred_norm = pred.norm(dim=1, keepdim=True).clamp(min=1e-6)
        target_norm = target.norm(dim=1, keepdim=True).clamp(min=1e-6)
        sam = self.sam(
            pred / pred_norm,
            target / target_norm
        )

        # Guard against any NaN in individual losses
        if torch.isnan(l1):
            l1 = torch.tensor(0.0, device=pred.device)
        if torch.isnan(ssim):
            ssim = torch.tensor(0.0, device=pred.device)
        if torch.isnan(sam):
            sam = torch.tensor(0.0, device=pred.device)

        total = (
            self.l1_weight * l1 +
            self.ssim_weight * ssim +
            self.sam_weight * sam
        )

        losses = {
            "total": total,
            "l1": l1,
            "ssim": ssim,
            "sam": sam
        }

        if self.use_perceptual:
            perc = self.perceptual(pred, target)
            total = total + self.perceptual_weight * perc
            losses["perceptual"] = perc
            losses["total"] = total

        return losses