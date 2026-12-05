"""
Loss functions for cloud mask detection and satellite image reconstruction.

Key improvements:
- AMP-safe BCEDiceLoss (casts probabilities to float32 before BCE)
- NaN-free differentiable SAMLoss using (1 - cosine_similarity) instead of
  unstable acos() gradients near cos=1.0
- EdgeGradientLoss (Sobel) for preserving crisp 5.8m LISS-IV spatial boundaries
- CombinedReconstructionLoss integrating L1, SSIM, SAM, Edge, and optional VGG
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float().contiguous().view(-1)
        target = target.float().contiguous().view(-1)
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """AMP-safe BCE + Dice loss for cloud segmentation."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice = DiceLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float().clamp(1e-6, 1.0 - 1e-6)
        target_f = target.float()
        with torch.amp.autocast("cuda", enabled=False):
            bce_loss = F.binary_cross_entropy(pred_f, target_f)
            dice_loss = self.dice(pred_f, target_f)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class MaskedL1Loss(nn.Module):
    """
    L1 loss focused on cloud-covered regions, plus a light clear-consistency term
    and boundary-ring emphasis to prevent visible cloud-edge seams.
    """

    def __init__(self, boundary_weight: float = 0.25):
        super().__init__()
        self.boundary_weight = boundary_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if mask is None:
            return F.l1_loss(pred, target)

        n_pixels = mask.sum().clamp(min=1.0)
        cloud_l1 = ((pred - target).abs() * mask).sum() / n_pixels

        if self.boundary_weight > 0:
            dilated = F.max_pool2d(mask, kernel_size=7, stride=1, padding=3)
            boundary_ring = (dilated - mask).clamp(min=0.0)
            b_pixels = boundary_ring.sum().clamp(min=1.0)
            boundary_l1 = ((pred - target).abs() * boundary_ring).sum() / b_pixels
            return cloud_l1 + self.boundary_weight * boundary_l1

        return cloud_l1


class SSIMLoss(nn.Module):
    """Structural Similarity (1 - SSIM) loss."""

    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size
        self.register_buffer("window", self._create_window(window_size))

    def _create_window(self, window_size: int) -> torch.Tensor:
        x = torch.arange(window_size).float() - window_size // 2
        g = torch.exp(-(x ** 2) / (2.0 * 1.5 ** 2))
        g = (g / g.sum()).unsqueeze(1)
        return g.mm(g.t()).unsqueeze(0).unsqueeze(0)

    def _ssim(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        _, C, _, _ = img1.shape
        window = self.window.expand(C, 1, -1, -1).to(device=img1.device, dtype=img1.dtype)
        pad = self.window_size // 2

        mu1 = F.conv2d(img1, window, padding=pad, groups=C)
        mu2 = F.conv2d(img2, window, padding=pad, groups=C)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=C) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=C) - mu1_mu2

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
        )
        return ssim_map.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (1.0 - self._ssim(pred.float(), target.float())).clamp(0.0, 2.0)


class SAMLoss(nn.Module):
    """
    Numerically stable Spectral Angle Mapper loss.
    Uses smooth cosine-distance `1 - cos(theta)` for backpropagation (avoids
    infinite `acos` derivative as predictions converge to target spectra),
    with optional exact radians metric helper.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        eps: float = 1e-6
    ) -> torch.Tensor:
        pred_f = pred.float()
        target_f = target.float()
        dot = (pred_f * target_f).sum(dim=1)
        pred_norm = pred_f.norm(dim=1).clamp(min=eps)
        target_norm = target_f.norm(dim=1).clamp(min=eps)
        cos_angle = (dot / (pred_norm * target_norm)).clamp(-1.0, 1.0)
        loss_map = 1.0 - cos_angle
        if mask is not None:
            m = mask.squeeze(1).float()
            return (loss_map * m).sum() / m.sum().clamp(min=1.0)
        return loss_map.mean()


class EdgeGradientLoss(nn.Module):
    """
    Sobel spatial gradient L1 loss to preserve sharp roads, fields, and river edges.
    """

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _grad(self, img: torch.Tensor) -> torch.Tensor:
        b, c, h, w = img.shape
        kx = self.kx.expand(c, 1, 3, 3).to(device=img.device, dtype=img.dtype)
        ky = self.ky.expand(c, 1, 3, 3).to(device=img.device, dtype=img.dtype)
        gx = F.conv2d(img, kx, padding=1, groups=c)
        gy = F.conv2d(img, ky, padding=1, groups=c)
        return torch.sqrt(gx * gx + gy * gy + 1e-8)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        g_pred = self._grad(pred.float())
        g_targ = self._grad(target.float())
        diff = (g_pred - g_targ).abs()
        if mask is not None:
            return (diff * mask).sum() / mask.sum().clamp(min=1.0)
        return diff.mean()


class VGGPerceptualLoss(nn.Module):
    """Lightweight perceptual loss using first 8 VGG16 layers."""

    def __init__(self):
        super().__init__()
        import torchvision.models as models

        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        self.features = nn.Sequential(*list(vgg.features.children())[:8])
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self.features(pred.float()), self.features(target.float()))


class CombinedReconstructionLoss(nn.Module):
    """Combined multi-objective loss for cloud removal."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.5,
        sam_weight: float = 0.2,
        edge_weight: float = 0.15,
        perceptual_weight: float = 0.0,
        use_perceptual: bool = False
    ):
        super().__init__()
        self.l1 = MaskedL1Loss()
        self.ssim = SSIMLoss()
        self.sam = SAMLoss()
        self.edge = EdgeGradientLoss()

        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.sam_weight = sam_weight
        self.edge_weight = edge_weight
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
        pred = pred.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)

        l1 = self.l1(pred, target, mask)
        ssim = self.ssim(pred, target)
        sam = self.sam(pred, target, mask)
        edge = self.edge(pred, target, mask)

        total = (
            self.l1_weight * l1
            + self.ssim_weight * ssim
            + self.sam_weight * sam
            + self.edge_weight * edge
        )

        losses = {
            "total": total,
            "l1": l1,
            "ssim": ssim,
            "sam": sam,
            "edge": edge,
        }

        if self.use_perceptual:
            perc = self.perceptual(pred, target)
            total = total + self.perceptual_weight * perc
            losses["perceptual"] = perc
            losses["total"] = total

        return losses
