"""
Spectral refinement head & end-to-end reconstruction pipeline.

Fixes and upgrades:
1. Masked spectral statistics: computes reference mean/std ONLY over clear
   pixels (`1 - mask`), preventing zeroed-out cloud regions from biasing brightness.
2. Multi-scale dilated BoundaryRefinement with `hidden_channels=32` residual blocks.
3. Radiometric residual color correction + boundary compositing.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class SpectralNormalization(nn.Module):
    """
    Matches reconstructed cloud-region band statistics to clear-pixel statistics
    of the surrounding scene using masked moments.
    """

    def __init__(self, channels: int, blend: float = 0.25):
        super().__init__()
        self.blend = blend

    def forward(
        self,
        x: torch.Tensor,
        reference: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if reference is None:
            return x

        if mask is not None:
            clear_mask = (1.0 - mask).clamp(0.0, 1.0)
            denom = clear_mask.sum(dim=[2, 3], keepdim=True)
            has_clear = (denom > 16.0).float()

            safe_denom = denom.clamp(min=1.0)
            ref_mean = (reference * clear_mask).sum(dim=[2, 3], keepdim=True) / safe_denom
            ref_var = (((reference - ref_mean) ** 2) * clear_mask).sum(dim=[2, 3], keepdim=True) / safe_denom
            ref_std = torch.sqrt(ref_var + 1e-6)

            # Current reconstructed cloud stats
            c_denom = mask.sum(dim=[2, 3], keepdim=True).clamp(min=1.0)
            x_mean = (x * mask).sum(dim=[2, 3], keepdim=True) / c_denom
            x_var = (((x - x_mean) ** 2) * mask).sum(dim=[2, 3], keepdim=True) / c_denom
            x_std = torch.sqrt(x_var + 1e-6)

            matched = ((x - x_mean) / x_std) * ref_std + ref_mean
            blended = x * (1.0 - self.blend * has_clear) + matched * (self.blend * has_clear)
            return blended

        ref_mean = reference.mean(dim=[2, 3], keepdim=True)
        ref_std = reference.std(dim=[2, 3], keepdim=True).clamp(min=1e-6)
        x_mean = x.mean(dim=[2, 3], keepdim=True)
        x_std = x.std(dim=[2, 3], keepdim=True).clamp(min=1e-6)
        matched = ((x - x_mean) / x_std) * ref_std + ref_mean
        return x * (1.0 - self.blend) + matched * self.blend


class BoundaryRefinement(nn.Module):
    """
    Multi-scale dilated residual block that smooths seam artifacts at cloud/clear boundaries.
    """

    def __init__(self, channels: int, hidden_channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels + 1, hidden_channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=2, dilation=2, bias=False)
        self.conv3 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=4, dilation=4, bias=False)
        self.fusion = nn.Conv2d(hidden_channels * 3, channels, 1, bias=True)
        self.bn = nn.BatchNorm2d(hidden_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, mask], dim=1)
        f1 = self.relu(self.bn(self.conv1(inp)))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f1))
        delta = self.fusion(torch.cat([f1, f2, f3], dim=1))
        return x + delta * mask


class SpectralRefinementHead(nn.Module):
    """
    Lightweight post-reconstruction spectral & boundary refinement module.
    """

    def __init__(self, channels: int = 3, hidden_channels: int = 32):
        super().__init__()
        self.boundary = BoundaryRefinement(channels, hidden_channels=hidden_channels)
        self.spec_norm = SpectralNormalization(channels, blend=0.25)

        self.color_correct = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels * 8),
            nn.ReLU(inplace=True),
            nn.Linear(channels * 8, channels * 2)
        )

    def forward(
        self,
        reconstructed: torch.Tensor,
        mask: torch.Tensor,
        clear_reference: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.boundary(reconstructed, mask)
        x = self.spec_norm(x, reference=clear_reference, mask=mask)

        B, C, _, _ = x.shape
        cc_params = self.color_correct(x)
        gains = cc_params[:, :C].view(B, C, 1, 1) * 0.1 + 1.0
        offsets = cc_params[:, C:].view(B, C, 1, 1) * 0.05
        x = torch.clamp(x * gains + offsets, 0.0, 1.0)

        if clear_reference is not None:
            x = clear_reference * (1.0 - mask) + x * mask
        else:
            x = reconstructed * (1.0 - mask) + x * mask

        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FullReconstructionPipeline(nn.Module):
    """
    End-to-end pipeline: CloudMaskUNet -> Reconstruction -> SpectralRefinementHead.
    """

    def __init__(
        self,
        cloud_mask_model: nn.Module,
        reconstruction_model: nn.Module,
        refinement_head: Optional[nn.Module] = None,
        mask_threshold: float = 0.5
    ):
        super().__init__()
        self.cloud_mask_model = cloud_mask_model
        self.reconstruction_model = reconstruction_model
        self.refinement_head = refinement_head
        self.mask_threshold = mask_threshold

    def forward(
        self,
        cloudy: torch.Tensor,
        sar: Optional[torch.Tensor] = None,
        temporal: Optional[torch.Tensor] = None,
        provided_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if provided_mask is not None:
            mask = provided_mask
        else:
            with torch.no_grad():
                mask_prob = self.cloud_mask_model(cloudy)
            mask = (mask_prob > self.mask_threshold).float()

        if hasattr(self.reconstruction_model, "optical_encoder"):
            reconstructed = self.reconstruction_model(cloudy, mask, sar=sar, temporal=temporal)
        else:
            reconstructed = self.reconstruction_model(cloudy, mask)

        if self.refinement_head is not None:
            refined = self.refinement_head(reconstructed, mask, cloudy)
        else:
            refined = reconstructed

        return reconstructed, refined, mask
