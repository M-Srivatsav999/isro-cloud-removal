"""
Spectral refinement head.

After reconstruction, the output may have slight spectral
inconsistencies at cloud boundaries. This lightweight module:

1. Enforces band statistics consistency
2. Smooths boundary artifacts
3. Applies learned color correction

It is a post-processing step — fast and lightweight.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class SpectralNormalization(nn.Module):
    """
    Normalizes output statistics to match clear reference statistics.
    Uses adaptive instance normalization (AdaIN) style transfer.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.affine = nn.Conv2d(channels, channels * 2, 1)

    def forward(
        self,
        x: torch.Tensor,
        reference: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x_norm = self.norm(x)
        if reference is not None:
            # Extract reference statistics
            ref_mean = reference.mean(dim=[2, 3], keepdim=True)
            ref_std = reference.std(dim=[2, 3], keepdim=True) + 1e-8
            # Apply reference statistics to normalized output
            return x_norm * ref_std + ref_mean
        return x_norm


class BoundaryRefinement(nn.Module):
    """
    Smooths artifacts at cloud/clear boundaries.
    Uses dilated convolutions for large receptive field
    without losing resolution.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels + 1, channels, 3,
            padding=1, bias=False
        )
        self.conv2 = nn.Conv2d(
            channels, channels, 3,
            padding=2, dilation=2, bias=False
        )
        self.conv3 = nn.Conv2d(
            channels, channels, 3,
            padding=4, dilation=4, bias=False
        )
        self.fusion = nn.Conv2d(channels * 3, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        x    : (B, C, H, W) reconstructed image
        mask : (B, 1, H, W) cloud mask
        """
        # Concatenate mask so model knows boundary locations
        inp = torch.cat([x, mask], dim=1)
        f1 = self.relu(self.conv1(inp))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f1))

        fused = self.fusion(torch.cat([f1, f2, f3], dim=1))
        fused = self.relu(self.bn(fused))

        # Residual connection
        return x + fused * mask


class SpectralRefinementHead(nn.Module):
    """
    Full spectral refinement pipeline:
    1. Boundary smoothing
    2. Spectral consistency
    3. Final output clipping

    Lightweight: ~200K parameters.
    Applied after main reconstruction model.
    """

    def __init__(self, channels: int = 3):
        super().__init__()
        self.boundary = BoundaryRefinement(channels)
        self.spec_norm = SpectralNormalization(channels)

        # Learned color correction (per-band gains + offsets)
        self.color_correct = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels * 4),
            nn.ReLU(inplace=True),
            nn.Linear(channels * 4, channels * 2)  # gain + offset per band
        )

    def forward(
        self,
        reconstructed: torch.Tensor,
        mask: torch.Tensor,
        clear_reference: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        reconstructed   : (B, C, H, W) output from main model
        mask            : (B, 1, H, W) cloud mask
        clear_reference : (B, C, H, W) optional clear region for stats
        """
        # Step 1: Boundary refinement
        x = self.boundary(reconstructed, mask)

        # Step 2: Spectral normalization using clear regions as reference
        if clear_reference is not None:
            x = self.spec_norm(x, clear_reference)
        else:
            x = self.spec_norm(x)

        # Step 3: Learned color correction
        B, C, H, W = x.shape
        cc_params = self.color_correct(x)  # (B, C*2)
        gains = cc_params[:, :C].view(B, C, 1, 1) * 0.1 + 1.0
        offsets = cc_params[:, C:].view(B, C, 1, 1) * 0.05

        x = x * gains + offsets

        # Step 4: Clip to valid range
        x = torch.clamp(x, 0.0, 1.0)

        # Step 5: Final composite
        if clear_reference is not None:
            x = clear_reference * (1 - mask) + x * mask

        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FullReconstructionPipeline(nn.Module):
    """
    Complete pipeline:
    CloudMaskUNet → HybridCloudRemovalModel → SpectralRefinementHead

    For inference: pass a single cloudy image,
    get back a cloud-free image.
    """

    def __init__(
        self,
        cloud_mask_model: nn.Module,
        reconstruction_model: nn.Module,
        refinement_head: nn.Module,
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
        """
        Returns:
            reconstructed : (B, C, H, W) final cloud-free image
            refined       : (B, C, H, W) after spectral refinement
            mask          : (B, 1, H, W) cloud mask used
        """
        # Step 1: Detect clouds
        if provided_mask is not None:
            mask = provided_mask
        else:
            with torch.no_grad():
                mask_prob = self.cloud_mask_model(cloudy)
            mask = (mask_prob > self.mask_threshold).float()

        # Step 2: Reconstruct
        reconstructed = self.reconstruction_model(
            cloudy, mask, sar=sar, temporal=temporal
        )

        # Step 3: Refine
        clear_ref = cloudy * (1 - mask)
        refined = self.refinement_head(reconstructed, mask, clear_ref)

        return reconstructed, refined, mask