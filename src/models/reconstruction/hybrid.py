"""
Hybrid cloud removal model.

Architecture:
- CNN encoder for optical (cloudy) image
- Optional SAR encoder with cross-attention fusion
- Optional temporal encoder with difference fusion
- CNN decoder with skip connections
- Spectral refinement head

This is our main model — technically stronger than a plain U-Net
because it can use SAR and temporal auxiliary data when available,
and falls back gracefully when they are not.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

from src.models.reconstruction.attention import (
    CrossAttentionFusion,
    TemporalFusionBlock,
    CBAM
)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class HybridEncoder(nn.Module):
    """
    Shared encoder architecture for optical, SAR, and temporal inputs.
    Returns multi-scale features for skip connections.
    """

    def __init__(
        self,
        in_channels: int,
        features: List[int],
        dropout: float = 0.1
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        prev = in_channels
        for f in features:
            self.blocks.append(ConvBlock(prev, f, dropout))
            self.pools.append(nn.MaxPool2d(2))
            prev = f

        self.bottleneck = ConvBlock(features[-1], features[-1] * 2, dropout)

    def forward(self, x):
        skips = []
        for block, pool in zip(self.blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        return x, skips


class HybridDecoder(nn.Module):
    """
    Decoder with skip connections and CBAM attention at each level.
    """

    def __init__(
        self,
        features: List[int],
        out_channels: int,
        dropout: float = 0.1
    ):
        super().__init__()
        rev = list(reversed(features))

        self.ups = nn.ModuleList()
        self.convs = nn.ModuleList()
        self.attns = nn.ModuleList()

        prev = features[-1] * 2
        for f in rev:
            self.ups.append(nn.ConvTranspose2d(prev, f, 2, stride=2))
            self.convs.append(ConvBlock(f * 2, f, dropout))
            self.attns.append(CBAM(f))
            prev = f

        self.output = nn.Sequential(
            nn.Conv2d(features[0], out_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x, skips):
        for up, conv, attn, skip in zip(
            self.ups, self.convs, self.attns, reversed(skips)
        ):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(
                    x, size=skip.shape[2:],
                    mode="bilinear", align_corners=False
                )
            x = torch.cat([skip, x], dim=1)
            x = conv(x)
            x = attn(x)
        return self.output(x)


class HybridCloudRemovalModel(nn.Module):
    """
    Full hybrid cloud removal model.

    Inputs (all optional except cloudy + mask):
        cloudy   : (B, 3, H, W) — cloudy optical image
        mask     : (B, 1, H, W) — cloud mask
        sar      : (B, 2, H, W) — optional SAR (VV, VH)
        temporal : (B, 3, H, W) — optional previous clear image

    Output:
        (B, 3, H, W) — reconstructed cloud-free image
    """

    def __init__(
        self,
        optical_channels: int = 3,
        sar_channels: int = 2,
        temporal_channels: int = 3,
        features: List[int] = None,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        if features is None:
            features = [32, 64, 128, 256]

        self.features = features
        self.use_sar = sar_channels > 0
        self.use_temporal = temporal_channels > 0

        # Optical encoder (cloudy image + mask)
        self.optical_encoder = HybridEncoder(
            in_channels=optical_channels + 1,  # +1 for mask
            features=features,
            dropout=dropout
        )

        bottleneck_ch = features[-1] * 2

        # SAR encoder + cross-attention fusion
        if self.use_sar:
            self.sar_encoder = HybridEncoder(
                in_channels=sar_channels,
                features=features,
                dropout=dropout
            )
            self.sar_fusion = CrossAttentionFusion(
                optical_channels=bottleneck_ch,
                aux_channels=bottleneck_ch,
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout
            )

        # Temporal encoder + difference fusion
        if self.use_temporal:
            self.temporal_encoder = HybridEncoder(
                in_channels=temporal_channels,
                features=features,
                dropout=dropout
            )
            self.temporal_fusion = TemporalFusionBlock(bottleneck_ch)

        # Decoder
        self.decoder = HybridDecoder(
            features=features,
            out_channels=optical_channels,
            dropout=dropout
        )

    def forward(
        self,
        cloudy: torch.Tensor,
        mask: torch.Tensor,
        sar: Optional[torch.Tensor] = None,
        temporal: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        # Encode optical
        x = torch.cat([cloudy, mask], dim=1)
        bottleneck, skips = self.optical_encoder(x)

        # Fuse SAR if available
        if self.use_sar and sar is not None:
            sar_bottleneck, _ = self.sar_encoder(sar)
            bottleneck = self.sar_fusion(bottleneck, sar_bottleneck, mask)

        # Fuse temporal if available
        if self.use_temporal and temporal is not None:
            temp_bottleneck, _ = self.temporal_encoder(temporal)
            bottleneck = self.temporal_fusion(bottleneck, temp_bottleneck)

        # Decode
        output = self.decoder(bottleneck, skips)

        # Composite: preserve clear pixels, fill cloud pixels
        return cloudy * (1 - mask) + output * mask

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_mode(self) -> str:
        """Return which modalities are active."""
        modes = ["optical"]
        if self.use_sar:
            modes.append("SAR")
        if self.use_temporal:
            modes.append("temporal")
        return " + ".join(modes)