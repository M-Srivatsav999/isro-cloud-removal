"""
Hybrid cloud removal model.

Architecture:
- Optical CNN encoder (cloudy image + cloud mask)
- Multi-scale ASPP + 2D Multi-Head Self-Attention bottleneck (provides
  long-range spatial context even in optical-only mode!)
- Optional SAR encoder with Cross-Attention Fusion
- Optional Temporal encoder with Difference Fusion
- CBAM-enhanced U-Net Decoder with skip connections
"""

from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.reconstruction.attention import (
    ASPP,
    SelfAttentionBottleneck,
    CrossAttentionFusion,
    TemporalFusionBlock,
    CBAM,
)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class HybridEncoder(nn.Module):
    """Multi-scale encoder returning bottleneck tensor and skip feature maps."""

    def __init__(self, in_channels: int, features: List[int], dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        prev = in_channels
        for f in features:
            self.blocks.append(ConvBlock(prev, f, dropout))
            self.pools.append(nn.MaxPool2d(2))
            prev = f

        self.bottleneck = ConvBlock(features[-1], features[-1] * 2, dropout)

    def forward(self, x: torch.Tensor):
        skips = []
        for block, pool in zip(self.blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        return x, skips


class HybridDecoder(nn.Module):
    """Decoder with skip connections and CBAM attention at every scale."""

    def __init__(self, features: List[int], out_channels: int, dropout: float = 0.1):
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

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        for up, conv, attn, skip in zip(self.ups, self.convs, self.attns, reversed(skips)):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = attn(conv(x))
        return self.output(x)


class HybridCloudRemovalModel(nn.Module):
    """
    Hybrid cloud removal model with ASPP + Self-Attention + optional SAR/Temporal Cross-Attention.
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
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.use_sar = sar_channels > 0
        self.use_temporal = temporal_channels > 0

        self.optical_encoder = HybridEncoder(
            in_channels=optical_channels + 1,
            features=features,
            dropout=dropout
        )

        bottleneck_ch = features[-1] * 2

        # Multi-scale context + global spatial attention in optical bottleneck
        self.aspp = ASPP(bottleneck_ch, bottleneck_ch)
        self.self_attn = SelfAttentionBottleneck(
            channels=bottleneck_ch,
            num_heads=num_heads,
            dropout=dropout
        )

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

        if self.use_temporal:
            self.temporal_encoder = HybridEncoder(
                in_channels=temporal_channels,
                features=features,
                dropout=dropout
            )
            self.temporal_fusion = TemporalFusionBlock(bottleneck_ch)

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
        x = torch.cat([cloudy, mask], dim=1)
        bottleneck, skips = self.optical_encoder(x)

        # Multi-scale + global context (always active, even optical-only)
        bottleneck = self.aspp(bottleneck)
        bottleneck = self.self_attn(bottleneck)

        if self.use_sar and sar is not None:
            sar_bottleneck, _ = self.sar_encoder(sar)
            bottleneck = self.sar_fusion(bottleneck, sar_bottleneck, mask)

        if self.use_temporal and temporal is not None:
            temp_bottleneck, _ = self.temporal_encoder(temporal)
            bottleneck = self.temporal_fusion(bottleneck, temp_bottleneck)

        output = self.decoder(bottleneck, skips)
        return cloudy * (1.0 - mask) + output * mask

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_mode(self) -> str:
        modes = ["optical+ASPP+SelfAttn"]
        if self.use_sar:
            modes.append("SAR")
        if self.use_temporal:
            modes.append("temporal")
        return " + ".join(modes)
