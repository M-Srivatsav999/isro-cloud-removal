"""
U-Net for cloud mask detection.

Architecture:
- Encoder: 4 downsampling blocks (Conv -> BN -> ReLU -> MaxPool)
- Bottleneck: double conv
- Decoder: 4 upsampling blocks with skip connections
- Output: sigmoid probability map (1 channel)

Input : (B, C, H, W) — cloudy image, C=3
Output: (B, 1, H, W) — cloud probability map in [0, 1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class DoubleConv(nn.Module):
    """Two consecutive Conv2d -> BatchNorm -> ReLU blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0
    ):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """DoubleConv + MaxPool. Returns both pre-pool and post-pool."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, dropout)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv(x)
        down = self.pool(skip)
        return skip, down


class DecoderBlock(nn.Module):
    """Upsample + concat skip + DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = DoubleConv(out_channels * 2, out_channels, dropout)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor
    ) -> torch.Tensor:
        x = self.up(x)

        # Handle size mismatch from odd dimensions
        if x.shape != skip.shape:
            x = F.interpolate(
                x, size=skip.shape[2:], mode="bilinear", align_corners=False
            )

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class CloudMaskUNet(nn.Module):
    """
    U-Net for cloud mask prediction.

    features: list of channel sizes for each encoder level.
    Default [64, 128, 256, 512] gives a standard U-Net.
    Use [32, 64, 128, 256] for faster CPU inference.
    """

    def __init__(
        self,
        in_channels: int = 3,
        features: List[int] = None,
        dropout: float = 0.2
    ):
        super().__init__()

        if features is None:
            features = [32, 64, 128, 256]  # lightweight for CPU

        # Encoder
        self.encoders = nn.ModuleList()
        prev_ch = in_channels
        for f in features:
            self.encoders.append(EncoderBlock(prev_ch, f, dropout))
            prev_ch = f

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, dropout)

        # Decoder
        self.decoders = nn.ModuleList()
        rev_features = list(reversed(features))
        prev_ch = features[-1] * 2
        for f in rev_features:
            self.decoders.append(DecoderBlock(prev_ch, f, dropout))
            prev_ch = f

        # Output head
        self.output_conv = nn.Conv2d(features[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []

        # Encode
        for encoder in self.encoders:
            skip, x = encoder(x)
            skips.append(skip)

        # Bottleneck
        x = self.bottleneck(x)

        # Decode
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)

        # Output probability map
        return torch.sigmoid(self.output_conv(x))

    def predict_mask(
        self,
        x: torch.Tensor,
        threshold: float = 0.5
    ) -> torch.Tensor:
        """Return binary mask from probability map."""
        with torch.no_grad():
            prob = self.forward(x)
        return (prob > threshold).float()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)