"""
Baseline U-Net for cloud removal / inpainting.

Takes cloudy image + cloud mask as input.
Reconstructs the full image with clouds removed.

Input : (B, C+1, H, W) — cloudy image concatenated with mask
Output: (B, C,   H, W) — reconstructed cloud-free image
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class DoubleConv(nn.Module):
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

    def forward(self, x):
        return self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, dropout)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        down = self.pool(skip)
        return skip, down


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = DoubleConv(out_channels * 2, out_channels, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(
                x, size=skip.shape[2:],
                mode="bilinear", align_corners=False
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class BaselineReconstructionUNet(nn.Module):
    """
    Baseline cloud removal model.

    Concatenates cloud mask as extra input channel so the model
    knows exactly where to reconstruct.

    features: [64, 128, 256, 512] — standard
              [32, 64, 128, 256]  — lightweight CPU version
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        features: List[int] = None,
        dropout: float = 0.2
    ):
        super().__init__()

        if features is None:
            features = [32, 64, 128, 256]

        # Input: cloudy image + mask = in_channels + 1
        input_ch = in_channels + 1

        self.encoders = nn.ModuleList()
        prev_ch = input_ch
        for f in features:
            self.encoders.append(EncoderBlock(prev_ch, f, dropout))
            prev_ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, dropout)

        self.decoders = nn.ModuleList()
        rev_features = list(reversed(features))
        prev_ch = features[-1] * 2
        for f in rev_features:
            self.decoders.append(DecoderBlock(prev_ch, f, dropout))
            prev_ch = f

        self.output_conv = nn.Sequential(
            nn.Conv2d(features[0], out_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(
        self,
        cloudy: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        cloudy : (B, C, H, W)
        mask   : (B, 1, H, W)
        returns: (B, C, H, W) reconstructed image
        """
        x = torch.cat([cloudy, mask], dim=1)

        skips = []
        for encoder in self.encoders:
            skip, x = encoder(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)

        output = self.output_conv(x)

        # Composite: keep clear pixels, replace cloud pixels
        # This is a key inpainting trick — only modify cloudy regions
        return cloudy * (1 - mask) + output * mask

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)