"""
Cross-attention fusion blocks for multi-modal feature fusion.

Used to fuse:
- Optical features (cloudy image)
- SAR features (Sentinel-1, cloud-penetrating)
- Temporal features (previous clear observation)

Cross-attention lets the optical encoder attend to
SAR/temporal features to fill in cloud-covered regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation channel attention.
    Recalibrates channel-wise feature responses.
    Lightweight — no spatial attention overhead.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.squeeze(x)
        scale = self.excitation(scale)
        scale = scale.view(scale.size(0), scale.size(1), 1, 1)
        return x * scale


class SpatialAttention(nn.Module):
    """
    Spatial attention module.
    Focuses on which spatial locations are most informative.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size,
            padding=kernel_size // 2,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        max_ = x.max(dim=1, keepdim=True).values
        attn = torch.cat([avg, max_], dim=1)
        attn = self.sigmoid(self.conv(attn))
        return x * attn


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.
    Applies channel then spatial attention sequentially.
    More powerful than SE block alone.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention fusion between optical and auxiliary features.

    Query  : optical features (what we want to reconstruct)
    Key    : auxiliary features (SAR or temporal)
    Value  : auxiliary features

    The optical features attend to auxiliary features to
    borrow information for cloud-covered regions.

    Uses flattened spatial dimensions for attention computation,
    then reshapes back. Memory-efficient for CPU.
    """

    def __init__(
        self,
        optical_channels: int,
        aux_channels: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0

        # Project optical and aux to common embedding dim
        self.q_proj = nn.Conv2d(optical_channels, embed_dim, 1)
        self.k_proj = nn.Conv2d(aux_channels, embed_dim, 1)
        self.v_proj = nn.Conv2d(aux_channels, embed_dim, 1)
        self.out_proj = nn.Conv2d(embed_dim, optical_channels, 1)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.scale = math.sqrt(self.head_dim)

        # Residual gate — learned blend of original + attended
        self.gate = nn.Sequential(
            nn.Conv2d(optical_channels * 2, optical_channels, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        optical: torch.Tensor,
        auxiliary: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        optical   : (B, C_opt, H, W)
        auxiliary : (B, C_aux, H, W) — SAR or temporal features
        mask      : (B, 1, H, W) optional cloud mask to focus attention
        Returns   : (B, C_opt, H, W) fused features
        """
        B, C, H, W = optical.shape

        # Downsample for attention if spatial dims are large
        # Keeps memory manageable on CPU
        if H * W > 64 * 64:
            scale = 64 / max(H, W)
            h_down = max(int(H * scale), 8)
            w_down = max(int(W * scale), 8)
            opt_down = F.interpolate(
                optical, size=(h_down, w_down),
                mode="bilinear", align_corners=False
            )
            aux_down = F.interpolate(
                auxiliary, size=(h_down, w_down),
                mode="bilinear", align_corners=False
            )
        else:
            opt_down = optical
            aux_down = auxiliary
            h_down, w_down = H, W

        N = h_down * w_down

        # Project to Q, K, V
        Q = self.q_proj(opt_down)  # (B, E, h, w)
        K = self.k_proj(aux_down)  # (B, E, h, w)
        V = self.v_proj(aux_down)  # (B, E, h, w)

        # Reshape to (B, heads, N, head_dim)
        Q = Q.flatten(2).transpose(1, 2)  # (B, N, E)
        K = K.flatten(2).transpose(1, 2)
        V = V.flatten(2).transpose(1, 2)

        Q = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Aggregate
        out = torch.matmul(attn, V)  # (B, heads, N, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, N, self.embed_dim)
        out = out.transpose(1, 2).view(B, self.embed_dim, h_down, w_down)
        out = self.out_proj(out)

        # Upsample back to original resolution
        if (h_down, w_down) != (H, W):
            out = F.interpolate(
                out, size=(H, W),
                mode="bilinear", align_corners=False
            )

        # Learned gating: how much to blend attended vs original
        gate = self.gate(torch.cat([optical, out], dim=1))
        fused = optical * (1 - gate) + out * gate

        return fused


class TemporalFusionBlock(nn.Module):
    """
    Fuses current cloudy features with temporal clear features.
    Uses difference features to guide reconstruction.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.diff_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.cbam = CBAM(channels)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(
        self,
        current: torch.Tensor,
        temporal: torch.Tensor
    ) -> torch.Tensor:
        """
        current  : (B, C, H, W) features from cloudy image
        temporal : (B, C, H, W) features from previous clear image
        """
        # Align temporal to current spatial dims if needed
        if temporal.shape[2:] != current.shape[2:]:
            temporal = F.interpolate(
                temporal, size=current.shape[2:],
                mode="bilinear", align_corners=False
            )

        # Difference features highlight what's changed
        diff = self.diff_conv(torch.cat([current, temporal], dim=1))
        diff = self.cbam(diff)

        # Fuse: current + temporal + difference
        fused = self.fusion_conv(
            torch.cat([current, temporal, diff], dim=1)
        )
        return fused