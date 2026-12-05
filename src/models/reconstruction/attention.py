"""
Attention, multi-scale context, and multi-modal fusion blocks:
- ChannelAttention / SpatialAttention / CBAM
- ASPP (Atrous Spatial Pyramid Pooling) for multi-scale context
- SelfAttentionBottleneck for long-range clear-to-cloud spatial propagation
- CrossAttentionFusion for SAR / auxiliary fusion
- TemporalFusionBlock for prior-date clear image fusion
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention."""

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
        scale = self.excitation(self.squeeze(x)).view(x.size(0), x.size(1), 1, 1)
        return x * scale


class SpatialAttention(nn.Module):
    """Spatial attention module."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        max_ = x.max(dim=1, keepdim=True).values
        attn = self.sigmoid(self.conv(torch.cat([avg, max_], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_attn(self.channel_attn(x))


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling for multi-scale receptive fields in the bottleneck.
    Helps bridge large cloud gaps using surrounding clear land-cover context.
    """

    def __init__(self, in_channels: int, out_channels: int, rates: Tuple[int, ...] = (1, 2, 4, 6)):
        super().__init__()
        mid = max(out_channels // 4, 32)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, mid, 1 if r == 1 else 3, padding=0 if r == 1 else r, dilation=r, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            )
            for r in rates
        ])
        self.pool_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(mid * (len(rates) + 1), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        feats = [branch(x) for branch in self.branches]
        pooled = F.interpolate(self.pool_branch(x), size=(h, w), mode="bilinear", align_corners=False)
        feats.append(pooled)
        return self.project(torch.cat(feats, dim=1))


class SelfAttentionBottleneck(nn.Module):
    """
    2D Multi-Head Self-Attention at the bottleneck resolution (e.g., 16x16).
    Allows cloudy tokens to attend globally to clear tokens across the entire patch.
    """

    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # Downsample if very large feature map
        if h * w > 32 * 32:
            x_work = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
            hw = (32, 32)
        else:
            x_work = x
            hw = (h, w)

        tokens = x_work.flatten(2).transpose(1, 2)  # (B, N, C)
        t_norm = self.norm1(tokens)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))

        out = tokens.transpose(1, 2).view(b, c, hw[0], hw[1])
        if hw != (h, w):
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return x + out


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention fusion between optical and auxiliary (SAR / temporal) features.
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

        self.q_proj = nn.Conv2d(optical_channels, embed_dim, 1)
        self.k_proj = nn.Conv2d(aux_channels, embed_dim, 1)
        self.v_proj = nn.Conv2d(aux_channels, embed_dim, 1)
        self.out_proj = nn.Conv2d(embed_dim, optical_channels, 1)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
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
        B, C, H, W = optical.shape

        if H * W > 64 * 64:
            scale = 64.0 / max(H, W)
            h_down = max(int(H * scale), 8)
            w_down = max(int(W * scale), 8)
            opt_down = F.interpolate(optical, size=(h_down, w_down), mode="bilinear", align_corners=False)
            aux_down = F.interpolate(auxiliary, size=(h_down, w_down), mode="bilinear", align_corners=False)
        else:
            opt_down = optical
            aux_down = auxiliary
            h_down, w_down = H, W

        N = h_down * w_down
        Q = self.q_proj(opt_down).flatten(2).transpose(1, 2).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(aux_down).flatten(2).transpose(1, 2).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(aux_down).flatten(2).transpose(1, 2).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn = self.dropout(F.softmax(attn, dim=-1))

        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, N, self.embed_dim)
        out = self.out_proj(out.transpose(1, 2).view(B, self.embed_dim, h_down, w_down))

        if (h_down, w_down) != (H, W):
            out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)

        gate = self.gate(torch.cat([optical, out], dim=1))
        return optical * (1.0 - gate) + out * gate


class TemporalFusionBlock(nn.Module):
    """Fuses current cloudy features with temporal clear features via difference attention."""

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

    def forward(self, current: torch.Tensor, temporal: torch.Tensor) -> torch.Tensor:
        if temporal.shape[2:] != current.shape[2:]:
            temporal = F.interpolate(temporal, size=current.shape[2:], mode="bilinear", align_corners=False)

        diff = self.cbam(self.diff_conv(torch.cat([current, temporal], dim=1)))
        return self.fusion_conv(torch.cat([current, temporal, diff], dim=1))
