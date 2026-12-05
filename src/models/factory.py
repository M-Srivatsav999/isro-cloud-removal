"""
Model factory, checkpoint auto-inspection, and seamless tiled inference.

Solves feature-dimension mismatch bugs ([32, 64, 128, 256] vs [64, 128, 256, 512])
by inspecting checkpoint metadata or tensor shapes before instantiating models.
"""

import os
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn

from src.models.cloud_mask.unet import CloudMaskUNet
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.reconstruction.hybrid import HybridCloudRemovalModel
from src.models.reconstruction.refinement import SpectralRefinementHead
from src.utils.geospatial import tile_image, reconstruct_from_tiles


def infer_unet_features(state_dict: Dict[str, torch.Tensor], is_hybrid: bool = False) -> List[int]:
    """
    Infer encoder channel progression (e.g. [32,64,128,256] or [64,128,256,512])
    directly from state_dict weight shapes.
    """
    features: List[int] = []
    idx = 0
    while True:
        key = (
            f"optical_encoder.blocks.{idx}.block.0.weight"
            if is_hybrid
            else f"encoders.{idx}.conv.block.0.weight"
        )
        if key not in state_dict:
            break
        features.append(int(state_dict[key].shape[0]))
        idx += 1

    return features if features else [32, 64, 128, 256]


def infer_hybrid_attention_dims(state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int]:
    """Infer embed_dim and num_heads for HybridCloudRemovalModel from checkpoint."""
    embed_dim = 128
    if "sar_fusion.q_proj.weight" in state_dict:
        embed_dim = int(state_dict["sar_fusion.q_proj.weight"].shape[0])
    num_heads = 4 if embed_dim % 4 == 0 else 2
    return embed_dim, num_heads


def build_model(
    model_type: str,
    features: Optional[List[int]] = None,
    dropout: float = 0.1,
    embed_dim: int = 128,
    num_heads: int = 4,
) -> nn.Module:
    """Instantiate a model by name."""
    if features is None:
        features = [64, 128, 256, 512]

    if model_type == "cloud_mask":
        return CloudMaskUNet(in_channels=3, features=features, dropout=dropout)
    if model_type == "baseline":
        return BaselineReconstructionUNet(
            in_channels=3, out_channels=3, features=features, dropout=dropout
        )
    if model_type == "hybrid":
        return HybridCloudRemovalModel(
            optical_channels=3,
            sar_channels=2,
            temporal_channels=3,
            features=features,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
    if model_type == "refinement":
        return SpectralRefinementHead(channels=3)
    raise ValueError(f"Unknown model_type: {model_type}")


def load_model_from_checkpoint(
    model_type: str,
    checkpoint_path: Optional[str],
    device: str = "cpu",
    default_features: Optional[List[int]] = None,
    dropout: float = 0.0,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load a model and auto-match its architecture to the checkpoint's shapes.
    Returns (model, info_dict) where info_dict records loaded status, epoch, features.
    """
    if default_features is None:
        default_features = [32, 64, 128, 256]

    info: Dict[str, Any] = {
        "loaded": False,
        "checkpoint_path": checkpoint_path,
        "epoch": None,
        "features": default_features,
        "metrics": {},
    }

    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict = ckpt.get("model_state", ckpt)
        is_hybrid = model_type == "hybrid"
        features = infer_unet_features(state_dict, is_hybrid=is_hybrid)
        embed_dim, num_heads = infer_hybrid_attention_dims(state_dict) if is_hybrid else (128, 4)

        model = build_model(
            model_type=model_type,
            features=features,
            dropout=dropout,
            embed_dim=embed_dim,
            num_heads=num_heads,
        )
        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()

        info.update({
            "loaded": True,
            "epoch": ckpt.get("epoch"),
            "features": features,
            "metrics": ckpt.get("metrics", {}),
        })
        return model, info

    model = build_model(model_type=model_type, features=default_features, dropout=dropout)
    model.to(device).eval()
    return model, info


def tiled_cloud_mask(
    mask_model: nn.Module,
    image: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    """
    Run CloudMaskUNet over any image size (H, W) using overlapping Hann-blended tiles.
    Returns probability map (H, W) in [0, 1].
    """
    _, h, w = image.shape
    mask_model.eval()

    if h == patch_size and w == patch_size:
        with torch.no_grad():
            x = torch.from_numpy(image).unsqueeze(0).float().to(device)
            prob = mask_model(x).squeeze(0).squeeze(0).cpu().numpy()
        return prob

    patches, positions = tile_image(image, patch_size=patch_size, overlap=overlap)
    prob_patches = []
    with torch.no_grad():
        for patch in patches:
            x = torch.from_numpy(patch).unsqueeze(0).float().to(device)
            prob = mask_model(x).squeeze(0).cpu().numpy()  # (1, P, P)
            prob_patches.append(prob)

    reconstructed = reconstruct_from_tiles(
        prob_patches, positions, (1, h, w), patch_size=patch_size, overlap=overlap
    )
    return np.clip(reconstructed[0], 0.0, 1.0)


def tiled_reconstruct(
    recon_model: nn.Module,
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    device: str = "cpu",
    sar: Optional[np.ndarray] = None,
    temporal: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Run reconstruction model over an image of arbitrary dimensions using
    overlapping Hann-blended tiles, preserving clear pixels cleanly.
    """
    c, h, w = image.shape
    recon_model.eval()
    is_hybrid = hasattr(recon_model, "optical_encoder")

    if h == patch_size and w == patch_size:
        with torch.no_grad():
            img_t = torch.from_numpy(image).unsqueeze(0).float().to(device)
            msk_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float().to(device)
            sar_t = torch.from_numpy(sar).unsqueeze(0).float().to(device) if sar is not None else None
            tmp_t = torch.from_numpy(temporal).unsqueeze(0).float().to(device) if temporal is not None else None
            out = recon_model(img_t, msk_t, sar=sar_t, temporal=tmp_t) if is_hybrid else recon_model(img_t, msk_t)
        return np.clip(out.squeeze(0).cpu().numpy(), 0.0, 1.0)

    img_patches, positions = tile_image(image, patch_size=patch_size, overlap=overlap)
    msk_patches, _ = tile_image(mask[np.newaxis, :, :], patch_size=patch_size, overlap=overlap)
    sar_patches = tile_image(sar, patch_size=patch_size, overlap=overlap)[0] if sar is not None else [None] * len(img_patches)
    tmp_patches = tile_image(temporal, patch_size=patch_size, overlap=overlap)[0] if temporal is not None else [None] * len(img_patches)

    out_patches = []
    with torch.no_grad():
        for ip, mp, sp, tp in zip(img_patches, msk_patches, sar_patches, tmp_patches):
            img_t = torch.from_numpy(ip).unsqueeze(0).float().to(device)
            msk_t = torch.from_numpy(mp).unsqueeze(0).float().to(device)
            sar_t = torch.from_numpy(sp).unsqueeze(0).float().to(device) if sp is not None else None
            tmp_t = torch.from_numpy(tp).unsqueeze(0).float().to(device) if tp is not None else None
            out = recon_model(img_t, msk_t, sar=sar_t, temporal=tmp_t) if is_hybrid else recon_model(img_t, msk_t)
            out_patches.append(out.squeeze(0).cpu().numpy())

    reconstructed = reconstruct_from_tiles(
        out_patches, positions, (c, h, w), patch_size=patch_size, overlap=overlap
    )
    # Final global composite ensures zero distortion in clear pixels
    mask_3d = mask[np.newaxis, :, :]
    final = image * (1.0 - mask_3d) + reconstructed * mask_3d
    return np.clip(final, 0.0, 1.0)
