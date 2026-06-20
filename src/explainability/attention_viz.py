"""
Attention map visualization for cloud removal models.

Extracts and visualizes:
- Encoder feature activations at each scale
- Bottleneck attention maps
- Skip connection importance maps
- Cross-attention weights (hybrid model)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional, Tuple
import os


class FeatureExtractor:
    """
    Hook-based feature extractor.
    Attaches forward hooks to model layers and captures activations.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.activations = {}
        self.hooks = []

    def register_hooks(self, layer_names: Dict[str, nn.Module]) -> None:
        """
        Register forward hooks on specified layers.
        layer_names: dict of {name: module}
        """
        self._clear_hooks()

        for name, layer in layer_names.items():
            hook = layer.register_forward_hook(
                self._make_hook(name)
            )
            self.hooks.append(hook)

    def _make_hook(self, name: str):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                self.activations[name] = output[0].detach().cpu()
            else:
                self.activations[name] = output.detach().cpu()
        return hook_fn

    def _clear_hooks(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.activations = {}

    def clear(self) -> None:
        self._clear_hooks()

    def get_activation(self, name: str) -> Optional[np.ndarray]:
        if name not in self.activations:
            return None
        act = self.activations[name]
        # Mean across channels -> (H, W)
        return act[0].mean(dim=0).numpy()


class EncoderAttentionVisualizer:
    """
    Visualizes encoder feature maps at each scale.
    Shows what spatial regions the model focuses on.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu"
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.extractor = FeatureExtractor(model)

    def _register_encoder_hooks(self) -> None:
        """Register hooks on all encoder blocks."""
        hooks = {}

        # Baseline U-Net encoders
        if hasattr(self.model, "encoders"):
            for i, encoder in enumerate(self.model.encoders):
                hooks[f"encoder_{i}"] = encoder.conv

        # Hybrid model optical encoder
        elif hasattr(self.model, "optical_encoder"):
            for i, block in enumerate(self.model.optical_encoder.blocks):
                hooks[f"optical_enc_{i}"] = block

        # Bottleneck
        if hasattr(self.model, "bottleneck"):
            hooks["bottleneck"] = self.model.bottleneck
        elif hasattr(self.model, "optical_encoder"):
            hooks["bottleneck"] = self.model.optical_encoder.bottleneck

        self.extractor.register_hooks(hooks)

    def extract_feature_maps(
        self,
        cloudy: torch.Tensor,
        mask: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        """
        Run forward pass and extract feature maps.
        cloudy: (1, C, H, W)
        mask:   (1, 1, H, W)
        """
        self._register_encoder_hooks()

        with torch.no_grad():
            if hasattr(self.model, "optical_encoder"):
                _ = self.model(
                    cloudy.to(self.device),
                    mask.to(self.device),
                    sar=None, temporal=None
                )
            else:
                _ = self.model(
                    cloudy.to(self.device),
                    mask.to(self.device)
                )

        feature_maps = {}
        for name in self.extractor.activations:
            feature_maps[name] = self.extractor.get_activation(name)

        return feature_maps

    def visualize(
        self,
        cloudy: np.ndarray,
        mask: np.ndarray,
        pred: np.ndarray,
        clear: np.ndarray,
        output_path: str
    ) -> None:
        """
        Full attention visualization figure.
        cloudy, pred, clear: (C, H, W)
        mask: (1, H, W)
        """
        cloudy_t = torch.from_numpy(cloudy).unsqueeze(0).float()
        mask_t   = torch.from_numpy(mask).unsqueeze(0).float()

        feature_maps = self.extract_feature_maps(cloudy_t, mask_t)

        n_maps = len(feature_maps)
        fig = plt.figure(figsize=(20, 10))
        gs = gridspec.GridSpec(2, max(n_maps + 2, 4))

        # Top row: input images
        ax_cloudy = fig.add_subplot(gs[0, 0])
        ax_mask   = fig.add_subplot(gs[0, 1])
        ax_pred   = fig.add_subplot(gs[0, 2])
        ax_clear  = fig.add_subplot(gs[0, 3])

        ax_cloudy.imshow(
            np.transpose(np.clip(cloudy, 0, 1), (1, 2, 0))
        )
        ax_cloudy.set_title("Cloudy Input", fontweight="bold")
        ax_cloudy.axis("off")

        ax_mask.imshow(mask[0], cmap="gray", vmin=0, vmax=1)
        ax_mask.set_title("Cloud Mask", fontweight="bold")
        ax_mask.axis("off")

        ax_pred.imshow(
            np.transpose(np.clip(pred, 0, 1), (1, 2, 0))
        )
        ax_pred.set_title("Reconstructed", fontweight="bold")
        ax_pred.axis("off")

        ax_clear.imshow(
            np.transpose(np.clip(clear, 0, 1), (1, 2, 0))
        )
        ax_clear.set_title("Ground Truth", fontweight="bold")
        ax_clear.axis("off")

        # Bottom row: feature maps
        for col, (name, fmap) in enumerate(feature_maps.items()):
            if fmap is None:
                continue
            ax = fig.add_subplot(gs[1, col])

            # Normalize feature map to [0,1]
            fmap_norm = (fmap - fmap.min()) / (
                fmap.max() - fmap.min() + 1e-8
            )

            # Resize to match input
            H, W = cloudy.shape[1], cloudy.shape[2]
            fmap_resized = F.interpolate(
                torch.from_numpy(fmap_norm).unsqueeze(0).unsqueeze(0).float(),
                size=(H, W),
                mode="bilinear",
                align_corners=False
            ).squeeze().numpy()

            im = ax.imshow(fmap_resized, cmap="hot", vmin=0, vmax=1)
            ax.set_title(f"{name}\n({fmap.shape})", fontsize=8)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046)

        plt.suptitle(
            "Encoder Feature Maps — Attention Analysis",
            fontsize=14, fontweight="bold"
        )
        plt.tight_layout()

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Attention map saved to {output_path}")
        self.extractor.clear()