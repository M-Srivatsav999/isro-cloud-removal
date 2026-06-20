"""
GradCAM for cloud removal models.

Gradient-weighted Class Activation Maps show which
input regions most influence the reconstruction output.

For cloud removal, we compute GradCAM with respect to:
- Reconstruction loss (which regions drive the loss?)
- Output activation magnitude (which regions are most active?)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Dict
import os


class GradCAM:
    """
    GradCAM implementation for encoder-decoder models.
    Hooks into the bottleneck layer for maximum receptive field.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: str = "cpu"
    ):
        self.model = model.to(device)
        self.device = device
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # Register hooks
        self._fwd_hook = target_layer.register_forward_hook(
            self._save_activation
        )
        self._bwd_hook = target_layer.register_full_backward_hook(
            self._save_gradient
        )

    def _save_activation(self, module, input, output):
        if isinstance(output, tuple):
            self.activations = output[0].detach()
        else:
            self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        if isinstance(grad_output, tuple):
            self.gradients = grad_output[0].detach()
        else:
            self.gradients = grad_output.detach()

    def compute(
        self,
        cloudy: torch.Tensor,
        mask: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """
        Compute GradCAM heatmap.

        cloudy : (1, C, H, W)
        mask   : (1, 1, H, W)
        target_mask: (1, 1, H, W) region to focus on (cloud area)

        Returns: (H, W) normalized heatmap in [0,1]
        """
        self.model.eval()
        cloudy = cloudy.to(self.device).requires_grad_(False)
        mask_t = mask.to(self.device).requires_grad_(False)

        # Forward pass
        if hasattr(self.model, "optical_encoder"):
            output = self.model(cloudy, mask_t, sar=None, temporal=None)
        else:
            output = self.model(cloudy, mask_t)

        # Score: mean output in cloud region
        if target_mask is not None:
            region = target_mask.to(self.device)
            score = (output * region).sum()
        else:
            score = output.mean()

        # Backward pass
        self.model.zero_grad()
        score.backward()

        if self.gradients is None or self.activations is None:
            return np.zeros(
                (cloudy.shape[2], cloudy.shape[3])
            )

        # Global average pool gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1,C,1,1)

        # Weighted sum of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1,1,H,W)
        cam = F.relu(cam)

        # Resize to input resolution
        H, W = cloudy.shape[2], cloudy.shape[3]
        cam = F.interpolate(
            cam, size=(H, W),
            mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()

        # Normalize
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam.astype(np.float32)

    def remove_hooks(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def visualize(
        self,
        cloudy: np.ndarray,
        mask: np.ndarray,
        cam: np.ndarray,
        pred: np.ndarray,
        clear: np.ndarray,
        output_path: str
    ) -> None:
        """
        Visualize GradCAM overlaid on input image.
        """
        fig, axes = plt.subplots(1, 5, figsize=(22, 5))

        cloudy_rgb = np.transpose(np.clip(cloudy, 0, 1), (1, 2, 0))
        pred_rgb   = np.transpose(np.clip(pred, 0, 1), (1, 2, 0))
        clear_rgb  = np.transpose(np.clip(clear, 0, 1), (1, 2, 0))

        # GradCAM overlay
        cam_colored = plt.cm.jet(cam)[..., :3]  # (H,W,3)
        overlay = 0.5 * cloudy_rgb + 0.5 * cam_colored

        data = [
            (cloudy_rgb, "Cloudy Input", None),
            (mask[0],    "Cloud Mask",   "gray"),
            (cam,        "GradCAM\n(Bottleneck)", "jet"),
            (overlay,    "GradCAM Overlay", None),
            (pred_rgb,   "Reconstructed", None),
        ]

        for ax, (img, title, cmap) in zip(axes, data):
            if cmap is not None:
                im = ax.imshow(
                    img, cmap=cmap,
                    vmin=0, vmax=1
                )
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            else:
                ax.imshow(
                    np.clip(img, 0, 1),
                    vmin=0, vmax=1
                )
            ax.set_title(title, fontweight="bold", fontsize=10)
            ax.axis("off")

        plt.suptitle(
            "GradCAM — Gradient-weighted Activation Maps",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout()

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"GradCAM saved to {output_path}")


def get_target_layer(model: nn.Module) -> nn.Module:
    """
    Get the bottleneck layer for GradCAM.
    Works for both baseline and hybrid models.
    """
    if hasattr(model, "bottleneck"):
        return model.bottleneck
    elif hasattr(model, "optical_encoder"):
        return model.optical_encoder.bottleneck
    else:
        # Fallback: last encoder block
        return list(model.modules())[-3]