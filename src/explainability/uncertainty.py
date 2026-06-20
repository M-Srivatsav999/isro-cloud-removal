"""
Uncertainty estimation using Monte Carlo Dropout.

During inference, keep dropout layers active and run
multiple forward passes. The variance across passes
is the model's uncertainty — higher variance means
the model is less confident about that region.

This is particularly useful for:
- Identifying regions where reconstruction is unreliable
- Flagging areas needing human review
- Quantifying reconstruction confidence
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict
import os


def enable_dropout(model: nn.Module) -> None:
    """Enable dropout layers during inference for MC Dropout."""
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d)):
            module.train()


class MCDropoutUncertainty:
    """
    Monte Carlo Dropout uncertainty estimation.

    Runs N forward passes with dropout active.
    Returns mean prediction and per-pixel uncertainty.
    """

    def __init__(
        self,
        model: nn.Module,
        n_passes: int = 20,
        device: str = "cpu"
    ):
        self.model = model.to(device)
        self.n_passes = n_passes
        self.device = device

    def _forward(
        self,
        cloudy: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        if hasattr(self.model, "optical_encoder"):
            return self.model(cloudy, mask, sar=None, temporal=None)
        return self.model(cloudy, mask)

    def predict(
        self,
        cloudy: torch.Tensor,
        mask: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run MC Dropout inference.

        Returns:
            mean_pred    : (C, H, W) mean prediction
            uncertainty  : (H, W) per-pixel uncertainty (std)
            all_preds    : (N, C, H, W) all MC predictions
        """
        cloudy = cloudy.to(self.device)
        mask   = mask.to(self.device)

        # Set model to eval but keep dropout active
        self.model.eval()
        enable_dropout(self.model)

        predictions = []

        with torch.no_grad():
            for _ in range(self.n_passes):
                pred = self._forward(cloudy, mask)
                predictions.append(pred.cpu().numpy())

        predictions = np.stack(predictions, axis=0)  # (N, B, C, H, W)

        # Take first batch item
        predictions = predictions[:, 0]  # (N, C, H, W)

        mean_pred   = predictions.mean(axis=0)      # (C, H, W)
        uncertainty = predictions.std(axis=0).mean(axis=0)  # (H, W)

        return mean_pred, uncertainty, predictions

    def visualize(
        self,
        cloudy: np.ndarray,
        mask: np.ndarray,
        mean_pred: np.ndarray,
        uncertainty: np.ndarray,
        clear: np.ndarray,
        output_path: str
    ) -> None:
        """
        Visualize uncertainty alongside prediction.
        """
        fig, axes = plt.subplots(1, 5, figsize=(22, 5))

        images = [
            (np.transpose(np.clip(cloudy, 0, 1), (1, 2, 0)),
             "Cloudy Input", None),
            (mask[0], "Cloud Mask", "gray"),
            (np.transpose(np.clip(mean_pred, 0, 1), (1, 2, 0)),
             "MC Mean Prediction", None),
            (uncertainty, "Uncertainty Map\n(MC Dropout Std)", "plasma"),
            (np.transpose(np.clip(clear, 0, 1), (1, 2, 0)),
             "Ground Truth", None),
        ]

        for ax, (img, title, cmap) in zip(axes, images):
            if cmap is not None:
                im = ax.imshow(img, cmap=cmap)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            else:
                ax.imshow(img, vmin=0, vmax=1)
            ax.set_title(title, fontweight="bold", fontsize=10)
            ax.axis("off")

        # Add uncertainty statistics
        fig.text(
            0.5, -0.02,
            f"Mean uncertainty: {uncertainty.mean():.4f} | "
            f"Max uncertainty: {uncertainty.max():.4f} | "
            f"MC passes: {self.n_passes}",
            ha="center", fontsize=10,
            style="italic"
        )

        plt.suptitle(
            "Monte Carlo Dropout — Uncertainty Estimation",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout()

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Uncertainty map saved to {output_path}")

    def compute_confidence_score(
        self,
        uncertainty: np.ndarray,
        mask: np.ndarray
    ) -> Dict:
        """
        Compute confidence score for the reconstruction.
        Higher score = more confident.
        """
        if mask.ndim == 3:
            mask_2d = mask[0]
        else:
            mask_2d = mask

        cloud_region = mask_2d > 0.5
        clear_region = ~cloud_region

        cloud_uncertainty = uncertainty[cloud_region].mean() \
            if cloud_region.sum() > 0 else 0.0
        clear_uncertainty = uncertainty[clear_region].mean() \
            if clear_region.sum() > 0 else 0.0
        overall = uncertainty.mean()

        confidence = max(0.0, 1.0 - overall * 10)

        return {
            "overall_uncertainty": float(overall),
            "cloud_region_uncertainty": float(cloud_uncertainty),
            "clear_region_uncertainty": float(clear_uncertainty),
            "confidence_score": float(confidence)
        }
