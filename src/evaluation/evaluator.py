"""
Full evaluation pipeline.
Loads a trained model, runs inference on test set,
computes all metrics, saves results and visualizations.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, Optional, List
from tqdm import tqdm

from src.evaluation.metrics import CloudRemovalMetrics
from src.data.dataset import HDF5Dataset


class ModelEvaluator:
    """
    Evaluates a trained reconstruction model on the test set.
    Saves metrics, plots, and per-sample results.
    """

    def __init__(
        self,
        model: nn.Module,
        test_h5: str,
        output_dir: str,
        device: str = "cpu",
        model_name: str = "model"
    ):
        self.model = model.to(device)
        self.model.eval()
        self.test_h5 = test_h5
        self.output_dir = output_dir
        self.device = device
        self.model_name = model_name
        self.metrics = CloudRemovalMetrics(device=device, use_lpips=True)

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)

    def _forward(
        self,
        cloudy: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            if hasattr(self.model, "optical_encoder"):
                return self.model(cloudy, mask, sar=None, temporal=None)
            return self.model(cloudy, mask)

    def run(self, batch_size: int = 4) -> Dict[str, float]:
        """Run full evaluation and return aggregated metrics."""
        dataset = HDF5Dataset(
            self.test_h5,
            split="test",
            augment=False
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        all_preds = []
        all_clears = []
        all_masks = []

        print(f"\nEvaluating {self.model_name} on test set...")

        for batch in tqdm(loader, desc="Inference"):
            cloudy = batch["cloudy"].to(self.device)
            clear  = batch["clear"].to(self.device)
            mask   = batch["mask"].to(self.device)

            pred = self._forward(cloudy, mask)

            all_preds.append(pred.cpu().numpy())
            all_clears.append(clear.cpu().numpy())
            all_masks.append(mask.cpu().numpy())

        preds   = np.concatenate(all_preds, axis=0)
        clears  = np.concatenate(all_clears, axis=0)
        masks   = np.concatenate(all_masks, axis=0)

        print(f"  Total samples evaluated: {len(preds)}")

        # Compute metrics
        results = self.metrics.compute_batch(preds, clears, masks)
        print(self.metrics.format_results(results))

        # Save metrics to JSON
        metrics_path = os.path.join(
            self.output_dir, f"{self.model_name}_metrics.json"
        )
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nMetrics saved to {metrics_path}")

        # Generate visualizations
        self._plot_samples(preds, clears, masks,
                          dataset, n_samples=min(4, len(preds)))
        self._plot_metrics_bar(results)

        return results

    def _plot_samples(
        self,
        preds: np.ndarray,
        clears: np.ndarray,
        masks: np.ndarray,
        dataset: HDF5Dataset,
        n_samples: int = 4
    ) -> None:
        """Plot cloudy / predicted / clear side by side."""
        import h5py

        with h5py.File(self.test_h5, "r") as f:
            cloudys = f["cloudy"][:n_samples]

        fig, axes = plt.subplots(n_samples, 4, figsize=(16, n_samples * 4))
        if n_samples == 1:
            axes = axes[np.newaxis, :]

        titles = ["Cloudy Input", "Cloud Mask", "Reconstructed", "Ground Truth"]

        for i in range(n_samples):
            # Convert CHW -> HWC for display, use RGB (bands 2,1,0 -> R,G,B)
            cloudy_rgb = np.transpose(cloudys[i], (1, 2, 0))
            pred_rgb   = np.transpose(preds[i], (1, 2, 0))
            clear_rgb  = np.transpose(clears[i], (1, 2, 0))
            mask_2d    = masks[i, 0]

            # Clip for display
            cloudy_rgb = np.clip(cloudy_rgb, 0, 1)
            pred_rgb   = np.clip(pred_rgb, 0, 1)
            clear_rgb  = np.clip(clear_rgb, 0, 1)

            imgs = [cloudy_rgb, mask_2d, pred_rgb, clear_rgb]
            cmaps = [None, "gray", None, None]

            for j, (img, cmap, title) in enumerate(
                zip(imgs, cmaps, titles)
            ):
                ax = axes[i, j]
                ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
                if i == 0:
                    ax.set_title(title, fontsize=12, fontweight="bold")

                # Add PSNR for reconstructed column
                if j == 2:
                    psnr = self.metrics.compute_sample(
                        preds[i], clears[i]
                    )["psnr"]
                    ax.set_xlabel(f"PSNR: {psnr:.2f}dB", fontsize=9)

                ax.axis("off")

        plt.suptitle(
            f"{self.model_name} — Cloud Removal Results",
            fontsize=14, fontweight="bold", y=1.02
        )
        plt.tight_layout()

        plot_path = os.path.join(
            self.output_dir, "plots",
            f"{self.model_name}_samples.png"
        )
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Sample plot saved to {plot_path}")

    def _plot_metrics_bar(self, results: Dict[str, float]) -> None:
        """Bar chart of all metrics."""
        main_metrics = {
            k: v for k, v in results.items()
            if k in ["psnr", "ssim", "rmse", "mae", "sam"]
            and not k.endswith("_std")
        }

        fig, axes = plt.subplots(1, len(main_metrics),
                                  figsize=(4 * len(main_metrics), 5))

        colors = ["#2196F3", "#4CAF50", "#FF5722", "#FF9800", "#9C27B0"]

        for ax, (metric, value), color in zip(
            axes, main_metrics.items(), colors
        ):
            std = results.get(f"{metric}_std", 0)
            ax.bar([metric.upper()], [value],
                   yerr=[std], color=color, alpha=0.85,
                   capsize=5, width=0.5)
            ax.set_title(metric.upper(), fontweight="bold")
            ax.set_ylabel("Value")
            ax.text(0, value + std + 0.01, f"{value:.4f}",
                   ha="center", va="bottom", fontsize=11)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.suptitle(
            f"{self.model_name} — Evaluation Metrics",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout()

        plot_path = os.path.join(
            self.output_dir, "plots",
            f"{self.model_name}_metrics.png"
        )
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Metrics plot saved to {plot_path}")