"""
Full evaluation pipeline for reconstruction models.
Runs inference on test.h5 (including SAR/temporal when available),
computes full-image + cloud-region metrics, and saves JSON + diagnostic plots.
"""

import json
import os
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import HDF5Dataset
from src.evaluation.metrics import CloudRemovalMetrics


class ModelEvaluator:
    """Evaluates a trained reconstruction model on the held-out HDF5 test set."""

    def __init__(
        self,
        model: nn.Module,
        test_h5: str,
        output_dir: str,
        device: str = "cpu",
        model_name: str = "model",
        use_fid: bool = False,
        refinement_head: Optional[nn.Module] = None,
    ):
        self.model = model.to(device).eval()
        self.refinement_head = refinement_head.to(device).eval() if refinement_head else None
        self.test_h5 = test_h5
        self.output_dir = output_dir
        self.device = device
        self.model_name = model_name
        self.metrics = CloudRemovalMetrics(device=device, use_lpips=True, use_fid=use_fid)

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)

    def _forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        cloudy = batch["cloudy"].to(self.device)
        mask = batch["mask"].to(self.device)
        with torch.no_grad():
            if hasattr(self.model, "optical_encoder"):
                sar = batch["sar"].to(self.device) if "sar" in batch else None
                temporal = batch["temporal"].to(self.device) if "temporal" in batch else None
                out = self.model(cloudy, mask, sar=sar, temporal=temporal)
            else:
                out = self.model(cloudy, mask)
            if self.refinement_head is not None:
                out = self.refinement_head(out, mask, cloudy)
        return out

    def run(self, batch_size: int = 4) -> Dict[str, float]:
        dataset = HDF5Dataset(self.test_h5, split="test", augment=False)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        all_cloudys, all_preds, all_clears, all_masks = [], [], [], []
        print(f"\nEvaluating {self.model_name} on test set...")

        for batch in tqdm(loader, desc="Inference"):
            pred = self._forward(batch)
            all_cloudys.append(batch["cloudy"].numpy())
            all_preds.append(pred.cpu().numpy())
            all_clears.append(batch["clear"].numpy())
            all_masks.append(batch["mask"].numpy())

        cloudys = np.concatenate(all_cloudys, axis=0)
        preds = np.concatenate(all_preds, axis=0)
        clears = np.concatenate(all_clears, axis=0)
        masks = np.concatenate(all_masks, axis=0)

        print(f"  Total samples evaluated: {len(preds)}")
        results = self.metrics.compute_batch(preds, clears, masks)
        print(self.metrics.format_results(results))

        metrics_path = os.path.join(self.output_dir, f"{self.model_name}_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nMetrics saved to {metrics_path}")

        self._plot_samples(cloudys, preds, clears, masks, n_samples=min(4, len(preds)))
        self._plot_metrics_bar(results)
        return results

    def _plot_samples(
        self,
        cloudys: np.ndarray,
        preds: np.ndarray,
        clears: np.ndarray,
        masks: np.ndarray,
        n_samples: int = 4
    ) -> None:
        fig, axes = plt.subplots(n_samples, 5, figsize=(20, n_samples * 4))
        if n_samples == 1:
            axes = axes[np.newaxis, :]

        titles = ["Cloudy Input", "Cloud Mask", "Reconstructed", "Ground Truth", "Abs Error (|Pred-GT|)"]

        for i in range(n_samples):
            cloudy_rgb = np.clip(np.transpose(cloudys[i], (1, 2, 0)), 0, 1)
            pred_rgb = np.clip(np.transpose(preds[i], (1, 2, 0)), 0, 1)
            clear_rgb = np.clip(np.transpose(clears[i], (1, 2, 0)), 0, 1)
            err_map = np.abs(pred_rgb - clear_rgb).mean(axis=2)
            mask_2d = masks[i, 0]

            imgs = [cloudy_rgb, mask_2d, pred_rgb, clear_rgb, err_map]
            cmaps = [None, "gray", None, None, "inferno"]

            for j, (img, cmap, title) in enumerate(zip(imgs, cmaps, titles)):
                ax = axes[i, j]
                vmax = 0.35 if j == 4 else 1.0
                ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
                if i == 0:
                    ax.set_title(title, fontsize=11, fontweight="bold")
                if j == 2:
                    s = self.metrics.compute_sample(preds[i], clears[i], masks[i])
                    ax.set_xlabel(f"PSNR: {s['psnr']:.2f}dB | SAM: {s['sam']:.1f}°", fontsize=9)
                ax.axis("off")

        plt.suptitle(f"{self.model_name} — Cloud Removal Results", fontsize=14, fontweight="bold", y=1.01)
        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, "plots", f"{self.model_name}_samples.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()

    def _plot_metrics_bar(self, results: Dict[str, float]) -> None:
        main_metrics = {
            k: v for k, v in results.items()
            if k in ["psnr", "ssim", "rmse", "mae", "sam", "ndvi_mae"]
        }
        if not main_metrics:
            return

        fig, axes = plt.subplots(1, len(main_metrics), figsize=(4 * len(main_metrics), 5))
        if len(main_metrics) == 1:
            axes = [axes]

        colors = ["#2196F3", "#4CAF50", "#FF5722", "#FF9800", "#9C27B0", "#009688"]
        for ax, (metric, value), color in zip(axes, main_metrics.items(), colors):
            std = results.get(f"{metric}_std", 0.0)
            ax.bar([metric.upper()], [value], yerr=[std], color=color, alpha=0.85, capsize=5, width=0.5)
            ax.set_title(metric.upper(), fontweight="bold")
            ax.set_ylabel("Value")
            ax.text(0, value + std + 0.01, f"{value:.4f}", ha="center", va="bottom", fontsize=10)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.suptitle(f"{self.model_name} — Evaluation Metrics", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, "plots", f"{self.model_name}_metrics.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
