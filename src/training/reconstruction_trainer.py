"""
Trainer for reconstruction models (Baseline U-Net and Hybrid).
Handles: training loop, validation, checkpointing, early stopping.
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Optional
from tqdm import tqdm

from src.training.config import TrainingConfig
from src.models.losses import CombinedReconstructionLoss


class ReconstructionTrainer:
    """
    Trainer for cloud removal reconstruction models.
    Works with both BaselineReconstructionUNet and HybridCloudRemovalModel.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        model_name: str = "reconstruction"
    ):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config.device
        self.model_name = model_name

        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.num_epochs,
            eta_min=config.learning_rate * 0.01
        )

        self.criterion = CombinedReconstructionLoss(
            l1_weight=config.loss.l1_weight,
            ssim_weight=config.loss.ssim_weight,
            sam_weight=config.loss.sam_weight,
            perceptual_weight=config.loss.perceptual_weight,
            use_perceptual=config.loss.use_perceptual
        )

        os.makedirs(config.checkpoint_dir, exist_ok=True)

        self.history = {
            "train_loss": [],
            "train_l1": [],
            "train_ssim": [],
            "train_sam": [],
            "val_loss": [],
            "val_l1": [],
            "val_psnr": [],
            "lr": []
        }

        self.best_val_loss = float("inf")
        self.start_epoch = 0
        self.patience_counter = 0

    def compute_psnr(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        max_val: float = 1.0
    ) -> float:
        with torch.no_grad():
            mse = F.mse_loss(pred, target).item()
        if mse < 1e-10:
            return 100.0
        return float(20 * np.log10(max_val / np.sqrt(mse)))

    def _forward(
        self,
        cloudy: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """Unified forward for baseline and hybrid models."""
        if self._is_hybrid():
            return self.model(cloudy, mask, sar=None, temporal=None)
        return self.model(cloudy, mask)

    def _is_hybrid(self) -> bool:
        return hasattr(self.model, "optical_encoder")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        totals = {"loss": 0.0, "l1": 0.0, "ssim": 0.0, "sam": 0.0}
        n = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1} [Train]",
            leave=False
        )

        for batch in pbar:
            cloudy = batch["cloudy"].to(self.device)
            clear  = batch["clear"].to(self.device)
            mask   = batch["mask"].to(self.device)

            self.optimizer.zero_grad()

            pred = self._forward(cloudy, mask)

            # Only L1 for backprop — stable and gradient-safe
            l1_loss = self.criterion.l1(pred, clear, mask)

            # Add SSIM only if it's valid
            ssim_loss = self.criterion.ssim(pred, clear)
            if torch.isnan(ssim_loss) or torch.isinf(ssim_loss):
                ssim_loss = torch.zeros(1, device=self.device)[0]

            total = (
                self.criterion.l1_weight * l1_loss +
                self.criterion.ssim_weight * ssim_loss
            )

            total.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip
            )

            self.optimizer.step()

            # Log all losses without gradient
            with torch.no_grad():
                sam_loss = self.criterion.sam(pred, clear)
                if torch.isnan(sam_loss):
                    sam_loss = torch.tensor(0.0)

            totals["loss"] += total.item()
            totals["l1"]   += l1_loss.item()
            totals["ssim"] += ssim_loss.item()
            totals["sam"]  += sam_loss.item()
            n += 1

            pbar.set_postfix({
                "loss": f"{total.item():.4f}",
                "l1":   f"{l1_loss.item():.4f}"
            })

        return {k: v / max(n, 1) for k, v in totals.items()}

    def val_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        totals = {"loss": 0.0, "l1": 0.0, "psnr": 0.0}
        n = 0

        with torch.no_grad():
            pbar = tqdm(
                self.val_loader,
                desc=f"Epoch {epoch+1} [Val]  ",
                leave=False
            )
            for batch in pbar:
                cloudy = batch["cloudy"].to(self.device)
                clear  = batch["clear"].to(self.device)
                mask   = batch["mask"].to(self.device)

                pred = self._forward(cloudy, mask)

                l1_loss   = self.criterion.l1(pred, clear, mask)
                ssim_loss = self.criterion.ssim(pred, clear)
                sam_loss  = self.criterion.sam(pred, clear)

                total = (
                    self.criterion.l1_weight   * l1_loss  +
                    self.criterion.ssim_weight * ssim_loss +
                    self.criterion.sam_weight  * sam_loss
                )

                psnr = self.compute_psnr(pred, clear)

                totals["loss"] += total.item()
                totals["l1"]   += l1_loss.item()
                totals["psnr"] += psnr
                n += 1

                pbar.set_postfix({
                    "loss": f"{total.item():.4f}",
                    "psnr": f"{psnr:.2f}dB"
                })

        return {k: v / max(n, 1) for k, v in totals.items()}

    def save_checkpoint(
        self,
        epoch: int,
        metrics: dict,
        is_best: bool = False
    ) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_name": self.model_name,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "metrics": metrics,
            "history": self.history
        }

        if (epoch + 1) % self.config.save_every == 0:
            path = os.path.join(
                self.config.checkpoint_dir,
                f"checkpoint_epoch_{epoch+1:03d}.pt"
            )
            torch.save(checkpoint, path)

        if is_best:
            best_path = os.path.join(
                self.config.checkpoint_dir,
                "best_model.pt"
            )
            torch.save(checkpoint, best_path)
            print(
                f"  -> Best model saved "
                f"(val_loss={metrics['val_loss']:.4f}, "
                f"psnr={metrics['val_psnr']:.2f}dB)"
            )

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_loss = checkpoint["metrics"].get(
            "val_loss", float("inf")
        )
        if "history" in checkpoint:
            self.history = checkpoint["history"]
        print(f"Resumed from epoch {self.start_epoch}")

    def train(self) -> Dict[str, list]:
        mode = self.model.get_mode() \
            if hasattr(self.model, "get_mode") else "baseline"
        params = self.model.count_parameters() \
            if hasattr(self.model, "count_parameters") else 0

        print(f"\nTraining: {self.model_name}")
        print(f"  Mode      : {mode}")
        print(f"  Device    : {self.device}")
        print(f"  Epochs    : {self.config.num_epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  LR        : {self.config.learning_rate}")
        print(f"  Params    : {params:,}")
        print()

        for epoch in range(self.start_epoch, self.config.num_epochs):
            t0 = time.time()

            train_metrics = self.train_epoch(epoch)
            val_metrics   = self.val_epoch(epoch)
            self.scheduler.step()

            elapsed = time.time() - t0
            lr = self.optimizer.param_groups[0]["lr"]

            metrics = {
                "train_loss": train_metrics["loss"],
                "train_l1":   train_metrics["l1"],
                "train_ssim": train_metrics["ssim"],
                "train_sam":  train_metrics["sam"],
                "val_loss":   val_metrics["loss"],
                "val_l1":     val_metrics["l1"],
                "val_psnr":   val_metrics["psnr"],
                "lr": lr
            }

            print(
                f"Epoch {epoch+1:3d}/{self.config.num_epochs} | "
                f"Loss: {metrics['train_loss']:.4f} -> "
                f"{metrics['val_loss']:.4f} | "
                f"PSNR: {metrics['val_psnr']:.2f}dB | "
                f"LR: {lr:.6f} | "
                f"{elapsed:.1f}s"
            )

            for key in self.history:
                if key in metrics:
                    self.history[key].append(metrics[key])

            is_best = metrics["val_loss"] < self.best_val_loss
            if is_best:
                self.best_val_loss = metrics["val_loss"]
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            self.save_checkpoint(epoch, metrics, is_best)

            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        print(f"\nTraining complete.")
        print(f"  Best val_loss : {self.best_val_loss:.4f}")
        return self.history