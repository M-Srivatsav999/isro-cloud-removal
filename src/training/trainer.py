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


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class CloudMaskTrainer:
    """
    Trainer for CloudMaskUNet.
    Saves best checkpoint, logs metrics, supports resume.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig
    ):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config.device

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

        # Use CombinedReconstructionLoss from src.models.losses
        # (replaces undefined BCEDiceLoss)
        self.criterion = CombinedReconstructionLoss(bce_weight=0.5, dice_weight=0.5)
        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience
        )

        os.makedirs(config.checkpoint_dir, exist_ok=True)

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_iou": [],
            "lr": []
        }
        self.best_val_loss = float("inf")
        self.start_epoch = 0

    def compute_iou(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5
    ) -> float:
        """Intersection over Union for binary masks."""
        pred_bin = (pred > threshold).float()
        intersection = (pred_bin * target).sum().item()
        union = (pred_bin + target).clamp(0, 1).sum().item()
        return intersection / (union + 1e-8)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1} [Train]",
            leave=False
        )

        for batch in pbar:
            cloudy = batch["cloudy"].to(self.device)
            mask = batch["mask"].to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(cloudy)
            loss = self.criterion(pred, mask)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip
            )

            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return {"train_loss": total_loss / max(n_batches, 1)}

    def val_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_iou = 0.0
        n_batches = 0

        with torch.no_grad():
            pbar = tqdm(
                self.val_loader,
                desc=f"Epoch {epoch+1} [Val]  ",
                leave=False
            )
            for batch in pbar:
                cloudy = batch["cloudy"].to(self.device)
                mask = batch["mask"].to(self.device)

                pred = self.model(cloudy)
                loss = self.criterion(pred, mask)
                iou = self.compute_iou(pred, mask)

                total_loss += loss.item()
                total_iou += iou
                n_batches += 1
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "iou": f"{iou:.4f}"
                })

        return {
            "val_loss": total_loss / max(n_batches, 1),
            "val_iou": total_iou / max(n_batches, 1)
        }

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        checkpoint = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "metrics": metrics,
            "config": self.config
        }

        # Save periodic checkpoint
        if (epoch + 1) % self.config.save_every == 0:
            path = os.path.join(
                self.config.checkpoint_dir,
                f"checkpoint_epoch_{epoch+1:03d}.pt"
            )
            torch.save(checkpoint, path)

        # Save best checkpoint
        if is_best:
            best_path = os.path.join(
                self.config.checkpoint_dir, "best_model.pt"
            )
            torch.save(checkpoint, best_path)
            print(f"  -> New best model saved (val_loss={metrics['val_loss']:.4f})")

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_loss = checkpoint["metrics"].get("val_loss", float("inf"))
        print(f"Resumed from epoch {self.start_epoch}")

    def train(self) -> Dict[str, list]:
        print(f"\nTraining CloudMaskUNet")
        print(f"  Device    : {self.device}")
        print(f"  Epochs    : {self.config.num_epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  LR        : {self.config.learning_rate}")
        print(f"  Params    : {self.model.count_parameters():,}")
        print()

        for epoch in range(self.start_epoch, self.config.num_epochs):
            t0 = time.time()

            train_metrics = self.train_epoch(epoch)
            val_metrics = self.val_epoch(epoch)
            self.scheduler.step()

            metrics = {**train_metrics, **val_metrics}
            metrics["lr"] = self.optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0

            # Log
            print(
                f"Epoch {epoch+1:3d}/{self.config.num_epochs} | "
                f"Train Loss: {metrics['train_loss']:.4f} | "
                f"Val Loss: {metrics['val_loss']:.4f} | "
                f"Val IoU: {metrics['val_iou']:.4f} | "
                f"LR: {metrics['lr']:.6f} | "
                f"{elapsed:.1f}s"
            )

            # Track history
            for key in self.history:
                if key in metrics:
                    self.history[key].append(metrics[key])

            # Save checkpoint
            is_best = metrics["val_loss"] < self.best_val_loss
            if is_best:
                self.best_val_loss = metrics["val_loss"]
            self.save_checkpoint(epoch, metrics, is_best)

            # Early stopping
            if self.early_stopping.step(metrics["val_loss"]):
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        print(f"\nTraining complete. Best val_loss: {self.best_val_loss:.4f}")
        return self.history