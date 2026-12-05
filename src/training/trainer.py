"""
Trainer for CloudMaskUNet with AMP support, warmup + cosine LR, early stopping,
and resume-safe checkpoints.
"""

import os
import time
from typing import Dict

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.losses import BCEDiceLoss
from src.training.config import TrainingConfig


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
    """Trainer for CloudMaskUNet."""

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
        self.use_amp = bool(config.mixed_precision and "cuda" in str(self.device))

        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        warmup = min(max(0, config.warmup_epochs), max(0, config.num_epochs - 1))
        if warmup > 0:
            s1 = LinearLR(self.optimizer, start_factor=0.2, total_iters=warmup)
            s2 = CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, config.num_epochs - warmup),
                eta_min=config.learning_rate * 0.01
            )
            self.scheduler = SequentialLR(self.optimizer, schedulers=[s1, s2], milestones=[warmup])
        else:
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, config.num_epochs),
                eta_min=config.learning_rate * 0.01
            )

        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
        self.early_stopping = EarlyStopping(patience=config.early_stopping_patience)

        os.makedirs(config.checkpoint_dir, exist_ok=True)
        self.history = {"train_loss": [], "val_loss": [], "val_iou": [], "lr": []}
        self.best_val_loss = float("inf")
        self.start_epoch = 0

    def compute_iou(self, pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
        pred_bin = (pred > threshold).float()
        intersection = (pred_bin * target).sum().item()
        union = (pred_bin + target).clamp(0, 1).sum().item()
        return intersection / (union + 1e-8)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
        for batch in pbar:
            cloudy = batch["cloudy"].to(self.device)
            mask = batch["mask"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                pred = self.model(cloudy)
                loss = self.criterion(pred, mask)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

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
            pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]  ", leave=False)
            for batch in pbar:
                cloudy = batch["cloudy"].to(self.device)
                mask = batch["mask"].to(self.device)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    pred = self.model(cloudy)
                    loss = self.criterion(pred, mask)
                iou = self.compute_iou(pred, mask)

                total_loss += loss.item()
                total_iou += iou
                n_batches += 1
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "iou": f"{iou:.4f}"})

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
            "history": self.history,
            "config": self.config,
        }

        if (epoch + 1) % self.config.save_every == 0:
            path = os.path.join(self.config.checkpoint_dir, f"checkpoint_epoch_{epoch+1:03d}.pt")
            torch.save(checkpoint, path)

        if is_best:
            best_path = os.path.join(self.config.checkpoint_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            print(f"  -> New best model saved (val_loss={metrics['val_loss']:.4f}, iou={metrics['val_iou']:.4f})")

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_loss = checkpoint["metrics"].get("val_loss", float("inf"))
        if "history" in checkpoint:
            self.history = checkpoint["history"]
        print(f"Resumed from epoch {self.start_epoch}")

    def train(self) -> Dict[str, list]:
        print("\nTraining CloudMaskUNet")
        print(f"  Device    : {self.device} (AMP={self.use_amp})")
        print(f"  Epochs    : {self.config.num_epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  LR        : {self.config.learning_rate}")
        print(f"  Params    : {self.model.count_parameters():,}\n")

        for epoch in range(self.start_epoch, self.config.num_epochs):
            t0 = time.time()
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.val_epoch(epoch)
            self.scheduler.step()

            metrics = {**train_metrics, **val_metrics, "lr": self.optimizer.param_groups[0]["lr"]}
            elapsed = time.time() - t0

            print(
                f"Epoch {epoch+1:3d}/{self.config.num_epochs} | "
                f"Train Loss: {metrics['train_loss']:.4f} | "
                f"Val Loss: {metrics['val_loss']:.4f} | "
                f"Val IoU: {metrics['val_iou']:.4f} | "
                f"LR: {metrics['lr']:.6f} | {elapsed:.1f}s"
            )

            for key in self.history:
                if key in metrics:
                    self.history[key].append(metrics[key])

            is_best = metrics["val_loss"] < self.best_val_loss
            if is_best:
                self.best_val_loss = metrics["val_loss"]
            self.save_checkpoint(epoch, metrics, is_best)

            if self.early_stopping.step(metrics["val_loss"]):
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        print(f"\nTraining complete. Best val_loss: {self.best_val_loss:.4f}")
        return self.history
