"""
Trainer for reconstruction models (Baseline U-Net, Hybrid, and optional SpectralRefinementHead).

Features:
- PyTorch AMP (mixed precision) on CUDA
- Linear warmup + Cosine annealing LR scheduler
- Full CombinedReconstructionLoss (L1 + boundary ring + SSIM + NaN-safe SAM + Edge)
- Optional SAR & temporal inputs when present in dataset batches
- Optional joint SpectralRefinementHead training
"""

import os
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.losses import CombinedReconstructionLoss
from src.models.reconstruction.discriminator import PatchGANDiscriminator, LSGANLoss
from src.training.config import TrainingConfig


class ReconstructionTrainer:
    """
    Trainer for cloud removal reconstruction models.
    Works with BaselineReconstructionUNet and HybridCloudRemovalModel.
    Supports optional SpectralRefinementHead and PatchGAN adversarial training.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        model_name: str = "reconstruction",
        refinement_head: Optional[nn.Module] = None,
        use_adversarial: Optional[bool] = None,
    ):
        self.model = model.to(config.device)
        self.refinement_head = refinement_head.to(config.device) if refinement_head else None
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config.device
        self.model_name = model_name
        self.use_amp = bool(config.mixed_precision and "cuda" in str(self.device))
        self.use_adversarial = config.loss.use_adversarial if use_adversarial is None else use_adversarial
        self.adv_weight = config.loss.adversarial_weight

        params = list(self.model.parameters())
        if self.refinement_head is not None:
            params += list(self.refinement_head.parameters())

        self.optimizer = AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)

        if self.use_adversarial:
            self.discriminator = PatchGANDiscriminator(in_channels=4, base_features=32).to(self.device)
            self.disc_optimizer = AdamW(
                self.discriminator.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            self.gan_loss = LSGANLoss().to(self.device)
        else:
            self.discriminator = None
            self.disc_optimizer = None
            self.gan_loss = None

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

        self.criterion = CombinedReconstructionLoss(
            l1_weight=config.loss.l1_weight,
            ssim_weight=config.loss.ssim_weight,
            sam_weight=config.loss.sam_weight,
            edge_weight=config.loss.edge_weight,
            perceptual_weight=config.loss.perceptual_weight,
            use_perceptual=config.loss.use_perceptual
        ).to(self.device)

        os.makedirs(config.checkpoint_dir, exist_ok=True)

        self.history = {
            "train_loss": [],
            "train_l1": [],
            "train_ssim": [],
            "train_sam": [],
            "train_edge": [],
            "val_loss": [],
            "val_l1": [],
            "val_psnr": [],
            "lr": []
        }

        self.best_val_loss = float("inf")
        self.start_epoch = 0
        self.patience_counter = 0

    def compute_psnr(self, pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
        with torch.no_grad():
            mse = F.mse_loss(pred.float(), target.float()).item()
        if mse < 1e-10:
            return 100.0
        return float(20.0 * np.log10(max_val / np.sqrt(mse)))

    def _is_hybrid(self) -> bool:
        return hasattr(self.model, "optical_encoder")

    def _forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        cloudy = batch["cloudy"].to(self.device)
        mask = batch["mask"].to(self.device)
        if self._is_hybrid():
            sar = batch["sar"].to(self.device) if "sar" in batch else None
            temporal = batch["temporal"].to(self.device) if "temporal" in batch else None
            out = self.model(cloudy, mask, sar=sar, temporal=temporal)
        else:
            out = self.model(cloudy, mask)

        if self.refinement_head is not None:
            out = self.refinement_head(out, mask, cloudy)
        return out

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        if self.refinement_head is not None:
            self.refinement_head.train()
        if self.discriminator is not None:
            self.discriminator.train()

        totals = {"loss": 0.0, "l1": 0.0, "ssim": 0.0, "sam": 0.0, "edge": 0.0, "adv": 0.0, "disc": 0.0}
        n = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
        for batch in pbar:
            clear = batch["clear"].to(self.device)
            mask = batch["mask"].to(self.device)

            # 1) Generator step
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                pred = self._forward(batch)
                losses = self.criterion(pred, clear, mask)
                total = losses["total"]
                adv_val = 0.0
                if self.use_adversarial and self.discriminator is not None:
                    fake_logits = self.discriminator(pred, mask)
                    adv_loss = self.gan_loss.generator_loss(fake_logits)
                    total = total + self.adv_weight * adv_loss
                    adv_val = float(adv_loss.item())

            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            if self.refinement_head is not None:
                torch.nn.utils.clip_grad_norm_(self.refinement_head.parameters(), self.config.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # 2) Discriminator step (if adversarial enabled)
            disc_val = 0.0
            if self.use_adversarial and self.discriminator is not None:
                self.disc_optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    real_logits = self.discriminator(clear, mask)
                    fake_logits_d = self.discriminator(pred.detach(), mask)
                    d_loss = self.gan_loss.discriminator_loss(real_logits, fake_logits_d)
                self.scaler.scale(d_loss).backward()
                self.scaler.step(self.disc_optimizer)
                self.scaler.update()
                disc_val = float(d_loss.item())

            totals["loss"] += float(total.item())
            totals["l1"] += float(losses["l1"].item())
            totals["ssim"] += float(losses["ssim"].item())
            totals["sam"] += float(losses["sam"].item())
            totals["edge"] += float(losses["edge"].item())
            totals["adv"] += adv_val
            totals["disc"] += disc_val
            n += 1

            pbar.set_postfix({"loss": f"{total.item():.4f}", "l1": f"{losses['l1'].item():.4f}"})

        return {k: v / max(n, 1) for k, v in totals.items()}

    def val_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        if self.refinement_head is not None:
            self.refinement_head.eval()

        totals = {"loss": 0.0, "l1": 0.0, "psnr": 0.0}
        n = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]  ", leave=False)
            for batch in pbar:
                clear = batch["clear"].to(self.device)
                mask = batch["mask"].to(self.device)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    pred = self._forward(batch)
                    losses = self.criterion(pred, clear, mask)

                psnr = self.compute_psnr(pred, clear)
                totals["loss"] += float(losses["total"].item())
                totals["l1"] += float(losses["l1"].item())
                totals["psnr"] += psnr
                n += 1
                pbar.set_postfix({"loss": f"{losses['total'].item():.4f}", "psnr": f"{psnr:.2f}dB"})

        return {k: v / max(n, 1) for k, v in totals.items()}

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_name": self.model_name,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "metrics": metrics,
            "history": self.history,
            "config": self.config,
        }
        if self.refinement_head is not None:
            checkpoint["refinement_state"] = self.refinement_head.state_dict()

        if (epoch + 1) % self.config.save_every == 0:
            path = os.path.join(self.config.checkpoint_dir, f"checkpoint_epoch_{epoch+1:03d}.pt")
            torch.save(checkpoint, path)

        if is_best:
            best_path = os.path.join(self.config.checkpoint_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            print(
                f"  -> Best model saved "
                f"(val_loss={metrics['val_loss']:.4f}, psnr={metrics['val_psnr']:.2f}dB)"
            )

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state"])
        if self.refinement_head is not None and "refinement_state" in checkpoint:
            self.refinement_head.load_state_dict(checkpoint["refinement_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_loss = checkpoint["metrics"].get("val_loss", float("inf"))
        if "history" in checkpoint:
            self.history = checkpoint["history"]
        print(f"Resumed from epoch {self.start_epoch}")

    def train(self) -> Dict[str, list]:
        mode = self.model.get_mode() if hasattr(self.model, "get_mode") else "baseline"
        params = self.model.count_parameters() if hasattr(self.model, "count_parameters") else 0
        if self.refinement_head is not None:
            params += self.refinement_head.count_parameters()

        print(f"\nTraining: {self.model_name}")
        print(f"  Mode      : {mode}")
        print(f"  Device    : {self.device} (AMP={self.use_amp})")
        print(f"  Epochs    : {self.config.num_epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  LR        : {self.config.learning_rate}")
        print(f"  Params    : {params:,}\n")

        for epoch in range(self.start_epoch, self.config.num_epochs):
            t0 = time.time()
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.val_epoch(epoch)
            self.scheduler.step()

            elapsed = time.time() - t0
            lr = self.optimizer.param_groups[0]["lr"]

            metrics = {
                "train_loss": train_metrics["loss"],
                "train_l1": train_metrics["l1"],
                "train_ssim": train_metrics["ssim"],
                "train_sam": train_metrics["sam"],
                "train_edge": train_metrics["edge"],
                "val_loss": val_metrics["loss"],
                "val_l1": val_metrics["l1"],
                "val_psnr": val_metrics["psnr"],
                "lr": lr
            }

            print(
                f"Epoch {epoch+1:3d}/{self.config.num_epochs} | "
                f"Loss: {metrics['train_loss']:.4f} -> {metrics['val_loss']:.4f} | "
                f"PSNR: {metrics['val_psnr']:.2f}dB | LR: {lr:.6f} | {elapsed:.1f}s"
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

        print("\nTraining complete.")
        print(f"  Best val_loss : {self.best_val_loss:.4f}")
        return self.history
