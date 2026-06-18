"""
Train the cloud mask U-Net.

Usage:
    python scripts/train_cloud_mask.py
    python scripts/train_cloud_mask.py --epochs 5 --batch_size 4
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models.cloud_mask.unet import CloudMaskUNet
from src.data.dataset import get_dataloaders
from src.training.config import load_training_config
from src.training.trainer import CloudMaskTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("Cloud Mask U-Net — Training")
    print("=" * 60)

    # Load config
    config = load_training_config("configs/baseline.yaml")
    config.num_epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.checkpoint_dir = "models/checkpoints/cloud_mask"
    config.features = [32, 64, 128, 256]
    config.early_stopping_patience = 5

    print(f"Device: {config.device}")

    # Dataloaders
    train_loader, val_loader = get_dataloaders(
        train_h5=config.train_h5,
        val_h5=config.val_h5,
        batch_size=config.batch_size,
        patch_size=config.patch_size,
        num_workers=0
    )

    # Model
    model = CloudMaskUNet(
        in_channels=3,
        features=config.features,
        dropout=config.dropout
    )
    print(f"Model parameters: {model.count_parameters():,}")

    # Trainer
    trainer = CloudMaskTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )

    # Resume if requested
    if args.resume and os.path.exists(args.resume):
        trainer.load_checkpoint(args.resume)

    # Train
    history = trainer.train()

    # Save history
    import json
    os.makedirs("models", exist_ok=True)
    with open("models/cloud_mask_history.json", "w") as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.items()},
            f, indent=2
        )
    print("\nHistory saved to models/cloud_mask_history.json")
    print("\nNext: Phase 3 — Reconstruction Model")


if __name__ == "__main__":
    main()