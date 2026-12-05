"""
Train the cloud mask U-Net.

Usage:
    python scripts/train_cloud_mask.py
    python scripts/train_cloud_mask.py --epochs 5 --batch_size 4
    python scripts/train_cloud_mask.py --features 64 128 256 512 --epochs 30
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.data.dataset import get_dataloaders
from src.models.cloud_mask.unet import CloudMaskUNet
from src.training.config import load_training_config
from src.training.trainer import CloudMaskTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--features", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--train_h5", type=str, default="data/processed/splits/train.h5")
    parser.add_argument("--val_h5", type=str, default="data/processed/splits/val.h5")
    parser.add_argument("--checkpoint_dir", type=str, default="models/checkpoints/cloud_mask")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("Cloud Mask U-Net — Training")
    print("=" * 60)

    config = load_training_config(args.config)
    config.num_epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.checkpoint_dir = args.checkpoint_dir
    config.features = args.features
    config.train_h5 = args.train_h5
    config.val_h5 = args.val_h5
    config.early_stopping_patience = max(5, args.epochs // 3)

    train_loader, val_loader = get_dataloaders(
        train_h5=config.train_h5,
        val_h5=config.val_h5,
        batch_size=config.batch_size,
        patch_size=config.patch_size,
        num_workers=args.num_workers,
    )

    model = CloudMaskUNet(in_channels=3, features=config.features, dropout=config.dropout)
    trainer = CloudMaskTrainer(model=model, train_loader=train_loader, val_loader=val_loader, config=config)

    if args.resume and os.path.exists(args.resume):
        trainer.load_checkpoint(args.resume)

    history = trainer.train()

    os.makedirs("models", exist_ok=True)
    with open("models/cloud_mask_history.json", "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.items()}, f, indent=2)
    print("\nHistory saved to models/cloud_mask_history.json")


if __name__ == "__main__":
    main()
