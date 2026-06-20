"""
Train reconstruction models (baseline and hybrid).

Usage:
    # Train baseline U-Net
    python scripts/train_reconstruction.py --model baseline --epochs 2

    # Train hybrid model
    python scripts/train_reconstruction.py --model hybrid --epochs 2

    # Resume training
    python scripts/train_reconstruction.py --model baseline --resume models/checkpoints/baseline_recon/best_model.pt
"""

import os
import sys
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.reconstruction.hybrid import HybridCloudRemovalModel
from src.models.reconstruction.refinement import SpectralRefinementHead
from src.data.dataset import get_dataloaders
from src.training.config import load_training_config, LossConfig
from src.training.reconstruction_trainer import ReconstructionTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="baseline",
        choices=["baseline", "hybrid"],
        help="Model type to train"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print(f"Cloud Removal — Reconstruction Training [{args.model}]")
    print("=" * 60)

    # Config
    config = load_training_config("configs/baseline.yaml")
    config.num_epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.early_stopping_patience = 8
    config.save_every = 5
    config.gradient_clip = 1.0

    # Loss config
    config.loss = LossConfig(
        l1_weight=1.0,
        ssim_weight=0.5,
        sam_weight=0.3,
        perceptual_weight=0.0,
        use_perceptual=False
    )

    print(f"Device: {config.device}")

    # Dataloaders
    train_loader, val_loader = get_dataloaders(
        train_h5=config.train_h5,
        val_h5=config.val_h5,
        batch_size=config.batch_size,
        patch_size=config.patch_size,
        num_workers=0
    )

    # Build model
    if args.model == "baseline":
        model = BaselineReconstructionUNet(
            in_channels=3,
            out_channels=3,
            features=[32, 64, 128, 256],
            dropout=0.2
        )
        config.checkpoint_dir = "models/checkpoints/baseline_recon"
        model_name = "baseline_unet"

    else:
        model = HybridCloudRemovalModel(
            optical_channels=3,
            sar_channels=2,
            temporal_channels=3,
            features=[32, 64, 128, 256],
            embed_dim=128,
            num_heads=4,
            dropout=0.1
        )
        config.checkpoint_dir = "models/checkpoints/hybrid_recon"
        model_name = "hybrid"

    print(f"Parameters: {model.count_parameters():,}")

    # Trainer
    trainer = ReconstructionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        model_name=model_name
    )

    # Resume if requested
    if args.resume and os.path.exists(args.resume):
        trainer.load_checkpoint(args.resume)

    # Train
    history = trainer.train()

    # Save history
    os.makedirs("models", exist_ok=True)
    history_path = f"models/{model_name}_history.json"
    with open(history_path, "w") as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.items()},
            f, indent=2
        )
    print(f"\nHistory saved to {history_path}")
    print("\nNext: Phase 5 — Evaluation Suite")


if __name__ == "__main__":
    main()