"""
Train reconstruction models (baseline U-Net or hybrid ASPP+Self-Attention+Cross-Attention).

Usage:
    python scripts/train_reconstruction.py --model baseline --epochs 2
    python scripts/train_reconstruction.py --model hybrid --epochs 2 --refine
    python scripts/train_reconstruction.py --model baseline --features 64 128 256 512 --epochs 60
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.data.dataset import get_dataloaders
from src.models.factory import build_model
from src.training.config import load_training_config
from src.training.reconstruction_trainer import ReconstructionTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "hybrid"])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--features", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--train_h5", type=str, default="data/processed/splits/train.h5")
    parser.add_argument("--val_h5", type=str, default="data/processed/splits/val.h5")
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--refine", action="store_true", help="Jointly train SpectralRefinementHead")
    parser.add_argument("--adversarial", action="store_true", help="Enable PatchGAN LSGAN adversarial loss")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print(f"Cloud Removal — Reconstruction Training [{args.model}]")
    print("=" * 60)

    cfg_path = args.config or (
        "configs/hybrid.yaml" if args.model == "hybrid" else "configs/baseline.yaml"
    )
    config = load_training_config(cfg_path)
    config.num_epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr
    config.features = args.features
    config.train_h5 = args.train_h5
    config.val_h5 = args.val_h5
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.checkpoint_dir = args.checkpoint_dir or (
        "models/checkpoints/hybrid_recon" if args.model == "hybrid"
        else "models/checkpoints/baseline_recon"
    )

    model_name = "hybrid" if args.model == "hybrid" else "baseline_unet"

    train_loader, val_loader = get_dataloaders(
        train_h5=config.train_h5,
        val_h5=config.val_h5,
        batch_size=config.batch_size,
        patch_size=config.patch_size,
        num_workers=args.num_workers,
    )

    model = build_model(
        model_type=args.model,
        features=config.features,
        dropout=config.dropout,
        embed_dim=config.embed_dim,
        num_heads=config.num_heads,
    )
    refinement_head = build_model("refinement") if args.refine else None

    trainer = ReconstructionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        model_name=model_name,
        refinement_head=refinement_head,
        use_adversarial=args.adversarial or config.loss.use_adversarial,
    )

    if args.resume and os.path.exists(args.resume):
        trainer.load_checkpoint(args.resume)

    history = trainer.train()

    os.makedirs("models", exist_ok=True)
    history_path = f"models/{model_name}_history.json"
    with open(history_path, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.items()}, f, indent=2)
    print(f"\nHistory saved to {history_path}")


if __name__ == "__main__":
    main()
