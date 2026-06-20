"""
Evaluate trained models and run ablation study.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --model baseline
    python scripts/evaluate.py --ablation
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.reconstruction.hybrid import HybridCloudRemovalModel
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.ablation import run_ablation


def load_model(model_type: str, checkpoint_path: str, device: str):
    """Load model from checkpoint."""
    if model_type == "baseline":
        model = BaselineReconstructionUNet(
            in_channels=3,
            out_channels=3,
            features=[32, 64, 128, 256],
            dropout=0.0
        )
    else:
        model = HybridCloudRemovalModel(
            optical_channels=3,
            sar_channels=2,
            temporal_channels=3,
            features=[32, 64, 128, 256],
            embed_dim=128,
            num_heads=4,
            dropout=0.0
        )

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        epoch = checkpoint.get("epoch", "?")
        print(f"Loaded {model_type} checkpoint from epoch {epoch}")
    else:
        print(f"No checkpoint found at {checkpoint_path}")
        print("Using untrained model for demo purposes.")

    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="baseline",
        choices=["baseline", "hybrid", "both"]
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run ablation study comparing all models"
    )
    parser.add_argument(
        "--test_h5",
        type=str,
        default="data/processed/splits/test.h5"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/outputs/evaluation"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("Cloud Removal — Evaluation")
    print("=" * 60)
    print(f"Device     : {device}")
    print(f"Test data  : {args.test_h5}")
    print(f"Output dir : {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.ablation or args.model == "both":
        # Load both models for ablation
        baseline = load_model(
            "baseline",
            "models/checkpoints/baseline_recon/best_model.pt",
            device
        )
        hybrid = load_model(
            "hybrid",
            "models/checkpoints/hybrid_recon/best_model.pt",
            device
        )
        models = {
            "baseline_unet": baseline,
            "hybrid": hybrid
        }
        run_ablation(
            models=models,
            test_h5=args.test_h5,
            output_dir=args.output_dir,
            device=device
        )

    else:
        # Evaluate single model
        checkpoint_map = {
            "baseline": "models/checkpoints/baseline_recon/best_model.pt",
            "hybrid":   "models/checkpoints/hybrid_recon/best_model.pt"
        }
        model = load_model(args.model, checkpoint_map[args.model], device)

        evaluator = ModelEvaluator(
            model=model,
            test_h5=args.test_h5,
            output_dir=args.output_dir,
            device=device,
            model_name=args.model
        )
        evaluator.run(batch_size=4)

    print("\n" + "=" * 60)
    print("Evaluation complete.")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()