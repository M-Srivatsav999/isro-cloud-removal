"""
Evaluate trained models and run ablation study using checkpoint auto-detection.

Usage:
    python scripts/evaluate.py --model baseline
    python scripts/evaluate.py --model hybrid
    python scripts/evaluate.py --ablation
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.evaluation.ablation import run_ablation
from src.evaluation.evaluator import ModelEvaluator
from src.models.factory import load_model_from_checkpoint


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "hybrid", "both"])
    parser.add_argument("--ablation", action="store_true", help="Compare baseline vs hybrid")
    parser.add_argument("--baseline_ckpt", type=str, default="models/checkpoints/baseline_recon/best_model.pt")
    parser.add_argument("--hybrid_ckpt", type=str, default="models/checkpoints/hybrid_recon/best_model.pt")
    parser.add_argument("--test_h5", type=str, default="data/processed/splits/test.h5")
    parser.add_argument("--output_dir", type=str, default="data/outputs/evaluation")
    parser.add_argument("--fid", action="store_true", help="Compute FID (requires >=2 test samples)")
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
        baseline, b_info = load_model_from_checkpoint("baseline", args.baseline_ckpt, device=device)
        hybrid, h_info = load_model_from_checkpoint("hybrid", args.hybrid_ckpt, device=device)
        print(f"Baseline loaded={b_info['loaded']} (features={b_info['features']}, epoch={b_info['epoch']})")
        print(f"Hybrid   loaded={h_info['loaded']} (features={h_info['features']}, epoch={h_info['epoch']})")

        run_ablation(
            models={"baseline_unet": baseline, "hybrid": hybrid},
            test_h5=args.test_h5,
            output_dir=args.output_dir,
            device=device,
        )
    else:
        ckpt_path = args.baseline_ckpt if args.model == "baseline" else args.hybrid_ckpt
        model, info = load_model_from_checkpoint(args.model, ckpt_path, device=device)
        print(f"Loaded={info['loaded']} (features={info['features']}, epoch={info['epoch']})")

        evaluator = ModelEvaluator(
            model=model,
            test_h5=args.test_h5,
            output_dir=args.output_dir,
            device=device,
            model_name=args.model,
            use_fid=args.fid,
        )
        evaluator.run(batch_size=4)

    print(f"\nEvaluation complete. Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
