"""
Generate explainability visualizations for a trained model.

Usage:
    python scripts/explain.py
    python scripts/explain.py --model baseline --n_samples 3
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import h5py

from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.reconstruction.hybrid import HybridCloudRemovalModel
from src.explainability.attention_viz import EncoderAttentionVisualizer
from src.explainability.uncertainty import MCDropoutUncertainty
from src.explainability.gradcam import GradCAM, get_target_layer


def load_model(model_type: str, checkpoint_path: str, device: str):
    if model_type == "baseline":
        model = BaselineReconstructionUNet(
            features=[32, 64, 128, 256], dropout=0.2
        )
    else:
        model = HybridCloudRemovalModel(
            features=[32, 64, 128, 256],
            embed_dim=128, num_heads=4, dropout=0.1
        )

    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    else:
        print("No checkpoint found — using untrained model for demo.")

    return model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="baseline",
                        choices=["baseline", "hybrid"])
    parser.add_argument("--n_samples", type=int, default=2)
    parser.add_argument("--mc_passes", type=int, default=10)
    parser.add_argument("--test_h5", type=str,
                        default="data/processed/splits/test.h5")
    parser.add_argument("--output_dir", type=str,
                        default="data/outputs/explainability")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("Cloud Removal — Explainability")
    print("=" * 60)

    checkpoint_map = {
        "baseline": "models/checkpoints/baseline_recon/best_model.pt",
        "hybrid":   "models/checkpoints/hybrid_recon/best_model.pt"
    }

    model = load_model(args.model, checkpoint_map[args.model], device)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)

    # Load test samples
    with h5py.File(args.test_h5, "r") as f:
        n = min(args.n_samples, f["cloudy"].shape[0])
        cloudys = f["cloudy"][:n]
        clears  = f["clear"][:n]
        masks   = f["mask"][:n]

    print(f"\nGenerating explainability for {n} samples...")

    for i in range(n):
        print(f"\n--- Sample {i+1}/{n} ---")

        cloudy = cloudys[i]   # (C, H, W)
        clear  = clears[i]
        mask   = masks[i]

        cloudy_t = torch.from_numpy(cloudy).unsqueeze(0).float()
        mask_t   = torch.from_numpy(mask).unsqueeze(0).float()

        # Get prediction
        model.eval()
        with torch.no_grad():
            if hasattr(model, "optical_encoder"):
                pred_t = model(
                    cloudy_t.to(device),
                    mask_t.to(device),
                    sar=None, temporal=None
                )
            else:
                pred_t = model(
                    cloudy_t.to(device),
                    mask_t.to(device)
                )
        pred = pred_t.squeeze(0).cpu().numpy()

        # ── 1. Attention / Feature Maps ──
        print("  Generating attention maps...")
        try:
            attn_viz = EncoderAttentionVisualizer(model, device)
            attn_viz.visualize(
                cloudy=cloudy,
                mask=mask,
                pred=pred,
                clear=clear,
                output_path=os.path.join(
                    args.output_dir, "plots",
                    f"sample_{i+1}_attention.png"
                )
            )
        except Exception as e:
            print(f"  Attention viz skipped: {e}")

        # ── 2. MC Dropout Uncertainty ──
        print("  Generating uncertainty maps...")
        try:
            mc = MCDropoutUncertainty(
                model, n_passes=args.mc_passes, device=device
            )
            mean_pred, uncertainty, _ = mc.predict(cloudy_t, mask_t)

            confidence = mc.compute_confidence_score(uncertainty, mask)
            print(f"  Confidence score: {confidence['confidence_score']:.3f}")
            print(f"  Cloud uncertainty: "
                  f"{confidence['cloud_region_uncertainty']:.4f}")

            mc.visualize(
                cloudy=cloudy,
                mask=mask,
                mean_pred=mean_pred,
                uncertainty=uncertainty,
                clear=clear,
                output_path=os.path.join(
                    args.output_dir, "plots",
                    f"sample_{i+1}_uncertainty.png"
                )
            )
        except Exception as e:
            print(f"  Uncertainty viz skipped: {e}")

        # ── 3. GradCAM ──
        print("  Generating GradCAM...")
        try:
            target_layer = get_target_layer(model)
            gradcam = GradCAM(model, target_layer, device)

            cam = gradcam.compute(
                cloudy_t, mask_t,
                target_mask=mask_t
            )
            gradcam.visualize(
                cloudy=cloudy,
                mask=mask,
                cam=cam,
                pred=pred,
                clear=clear,
                output_path=os.path.join(
                    args.output_dir, "plots",
                    f"sample_{i+1}_gradcam.png"
                )
            )
            gradcam.remove_hooks()
        except Exception as e:
            print(f"  GradCAM viz skipped: {e}")

    print("\n" + "=" * 60)
    print("Explainability complete.")
    print(f"All plots saved to: {args.output_dir}/plots/")
    print("=" * 60)


if __name__ == "__main__":
    main()