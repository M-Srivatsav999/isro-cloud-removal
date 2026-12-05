"""
Generate explainability visualizations (Feature maps, MC Dropout uncertainty, GradCAM).

Usage:
    python scripts/explain.py --model baseline --n_samples 2 --mc_passes 5
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import torch
from src.explainability.attention_viz import EncoderAttentionVisualizer
from src.explainability.gradcam import GradCAM, get_target_layer
from src.explainability.uncertainty import MCDropoutUncertainty
from src.models.factory import load_model_from_checkpoint


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "hybrid"])
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--n_samples", type=int, default=2)
    parser.add_argument("--mc_passes", type=int, default=10)
    parser.add_argument("--test_h5", type=str, default="data/processed/splits/test.h5")
    parser.add_argument("--output_dir", type=str, default="data/outputs/explainability")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_path = args.ckpt or (
        "models/checkpoints/baseline_recon/best_model.pt"
        if args.model == "baseline"
        else "models/checkpoints/hybrid_recon/best_model.pt"
    )
    model, info = load_model_from_checkpoint(args.model, ckpt_path, device=device, dropout=0.2)
    print(f"Explainability [{args.model}]: loaded={info['loaded']} features={info['features']}")

    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)

    with h5py.File(args.test_h5, "r") as f:
        n = min(args.n_samples, f["cloudy"].shape[0])
        cloudys = f["cloudy"][:n]
        clears = f["clear"][:n]
        masks = f["mask"][:n]

    for i in range(n):
        print(f"\n--- Sample {i+1}/{n} ---")
        cloudy, clear, mask = cloudys[i], clears[i], masks[i]
        cloudy_t = torch.from_numpy(cloudy).unsqueeze(0).float()
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()

        model.eval()
        with torch.no_grad():
            if hasattr(model, "optical_encoder"):
                pred_t = model(cloudy_t.to(device), mask_t.to(device), sar=None, temporal=None)
            else:
                pred_t = model(cloudy_t.to(device), mask_t.to(device))
        pred = pred_t.squeeze(0).cpu().numpy()

        attn_viz = EncoderAttentionVisualizer(model, device)
        attn_viz.visualize(
            cloudy=cloudy, mask=mask, pred=pred, clear=clear,
            output_path=os.path.join(args.output_dir, "plots", f"sample_{i+1}_attention.png")
        )

        mc = MCDropoutUncertainty(model, n_passes=args.mc_passes, device=device)
        mean_pred, uncertainty, _ = mc.predict(cloudy_t, mask_t)
        confidence = mc.compute_confidence_score(uncertainty, mask)
        print(f"  Confidence: {confidence['confidence_score']:.3f} | Cloud unc: {confidence['cloud_region_uncertainty']:.4f}")
        mc.visualize(
            cloudy=cloudy, mask=mask, mean_pred=mean_pred, uncertainty=uncertainty, clear=clear,
            output_path=os.path.join(args.output_dir, "plots", f"sample_{i+1}_uncertainty.png")
        )

        target_layer = get_target_layer(model)
        gradcam = GradCAM(model, target_layer, device)
        cam = gradcam.compute(cloudy_t, mask_t, target_mask=mask_t)
        gradcam.visualize(
            cloudy=cloudy, mask=mask, cam=cam, pred=pred, clear=clear,
            output_path=os.path.join(args.output_dir, "plots", f"sample_{i+1}_gradcam.png")
        )
        gradcam.remove_hooks()

    print(f"\nExplainability plots saved to: {args.output_dir}/plots/")


if __name__ == "__main__":
    main()
