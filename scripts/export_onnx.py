"""
Export trained PyTorch models to ONNX format.
ONNX enables fast CPU inference without PyTorch dependency.

Usage:
    python scripts/export_onnx.py --model baseline
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.onnx
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.reconstruction.hybrid import HybridCloudRemovalModel
from src.models.cloud_mask.unet import CloudMaskUNet


def export_model(
    model: torch.nn.Module,
    dummy_inputs: tuple,
    output_path: str,
    input_names: list,
    output_names: list
) -> None:
    model.eval()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    torch.onnx.export(
        model,
        dummy_inputs,
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes={
            name: {0: "batch", 2: "height", 3: "width"}
            for name in input_names + output_names
        },
        opset_version=17,
        export_params=True
    )
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Exported to {output_path} ({size_mb:.1f} MB)")


def verify_onnx(model_path: str, dummy_inputs: list) -> None:
    import onnxruntime as ort
    import numpy as np

    sess = ort.InferenceSession(model_path)
    input_names = [inp.name for inp in sess.get_inputs()]

    feed = {
        name: inp.numpy()
        for name, inp in zip(input_names, dummy_inputs)
    }
    outputs = sess.run(None, feed)
    print(f"  ONNX verified: output shape {outputs[0].shape}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="both",
        choices=["baseline", "hybrid", "cloud_mask", "both"]
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cpu"

    print("=" * 60)
    print("ONNX Export")
    print("=" * 60)

    os.makedirs("models/onnx", exist_ok=True)

    dummy_image = torch.randn(1, 3, 256, 256)
    dummy_mask  = torch.zeros(1, 1, 256, 256)

    # Export cloud mask model
    if args.model in ["cloud_mask", "both"]:
        print("\nExporting cloud mask U-Net...")
        ckpt_path = "models/checkpoints/cloud_mask/best_model.pt"
        model = CloudMaskUNet(features=[32, 64, 128, 256])

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
        else:
            print("  No checkpoint — exporting untrained model")

        export_model(
            model,
            dummy_inputs=(dummy_image,),
            output_path="models/onnx/cloud_mask.onnx",
            input_names=["cloudy_image"],
            output_names=["cloud_mask"]
        )
        verify_onnx("models/onnx/cloud_mask.onnx", [dummy_image])

    # Export baseline reconstruction model
    if args.model in ["baseline", "both"]:
        print("\nExporting baseline reconstruction U-Net...")
        ckpt_path = "models/checkpoints/baseline_recon/best_model.pt"
        model = BaselineReconstructionUNet(features=[32, 64, 128, 256])

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
        else:
            print("  No checkpoint — exporting untrained model")

        export_model(
            model,
            dummy_inputs=(dummy_image, dummy_mask),
            output_path="models/onnx/baseline_recon.onnx",
            input_names=["cloudy_image", "cloud_mask"],
            output_names=["reconstructed"]
        )
        verify_onnx(
            "models/onnx/baseline_recon.onnx",
            [dummy_image, dummy_mask]
        )

    # Export hybrid model
    if args.model in ["hybrid", "both"]:
        print("\nExporting hybrid model...")
        ckpt_path = "models/checkpoints/hybrid_recon/best_model.pt"
        model = HybridCloudRemovalModel(
            features=[32, 64, 128, 256],
            embed_dim=128, num_heads=4
        )

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
        else:
            print("  No checkpoint — exporting untrained model")

        # Hybrid needs optional SAR/temporal
        # Export optical-only mode for simplicity
        class HybridWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, cloudy, mask):
                return self.model(cloudy, mask, sar=None, temporal=None)

        wrapper = HybridWrapper(model)
        export_model(
            wrapper,
            dummy_inputs=(dummy_image, dummy_mask),
            output_path="models/onnx/hybrid_recon.onnx",
            input_names=["cloudy_image", "cloud_mask"],
            output_names=["reconstructed"]
        )
        verify_onnx(
            "models/onnx/hybrid_recon.onnx",
            [dummy_image, dummy_mask]
        )

    print("\n" + "=" * 60)
    print("ONNX export complete.")
    print("Files saved to: models/onnx/")
    print("=" * 60)


if __name__ == "__main__":
    main()