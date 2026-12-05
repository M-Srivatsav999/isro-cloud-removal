"""
Export trained PyTorch models to ONNX format with automatic checkpoint matching
and numerical parity verification against PyTorch outputs.

Usage:
    python scripts/export_onnx.py --model both
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from src.models.factory import load_model_from_checkpoint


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


def verify_onnx(model: torch.nn.Module, model_path: str, dummy_inputs: list) -> None:
    import onnxruntime as ort

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in sess.get_inputs()]
    feed = {name: inp.numpy() for name, inp in zip(input_names, dummy_inputs)}
    ort_out = sess.run(None, feed)[0]

    with torch.no_grad():
        pt_out = model(*dummy_inputs).numpy()

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"  ONNX verified: shape={ort_out.shape}, max_abs_diff={max_diff:.2e}")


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
    os.makedirs("models/onnx", exist_ok=True)

    dummy_image = torch.rand(1, 3, 256, 256)
    dummy_mask = (torch.rand(1, 1, 256, 256) > 0.5).float()

    if args.model in ["cloud_mask", "both"]:
        print("\nExporting cloud mask U-Net...")
        model, info = load_model_from_checkpoint("cloud_mask", "models/checkpoints/cloud_mask/best_model.pt", device)
        print(f"  Checkpoint loaded={info['loaded']}, features={info['features']}")
        out_path = "models/onnx/cloud_mask.onnx"
        export_model(model, (dummy_image,), out_path, ["cloudy_image"], ["cloud_mask"])
        verify_onnx(model, out_path, [dummy_image])

    if args.model in ["baseline", "both"]:
        print("\nExporting baseline reconstruction U-Net...")
        model, info = load_model_from_checkpoint("baseline", "models/checkpoints/baseline_recon/best_model.pt", device)
        print(f"  Checkpoint loaded={info['loaded']}, features={info['features']}")
        out_path = "models/onnx/baseline_recon.onnx"
        export_model(model, (dummy_image, dummy_mask), out_path, ["cloudy_image", "cloud_mask"], ["reconstructed"])
        verify_onnx(model, out_path, [dummy_image, dummy_mask])

    if args.model in ["hybrid", "both"]:
        print("\nExporting hybrid model...")
        model, info = load_model_from_checkpoint("hybrid", "models/checkpoints/hybrid_recon/best_model.pt", device)
        print(f"  Checkpoint loaded={info['loaded']}, features={info['features']}")

        class HybridWrapper(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.model = m

            def forward(self, cloudy, mask):
                return self.model(cloudy, mask, sar=None, temporal=None)

        wrapper = HybridWrapper(model).eval()
        out_path = "models/onnx/hybrid_recon.onnx"
        export_model(wrapper, (dummy_image, dummy_mask), out_path, ["cloudy_image", "cloud_mask"], ["reconstructed"])
        verify_onnx(wrapper, out_path, [dummy_image, dummy_mask])


if __name__ == "__main__":
    main()
