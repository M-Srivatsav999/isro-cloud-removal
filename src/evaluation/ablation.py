"""
Ablation study runner.
Compares baseline vs hybrid model performance.
Generates comparison table and plots.
"""

import os
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, List
from src.evaluation.evaluator import ModelEvaluator


def run_ablation(
    models: Dict[str, torch.nn.Module],
    test_h5: str,
    output_dir: str,
    device: str = "cpu"
) -> Dict[str, Dict[str, float]]:
    """
    Run evaluation for multiple models and compare.

    models: dict of {model_name: model_instance}
    Returns: dict of {model_name: metrics_dict}
    """
    os.makedirs(output_dir, exist_ok=True)
    all_results = {}

    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Evaluating: {name}")
        print(f"{'='*50}")

        evaluator = ModelEvaluator(
            model=model,
            test_h5=test_h5,
            output_dir=output_dir,
            device=device,
            model_name=name
        )
        results = evaluator.run(batch_size=4)
        all_results[name] = results

    # Save combined results
    combined_path = os.path.join(output_dir, "ablation_results.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print comparison table
    _print_comparison_table(all_results)

    # Plot comparison
    _plot_comparison(all_results, output_dir)

    return all_results


def _print_comparison_table(results: Dict[str, Dict[str, float]]) -> None:
    """Print a formatted comparison table."""
    metrics = ["psnr", "ssim", "rmse", "mae", "sam"]
    model_names = list(results.keys())

    print("\n" + "=" * 70)
    print("ABLATION STUDY — MODEL COMPARISON")
    print("=" * 70)

    # Header
    header = f"{'Metric':10s}"
    for name in model_names:
        header += f"  {name:>15s}"
    print(header)
    print("-" * 70)

    # Rows
    for metric in metrics:
        row = f"{metric.upper():10s}"
        vals = []
        for name in model_names:
            val = results[name].get(metric, -1)
            vals.append(val)
            row += f"  {val:>15.4f}"

        # Mark best value
        if metric in ["psnr", "ssim"]:
            best_idx = int(np.argmax(vals))
        else:
            best_idx = int(np.argmin(vals))

        row += f"  <- best: {model_names[best_idx]}"
        print(row)

    print("=" * 70)


def _plot_comparison(
    results: Dict[str, Dict[str, float]],
    output_dir: str
) -> None:
    """Grouped bar chart comparing all models."""
    metrics = ["psnr", "ssim", "rmse", "mae", "sam"]
    model_names = list(results.keys())
    n_metrics = len(metrics)
    n_models = len(model_names)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#FF9800"][:n_models]

    for ax, metric in zip(axes, metrics):
        vals = [results[name].get(metric, 0) for name in model_names]
        stds = [results[name].get(f"{metric}_std", 0) for name in model_names]

        x = np.arange(n_models)
        bars = ax.bar(x, vals, yerr=stds, color=colors,
                      alpha=0.85, capsize=5, width=0.5)

        ax.set_title(metric.upper(), fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha="right", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8
            )

    plt.suptitle(
        "Ablation Study — Model Comparison",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "plots", "ablation_comparison.png")
    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nAblation comparison plot saved to {plot_path}")