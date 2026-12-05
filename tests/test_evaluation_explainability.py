import numpy as np
import torch

from src.evaluation.ablation import run_ablation
from src.evaluation.metrics import CloudRemovalMetrics
from src.explainability.attention_viz import EncoderAttentionVisualizer
from src.explainability.gradcam import GradCAM, get_target_layer
from src.explainability.uncertainty import MCDropoutUncertainty
from src.models.factory import build_model
from src.data.preprocessing import IncrementalHDF5Writer


def test_metrics_bundle():
    metrics = CloudRemovalMetrics(device="cpu", use_lpips=False, use_fid=False)
    pred = np.random.rand(2, 3, 64, 64).astype(np.float32)
    target = np.clip(pred + 0.05, 0.0, 1.0)
    mask = np.zeros((2, 1, 64, 64), dtype=np.float32)
    mask[:, :, 16:48, 16:48] = 1.0

    res = metrics.compute_batch(pred, target, mask)
    for k in ("psnr", "ssim", "rmse", "mae", "sam", "ndvi_mae", "cloud_psnr", "cloud_ndvi_mae"):
        assert k in res
        assert np.isfinite(res[k])


def test_ablation_and_explainability(tmp_path):
    h5_path = str(tmp_path / "test.h5")
    with IncrementalHDF5Writer(h5_path, patch_size=64, flush_every=4) as w:
        for i in range(4):
            w.add(
                np.random.rand(3, 64, 64).astype(np.float32),
                np.random.rand(3, 64, 64).astype(np.float32),
                (np.random.rand(1, 64, 64) > 0.5).astype(np.float32),
                scene_id=i,
            )

    baseline = build_model("baseline", features=[16, 32, 64, 128], dropout=0.2)
    hybrid = build_model("hybrid", features=[16, 32, 64, 128], embed_dim=64, num_heads=4, dropout=0.1)

    results = run_ablation(
        models={"baseline": baseline, "hybrid": hybrid},
        test_h5=h5_path,
        output_dir=str(tmp_path / "eval"),
        device="cpu",
    )
    assert "baseline" in results and "hybrid" in results
    assert (tmp_path / "eval" / "ablation_results.json").exists()

    cloudy = torch.rand(1, 3, 64, 64)
    mask = torch.ones(1, 1, 64, 64)
    mc = MCDropoutUncertainty(baseline, n_passes=3, device="cpu")
    mean_pred, unc, _ = mc.predict(cloudy, mask)
    assert mean_pred.shape == (3, 64, 64)
    assert unc.shape == (64, 64)

    cam_calc = GradCAM(hybrid, get_target_layer(hybrid), device="cpu")
    cam = cam_calc.compute(cloudy, mask, target_mask=mask)
    cam_calc.remove_hooks()
    assert cam.shape == (64, 64)

    attn_viz = EncoderAttentionVisualizer(hybrid, device="cpu")
    fmaps = attn_viz.extract_feature_maps(cloudy, mask)
    assert "bottleneck" in fmaps
