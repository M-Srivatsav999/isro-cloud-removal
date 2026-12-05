import numpy as np
import torch

from src.models.cloud_mask.spectral import SpectralCloudDetector, HybridCloudDetector
from src.models.cloud_mask.unet import CloudMaskUNet
from src.models.factory import (
    build_model,
    infer_unet_features,
    load_model_from_checkpoint,
    tiled_cloud_mask,
    tiled_reconstruct,
)
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.reconstruction.discriminator import PatchGANDiscriminator, LSGANLoss
from src.models.reconstruction.hybrid import HybridCloudRemovalModel
from src.models.onnx_runner import ONNXModelRunner, find_onnx_path
from src.models.reconstruction.refinement import (
    FullReconstructionPipeline,
    SpectralNormalization,
    SpectralRefinementHead,
)


def test_cloud_mask_and_baseline_forward():
    cloudy = torch.rand(2, 3, 128, 128)
    mask_net = CloudMaskUNet(features=[16, 32, 64, 128])
    prob = mask_net(cloudy)
    assert prob.shape == (2, 1, 128, 128)
    assert 0.0 <= float(prob.min()) and float(prob.max()) <= 1.0

    mask = (prob > 0.5).float()
    base = BaselineReconstructionUNet(features=[16, 32, 64, 128])
    out = base(cloudy, mask)
    assert out.shape == (2, 3, 128, 128)
    # Clear pixels must remain identical to input
    clear_idx = mask == 0
    assert torch.allclose(out.expand_as(out)[clear_idx.expand_as(out)], cloudy[clear_idx.expand_as(out)])


def test_hybrid_optical_only_and_multimodal():
    cloudy = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128)
    mask[:, :, 32:64, 32:64] = 1.0
    sar = torch.rand(2, 2, 128, 128)
    temporal = torch.rand(2, 3, 128, 128)

    hybrid = HybridCloudRemovalModel(features=[16, 32, 64, 128], embed_dim=64, num_heads=4)
    out_opt = hybrid(cloudy, mask)
    out_full = hybrid(cloudy, mask, sar=sar, temporal=temporal)
    assert out_opt.shape == (2, 3, 128, 128)
    assert out_full.shape == (2, 3, 128, 128)
    assert not torch.isnan(out_full).any()


def test_masked_spectral_normalization_ignores_cloud_zeros():
    norm = SpectralNormalization(channels=3, blend=1.0)
    clear_ref = torch.full((1, 3, 64, 64), 0.8)
    mask = torch.zeros((1, 1, 64, 64))
    mask[:, :, :32, :] = 1.0  # 50% cloud
    # Zero out cloud area in reference just like FullReconstructionPipeline used to do
    masked_ref = clear_ref * (1.0 - mask)

    x = torch.full((1, 3, 64, 64), 0.4)
    out = norm(x, reference=masked_ref, mask=mask)
    # Mean of clear pixels in masked_ref is 0.8 (NOT 0.4!); matched output should match 0.8
    assert torch.allclose(out, torch.full_like(out, 0.8), atol=1e-2)


def test_refinement_and_full_pipeline():
    mask_net = CloudMaskUNet(features=[16, 32, 64, 128])
    hybrid = HybridCloudRemovalModel(features=[16, 32, 64, 128], embed_dim=64, num_heads=4)
    refine = SpectralRefinementHead(channels=3, hidden_channels=16)
    pipe = FullReconstructionPipeline(mask_net, hybrid, refine)

    cloudy = torch.rand(1, 3, 128, 128)
    recon, refined, mask = pipe(cloudy)
    assert recon.shape == refined.shape == (1, 3, 128, 128)
    assert mask.shape == (1, 1, 128, 128)
    assert refine.count_parameters() > 5000


def test_spectral_cloud_detector_and_hybrid_detector():
    img = np.full((3, 64, 64), 0.1, dtype=np.float32)
    img[:, 10:30, 10:30] = 0.92  # bright cloud
    img[:, 40:55, 40:55] = 0.04  # shadow

    det = SpectralCloudDetector()
    cmask, smask = det.detect_with_shadows(img)
    assert cmask[15:25, 15:25].mean() > 0.8
    assert smask[43:52, 43:52].mean() > 0.5

    unet = CloudMaskUNet(features=[16, 32, 64, 128])
    hdet = HybridCloudDetector(unet)
    combined = hdet.detect(img)
    assert combined.shape == (64, 64)


def test_factory_auto_infers_features_and_tiled_inference(tmp_path):
    for feats in ([32, 64, 128, 256], [16, 32, 64, 128]):
        m = build_model("baseline", features=feats)
        ckpt_path = tmp_path / f"ckpt_{feats[0]}.pt"
        torch.save({"epoch": 3, "model_state": m.state_dict(), "metrics": {"val_psnr": 25.0}}, ckpt_path)
        assert infer_unet_features(m.state_dict(), is_hybrid=False) == feats
        loaded, info = load_model_from_checkpoint("baseline", str(ckpt_path))
        assert info["loaded"] is True
        assert info["features"] == feats
        assert info["epoch"] == 3

    # Tiled inference on arbitrary non-square dimensions
    mask_net = build_model("cloud_mask", features=[16, 32, 64, 128])
    base_net = build_model("baseline", features=[16, 32, 64, 128])
    img = np.random.rand(3, 300, 350).astype(np.float32)
    prob = tiled_cloud_mask(mask_net, img, patch_size=256, overlap=32)
    assert prob.shape == (300, 350)
    mask = (prob > 0.5).astype(np.float32)
    recon = tiled_reconstruct(base_net, img, mask, patch_size=256, overlap=32)
    assert recon.shape == (3, 300, 350)
    assert 0.0 <= recon.min() and recon.max() <= 1.0


def test_patchgan_discriminator_and_onnx_runner_guard():
    disc = PatchGANDiscriminator(in_channels=4, base_features=16)
    lsgan = LSGANLoss()
    real = torch.rand(2, 3, 64, 64)
    fake = torch.rand(2, 3, 64, 64)
    mask = torch.ones(2, 1, 64, 64)
    d_real = disc(real, mask)
    d_fake = disc(fake, mask)
    assert torch.isfinite(lsgan.discriminator_loss(d_real, d_fake))
    assert torch.isfinite(lsgan.generator_loss(d_fake))

    assert find_onnx_path("nonexistent") is None
    try:
        ONNXModelRunner("nonexistent.onnx")
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass
