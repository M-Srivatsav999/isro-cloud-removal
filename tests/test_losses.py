import torch

from src.models.losses import (
    BCEDiceLoss,
    CombinedReconstructionLoss,
    EdgeGradientLoss,
    MaskedL1Loss,
    SAMLoss,
    SSIMLoss,
)
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet


def test_sam_loss_nan_free_on_identical_and_zero_inputs():
    sam = SAMLoss()
    # Identical tensors used to blow up acos() derivative -> NaN
    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    loss_same = sam(x, x.detach())
    assert torch.isfinite(loss_same)
    loss_same.backward()
    assert torch.isfinite(x.grad).all()

    # Zero tensors should also be finite
    zeros = torch.zeros(2, 3, 32, 32, requires_grad=True)
    loss_zero = sam(zeros, torch.ones_like(zeros))
    assert torch.isfinite(loss_zero)
    loss_zero.backward()
    assert torch.isfinite(zeros.grad).all()


def test_bce_dice_loss_and_edge_loss():
    bce_dice = BCEDiceLoss()
    pred = torch.rand(2, 1, 64, 64, requires_grad=True)
    target = (torch.rand(2, 1, 64, 64) > 0.5).float()
    loss = bce_dice(pred, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pred.grad).all()

    edge = EdgeGradientLoss()
    p = torch.rand(2, 3, 64, 64, requires_grad=True)
    t = torch.rand(2, 3, 64, 64)
    el = edge(p, t)
    assert torch.isfinite(el)
    el.backward()
    assert torch.isfinite(p.grad).all()


def test_combined_reconstruction_loss_backward():
    model = BaselineReconstructionUNet(features=[16, 32, 64, 128])
    criterion = CombinedReconstructionLoss()

    cloudy = torch.rand(2, 3, 64, 64)
    clear = torch.rand(2, 3, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:48, 16:48] = 1.0

    pred = model(cloudy, mask)
    losses = criterion(pred, clear, mask)
    for k in ("total", "l1", "ssim", "sam", "edge"):
        assert k in losses
        assert torch.isfinite(losses[k])

    losses["total"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
