import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.losses import CombinedReconstructionLoss

model = BaselineReconstructionUNet(features=[16, 32, 64, 128])
criterion = CombinedReconstructionLoss()

cloudy = torch.randn(2, 3, 64, 64)
clear  = torch.randn(2, 3, 64, 64)
mask   = torch.zeros(2, 1, 64, 64)

pred = model(cloudy, mask)
print(f"pred.requires_grad: {pred.requires_grad}")
print(f"pred.grad_fn: {pred.grad_fn}")

losses = criterion(pred, clear, mask)
print(f"total loss: {losses['total']}")
print(f"total.requires_grad: {losses['total'].requires_grad}")
print(f"total.grad_fn: {losses['total'].grad_fn}")

losses["total"].backward()
print("Backward pass OK")