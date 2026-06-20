import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import h5py
import numpy as np
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.losses import MaskedL1Loss, SSIMLoss, SAMLoss

model = BaselineReconstructionUNet(features=[32, 64, 128, 256])
model.eval()

# Load a real batch from HDF5
with h5py.File("data/processed/splits/train.h5", "r") as f:
    cloudy = torch.from_numpy(f["cloudy"][:4]).float()
    clear  = torch.from_numpy(f["clear"][:4]).float()
    mask   = torch.from_numpy(f["mask"][:4]).float()

print(f"cloudy: min={cloudy.min():.3f} max={cloudy.max():.3f}")
print(f"clear:  min={clear.min():.3f}  max={clear.max():.3f}")
print(f"mask:   min={mask.min():.3f}   max={mask.max():.3f}")

with torch.no_grad():
    pred = model(cloudy, mask)

print(f"pred:   min={pred.min():.3f}   max={pred.max():.3f}")
print(f"pred has nan: {torch.isnan(pred).any()}")

l1   = MaskedL1Loss()(pred, clear, mask)
ssim = SSIMLoss()(pred, clear)
sam  = SAMLoss()(pred, clear)

print(f"L1   loss: {l1.item()}")
print(f"SSIM loss: {ssim.item()}")
print(f"SAM  loss: {sam.item()}")