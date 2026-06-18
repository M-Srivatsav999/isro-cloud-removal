import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
from src.models.reconstruction.attention import CrossAttentionFusion, CBAM
from src.models.reconstruction.hybrid import HybridCloudRemovalModel
from src.models.reconstruction.refinement import SpectralRefinementHead

# Test baseline
b = BaselineReconstructionUNet()
cloudy = torch.randn(2, 3, 256, 256)
mask = torch.zeros(2, 1, 256, 256)
out = b(cloudy, mask)
print(f"Baseline output: {out.shape} params={b.count_parameters():,}")

# Test hybrid
h = HybridCloudRemovalModel()
out2 = h(cloudy, mask)
print(f"Hybrid output:   {out2.shape} params={h.count_parameters():,}")

# Test refinement
r = SpectralRefinementHead()
out3 = r(out2, mask)
print(f"Refined output:  {out3.shape} params={r.count_parameters():,}")

print("All reconstruction models OK")