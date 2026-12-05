# Technical Project Report: Generative AI-Based Cloud Detection & Reconstruction for ISRO LISS-IV Imagery

**Author:** M. Srivatsav  
**Repository:** [github.com/M-Srivatsav999/isro-cloud-removal](https://github.com/M-Srivatsav999/isro-cloud-removal)  
**Target Sensor:** ISRO Resourcesat-2 / 2A LISS-IV (5.8 m GSD, Green 0.52–0.59 µm, Red 0.62–0.68 µm, NIR 0.77–0.86 µm, 10-bit)

---

## 1. Executive Summary

Optical Earth Observation over the Indian subcontinent suffers heavy monsoon cloud contamination, reducing usable scene availability for crop monitoring, flood mapping, and urban change detection. This project implements an end-to-end geospatial deep learning pipeline that:

1. Detects clouds and cloud shadows using a `CloudMaskUNet` blended (`70/30`) with physical spectral rules (brightness, NDVI, achromaticity, NIR thresholds).
2. Reconstructs obscured surface reflectance using either a mask-conditioned `BaselineReconstructionUNet` or a multi-scale `HybridCloudRemovalModel` (ASPP + 2D Multi-Head Self-Attention + optional Sentinel-1 SAR Cross-Attention + Temporal Difference Fusion + CBAM decoder), optionally paired with a `PatchGANDiscriminator` (LSGAN) and `SpectralRefinementHead`.
3. Preserves geospatial coordinate reference systems (`CRS`) and affine transforms during large-scene inference via overlapping **2D raised-cosine (Hann) feathered tiling**.
4. Quantifies reconstruction fidelity using PSNR, SSIM, SAM (degrees), RMSE, MAE, LPIPS, NDVI MAE, cloud-region-only metrics, and Fréchet Inception Distance (FID), alongside MC Dropout uncertainty and GradCAM explainability.

---

## 2. System Architecture & Engineering Decisions

### 2.1 Data & Physics Simulation (`src/data/`)
- **Streaming HDF5 Pipeline (`IncrementalHDF5Writer`)**: Early Colab builds accumulated patches in Python lists before calling `np.stack`, spiking RAM (>6 GB) and killing free-tier Colab kernels. Replacing this with a resizable chunked HDF5 writer (`flush_every=100`) keeps memory bounded under ~300 MB.
- **Scene-Grouped Splitting**: `split_dataset` splits by `scene_id` whenever multiple scenes exist so overlapping `256×256` tiles (`overlap=32`) never leak between `train`, `val`, and `test`.
- **Sentinel-2 & SEN12MS-CR Alignment (`sentinel2_loader.py`)**: Extracts bands `B03` (Green), `B04` (Red), and `B08` (NIR) from Sentinel-2 to match LISS-IV spectral coverage, normalizes Sentinel-1 `VV/VH` backscatter from dB `[-25, 0]` to `[0, 1]`, and derives binary cloud masks from paired cloudy/clear acquisitions.

### 2.2 Reconstruction & Refinement (`src/models/`)
- **Baseline U-Net**: Concatenates `(cloudy, mask)` (`4` input channels) and composites predictions with clear pixels (`cloudy * (1 - mask) + pred * mask`), guaranteeing zero distortion outside detected cloud masks.
- **Hybrid Model**: Adds an Atrous Spatial Pyramid Pooling (`ASPP`) module and `SelfAttentionBottleneck` at the bottleneck so occluded regions attend globally to clear surrounding terrain even when SAR/temporal inputs are unavailable (`sar=None, temporal=None`), while retaining `CrossAttentionFusion` and `TemporalFusionBlock` for multi-modal fusion.
- **Masked Spectral Refinement**: Computes clear-pixel reference moments (`mean`, `std`) exclusively over `1 - mask` pixels—fixing the bias where zero-masked cloud pixels depressed scene brightness—and applies multi-scale dilated `BoundaryRefinement`.
- **Auto-Shape Factory (`factory.py`)**: Inspects checkpoint state dicts directly so `[32, 64, 128, 256]` local smoke weights and `[64, 128, 256, 512]` GPU checkpoints load seamlessly across FastAPI, Streamlit, evaluation, and ONNX export.

### 2.3 Loss Formulation (`src/models/losses.py`)
- **NaN-Safe SAM Loss**: Training directly with `acos(cos_θ)` produces infinite gradients (`-1 / sqrt(1 - x²)`) as predictions approach target spectra. Replacing backprop with `1 - cos_θ` while logging exact degree angles stabilizes optimization completely.
- **Composite Objective**: Combines cloud-masked + boundary-ring `L1`, `SSIMLoss`, `SAMLoss`, Sobel `EdgeGradientLoss`, and optional `PatchGANDiscriminator` LSGAN loss.

---

## 3. Experimental Status (Verified vs. Pending)

| Experiment | Dataset | Hardware | Status | Verified Result |
|---|---|---|---|---|
| Cloud Mask U-Net (`[64..512]`) | Synthetic LISS-IV | Colab T4 | Complete | Val IoU **0.9988**, Val Loss **0.016–0.019** |
| Baseline U-Net (`[64..512]`) | Synthetic LISS-IV | Colab T4 | Complete | Best Val PSNR **27.84 dB** (epoch 46) |
| EuroSAT Real-Imagery Baseline | EuroSAT (5,000 samples) | Colab T4 | Ready in `colab_training.ipynb` | `[Insert after Colab run]` |
| Hybrid Model & Ablation | EuroSAT / SEN12MS-CR | Colab T4 | Ready in `colab_training.ipynb` | `[Insert after Colab run]` |

---

## 4. Operational Deployment & Testing
- **FastAPI (`api/`)**: `/health`, `/inference/remove-clouds` (PNG/JPG/GeoTIFF + optional ground-truth reference + optional ONNX Runtime execution), `/inference/download/{filename}` (PNG & CRS-preserved GeoTIFF).
- **Streamlit (`app/streamlit_app.py`)**: Displays explicit checkpoint load status, side-by-side Baseline vs Hybrid comparisons, NDVI vegetation checks, MC Dropout uncertainty maps, GradCAM overlays, and honest reference-free diagnostics when ground truth is absent.
- **Automated Verification (`tests/`)**: Pytest suite covering models, losses, streaming HDF5 & scene splitting, geospatial tiling/NDVI, evaluation/XAI, FastAPI routes, and training/resume loops.
