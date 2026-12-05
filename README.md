<div align="center">

# 🛰️ ISRO LISS-IV Cloud Removal System

### Generative AI-Based Cloud Detection, Multi-Scale Reconstruction & Geospatial Preservation

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36+-orange.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**End-to-end deep learning pipeline for cloud detection and surface reconstruction on ISRO Resourcesat-2/2A LISS-IV multispectral imagery (5.8 m resolution, Green / Red / NIR, 10-bit).**

[Architecture](#architecture) • [Honest Benchmark Status](#honest-benchmark-status) • [Quickstart](#quickstart) • [Colab Training](#training-on-google-colab) • [API](#api)

</div>

---

## 🎯 Problem & Motivation

Optical Earth Observation sensors cannot see through monsoon cloud cover, rendering large portions of satellite acquisitions over India unusable for agriculture, disaster response, and land-cover mapping. This project builds a complete, reproducible pipeline to:

1. **Detect clouds & shadows** using a `CloudMaskUNet` blended (70/30) with remote-sensing spectral rules (brightness, NDVI, achromaticity, NIR thresholds).
2. **Reconstruct obscured terrain** using mask-conditioned encoder-decoder networks (`BaselineReconstructionUNet` and `HybridCloudRemovalModel` with ASPP + 2D Self-Attention + optional SAR/Temporal Cross-Attention).
3. **Refine cloud boundaries & spectra** with masked clear-pixel statistical matching (`SpectralRefinementHead`).
4. **Preserve geospatial metadata** (`CRS`, affine `transform`, GeoTIFF output) using overlapping **Hann-feathered tiled inference** for scenes of any resolution.
5. **Quantify & explain predictions** with PSNR, SSIM, SAM, LPIPS, RMSE, MAE, NDVI MAE, FID, MC Dropout uncertainty maps, GradCAM, and encoder feature maps.

---

## 🏗️ Architecture

```text
Cloudy Image (PNG / JPG / GeoTIFF)
        │
        ▼
┌──────────────────────────────────────┐
│ Cloud Detection                      │
│ CloudMaskUNet + Spectral Rule Blend  │
└──────────────────┬───────────────────┘
                   │ Binary Cloud Mask (H×W)
                   ▼
┌──────────────────────────────────────────────────────────┐
│ Reconstruction (Tiled Hann-Feathered Inference)          │
│                                                          │
│  Option A: BaselineReconstructionUNet                    │
│  Option B: HybridCloudRemovalModel                       │
│     • Optical Encoder (cloudy + mask)                    │
│     • ASPP Multi-Scale Context + Self-Attention          │
│     • Optional SAR Cross-Attention (VV/VH)               │
│     • Optional Temporal Difference Fusion                │
│     • CBAM-Attention Decoder + Clear-Pixel Composite     │
└──────────────────┬───────────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│ Optional SpectralRefinementHead      │
│ • Multi-scale dilated boundary fix   │
│ • Masked clear-region color matching │
└──────────────────┬───────────────────┘
                   │
                   ▼
   Cloud-Free GeoTIFF (CRS preserved) / PNG + Uncertainty + GradCAM
```

---

## 📊 Honest Benchmark Status

All results below strictly separate **measured experiments** from **untrained / in-progress** models:

| Component / Experiment | Dataset | Status | Measured Result |
|---|---|---|---|
| **Cloud Mask U-Net** (`[64, 128, 256, 512]`, Colab T4) | Synthetic LISS-IV patches | Trained | Val IoU **0.9988**, Val Loss **~0.016–0.019** |
| **Baseline U-Net** (`[64, 128, 256, 512]`, Colab T4) | Synthetic LISS-IV patches | Trained | Best Val PSNR **27.84 dB** (epoch 46, val loss 0.1455) |
| **Baseline U-Net** (2-epoch local CPU smoke check) | Tiny synthetic split | Smoke test | Val PSNR ~10.52 dB (pipeline verification only) |
| **EuroSAT Real-Imagery Baseline** | EuroSAT (Sentinel-2 RGB) | Ready to run | Streaming OOM-safe builder ready in `notebooks/colab_training.ipynb` |
| **Hybrid Model** (ASPP + Self-Attn + Cross-Attn) | EuroSAT / Multi-modal | Architecture & tests ready | **Not yet trained to convergence** — no benchmark numbers claimed yet |

> **Current scientific limitation:** The existing synthetic-trained weights learned on procedurally generated clear terrain, so generalization on real satellite photos requires training on real imagery (EuroSAT / Sentinel-2 B03-B04-B08 / SEN12MS-CR / NRSC Bhoonidhi LISS-IV) via the updated Colab pipeline.

---

## ✨ Key Engineering Features

- **Streaming, OOM-Safe HDF5 Pipeline (`src/data/preprocessing.py`)**: `IncrementalHDF5Writer` flushes every 100 patches to resizable chunked HDF5 datasets and splits at the scene level so overlapping tiles never leak across `train/val/test`.
- **Physically Grounded Cloud Simulation (`src/data/synthetic_clouds.py`)**: Multi-octave Perlin-like clouds, Beer-Lambert thin cirrus halos, sun-azimuth shadows, and optional synthetic SAR/temporal pairs for multi-modal testing.
- **Real Satellite Ingestion (`src/data/sentinel2_loader.py`, `scripts/prepare_sen12ms_cr.py`)**: Extracts LISS-IV-aligned Sentinel-2 `B03/B04/B08` (Green/Red/NIR) + Sentinel-1 `VV/VH` SAR pairs from SEN12MS-CR and supports 10-bit Bhoonidhi LISS-IV scenes.
- **Numerically Stable Spectral, Edge & Adversarial Losses (`src/models/losses.py`, `src/models/reconstruction/discriminator.py`)**: Differentiable `1 - cos(θ)` SAM loss (eliminating `acos` gradient NaNs), Sobel `EdgeGradientLoss`, boundary-ring `MaskedL1Loss`, SSIM, AMP-safe `BCEDiceLoss`, and optional mask-conditioned `PatchGANDiscriminator` (LSGAN).
- **Automatic Checkpoint Shape Matching & ONNX Acceleration (`src/models/factory.py`, `src/models/onnx_runner.py`)**: `load_model_from_checkpoint` infers `[32, 64, 128, 256]` vs `[64, 128, 256, 512]` directly from checkpoint tensors—eliminating shape mismatch errors across API, Streamlit, CLI evaluation, and ONNX export—with optional CPU `ONNXModelRunner` acceleration in FastAPI.
- **Seamless Large-Scene Inference (`src/utils/geospatial.py`)**: Edge-covering tiling + 2D raised-cosine (Hann) feathering prevents grid seam artifacts and preserves GeoTIFF `CRS` and affine `transform`.
- **Honest Diagnostics in UI & API (`app/streamlit_app.py`, `api/`)**: Quality metrics (PSNR, SSIM, SAM, RMSE, MAE, NDVI MAE) are computed only when a clear ground-truth reference is provided; real uploads show reference-free diagnostics and NDVI vegetation maps instead of misleading metrics against cloudy inputs.

---

## 🚀 Quickstart (Local CPU)

```bash
# 1. Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic dataset & run smoke training
python scripts/prepare_data.py
python scripts/train_cloud_mask.py --epochs 2 --batch_size 4
python scripts/train_reconstruction.py --model baseline --epochs 2 --batch_size 4

# 4. Evaluate, explain, export ONNX, and test
python scripts/evaluate.py --model baseline
python scripts/explain.py --model baseline --n_samples 2 --mc_passes 5
python scripts/export_onnx.py --model both
pytest tests -v

# 5. Launch Streamlit UI or FastAPI server
streamlit run app/streamlit_app.py
python api/main.py   # Swagger docs at http://localhost:8000/docs
```

---

## ☁️ Training on Google Colab (Free T4 GPU)

Open [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M-Srivatsav999/isro-cloud-removal/blob/main/notebooks/colab_training.ipynb)

Or build the EuroSAT streaming dataset via CLI:

```bash
python scripts/build_eurosat_dataset.py --max_samples 5000 --flush_every 100
```

The notebook mounts Google Drive, writes `/content/real_dataset.h5` incrementally (preventing Colab RAM crashes), copies it to Drive, performs leak-free splitting, trains `CloudMaskUNet`, `BaselineReconstructionUNet`, and `HybridCloudRemovalModel` with AMP + resume, and runs `run_ablation` on the held-out test set.

---

## 🌐 REST API

```bash
# Remove clouds from a GeoTIFF and preserve CRS/transform in output .tif
curl -X POST http://localhost:8000/inference/remove-clouds \
  -F "file=@cloudy_liss4.tif" \
  -F "model_type=baseline" \
  -F "mask_threshold=0.5"

# Download PNG or georeferenced GeoTIFF
curl http://localhost:8000/inference/download/<output_filename> -o result.png
curl http://localhost:8000/inference/download/<geotiff_filename> -o result.tif
```

---

## 🐳 Docker

```bash
docker compose -f docker/docker-compose.yml up --build
# FastAPI   -> http://localhost:8000/docs
# Streamlit -> http://localhost:8501
```

---

## 📁 Repository Layout

```text
isro-cloud-removal/
├── .github/workflows/    # Automated CI (py_compile, notebook validation, pytest)
├── api/                  # FastAPI backend (health, tiled GeoTIFF inference, schemas)
├── app/                  # Streamlit interactive Mission Control app
├── configs/              # YAML configurations (data.yaml, baseline.yaml, hybrid.yaml)
├── docker/               # Dockerfile + docker-compose.yml
├── docs/                 # Project report, IEEE paper draft, 3-min video script, cover letters
├── notebooks/            # Idempotent, RAM-safe Colab training & ablation notebook
├── scripts/              # CLI scripts (prepare_data, prepare_sen12ms_cr, build_eurosat_dataset, train, evaluate, explain, export_onnx)
├── src/
│   ├── data/             # CloudSimulator, IncrementalHDF5Writer, SEN12MS-CR/S2/LISS-IV loaders, Datasets
│   ├── evaluation/       # PSNR, SSIM, SAM, LPIPS, FID, NDVI MAE, ModelEvaluator, Ablation
│   ├── explainability/   # MC Dropout uncertainty, GradCAM, encoder feature maps
│   ├── models/           # CloudMaskUNet, Spectral detector, Baseline, Hybrid, PatchGAN, Refinement, ONNX runner, Factory
│   ├── training/         # Config loader, AMP CloudMaskTrainer & ReconstructionTrainer
│   └── utils/            # Geospatial I/O, UTM reprojection, Hann-blended tiling, NDVI/NDWI
└── tests/                # Pytest test suite (models, losses, data pipeline, evaluation/XAI, FastAPI, trainers)
```

---

## 📚 Portfolio & Research Documentation

- [Technical Project Report](docs/PROJECT_REPORT.md)
- [Research Paper Draft (IEEE/IGARSS format)](docs/RESEARCH_PAPER_DRAFT.md)
- [3-Minute Demo Video Script & Storyboard](docs/DEMO_VIDEO_SCRIPT.md)
- [ISRO Application Cover Letter](docs/COVER_LETTER_ISRO.md)
- [Skyroot Aerospace Application Cover Letter](docs/COVER_LETTER_SKYROOT.md)

---

## 👨‍💻 Author & License

**M. Srivatsav** — [@M-Srivatsav999](https://github.com/M-Srivatsav999)  
Licensed under the [MIT License](LICENSE).
