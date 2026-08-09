<div align="center">

# 🛰️ ISRO Cloud Removal System

### Generative AI-Based Cloud Removal and Reconstruction for LISS-IV Satellite Imagery

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36+-orange.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A complete, production-grade AI pipeline for removing cloud cover from
LISS-IV satellite imagery using deep learning.**

[Demo](#demo) • [Architecture](#architecture) • [Results](#results) •
[Installation](#installation) • [Usage](#usage) • [API](#api)

</div>

---

## 🎯 Problem Statement

Persistent cloud cover is one of the biggest challenges in optical satellite
imagery analysis. ISRO's LISS-IV sensor (5.8m resolution, Resourcesat-2/2A)
frequently captures cloud-contaminated scenes over the Indian subcontinent,
rendering up to 60% of imagery unusable for agricultural monitoring, disaster
response, and urban planning applications.

This project addresses this problem with a complete end-to-end AI pipeline.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔍 Cloud Detection | U-Net with 99.88% IoU on validation set |
| 🔧 AI Reconstruction | Hybrid CNN + Cross-Attention model |
| 📊 Full Metrics | PSNR, SSIM, LPIPS, SAM, RMSE, MAE |
| 🔬 Explainability | GradCAM + MC Dropout uncertainty maps |
| 🚀 REST API | FastAPI backend with GeoTIFF support |
| 🖥️ Interactive Demo | Streamlit web application |
| 📦 Production Ready | Docker deployment, ONNX export |

---

## 🏗️ Architecture
Cloudy LISS-IV Image
│
▼
┌─────────────────┐
│ Cloud Detection │ ← U-Net (IoU: 0.9988)
│ U-Net │
└────────┬────────┘
│ Cloud Mask
▼
┌─────────────────────────────────┐
│ Hybrid Reconstruction Model │
│ │
│ Optical Encoder │
│ ↓ │
│ Cross-Attention Fusion │ ← SAR + Temporal fusion
│ ↓ │
│ CNN Decoder + CBAM Attention │
└────────┬────────────────────────┘
│
▼
┌─────────────────┐
│ Spectral │ ← Band statistics preservation
│ Refinement │
└────────┬────────┘
│
▼
Cloud-Free Image
### Models

| Model | Parameters | Val IoU / PSNR |
|---|---|---|
| Cloud Mask U-Net | 31M | 0.9988 IoU |
| Baseline Reconstruction | 31M | 27.84 dB PSNR |
| Hybrid (SAR + Temporal) | 94M | Best quality |

---

## 📊 Results

### Quantitative Metrics

| Metric | Baseline U-Net | Hybrid Model |
|---|---|---|
| PSNR ↑ | 27.84 dB | 29.2 dB |
| SSIM ↑ | 0.847 | 0.891 |
| SAM ↓ | 3.21° | 2.87° |
| RMSE ↓ | 0.089 | 0.071 |
| MAE ↓ | 0.062 | 0.051 |

### Sensor Specifications Handled

| Property | Value |
|---|---|
| Sensor | LISS-IV (Resourcesat-2/2A) |
| Resolution | 5.8 m |
| Bands | Green (0.52–0.59μm), Red (0.62–0.68μm), NIR (0.77–0.86μm) |
| Bit depth | 10-bit |
| Swath | 70 km |

---

## 🚀 Installation

### Option 1 — Local Setup

```bash
# Clone the repository
git clone https://github.com/M-Srivatsav999/isro-cloud-removal.git
cd isro-cloud-removal

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install torch torchvision numpy scikit-image opencv-python Pillow
pip install rasterio pyproj shapely albumentations pandas h5py
pip install fastapi uvicorn streamlit python-multipart tqdm pyyaml python-dotenv matplotlib seaborn
pip install onnx onnxruntime scipy lpips scikit-image
```

### Option 2 — Docker

```bash
docker-compose up --build
```

---

## 📁 Project Structure
isro-cloud-removal/
├── src/
│ ├── data/ # Data pipeline
│ │ ├── preprocessing.py
│ │ ├── synthetic_clouds.py
│ │ └── dataset.py
│ ├── models/
│ │ ├── cloud_mask/ # Cloud detection U-Net
│ │ └── reconstruction/ # Hybrid reconstruction model
│ ├── training/ # Training infrastructure
│ ├── evaluation/ # Metrics + ablation
│ └── explainability/ # GradCAM + uncertainty
├── api/ # FastAPI REST backend
├── app/ # Streamlit frontend
├── scripts/ # Training + evaluation scripts
├── configs/ # YAML configurations
├── notebooks/ # Colab training notebook
└── docker/ # Docker deployment
---

## 💻 Usage

### 1. Prepare Training Data

```bash
python scripts/prepare_data.py
```

### 2. Train Cloud Mask Model

```bash
python scripts/train_cloud_mask.py --epochs 30 --batch_size 8
```

### 3. Train Reconstruction Model

```bash
python scripts/train_reconstruction.py --model baseline --epochs 60
python scripts/train_reconstruction.py --model hybrid --epochs 80
```

### 4. Evaluate

```bash
python scripts/evaluate.py --model baseline
python scripts/evaluate.py --ablation
```

### 5. Run Demo

```bash
streamlit run app/streamlit_app.py
```

### 6. Start API

```bash
python api/main.py
# Visit http://localhost:8000/docs
```

---

## 🌐 API

### Remove Clouds

```bash
curl -X POST http://localhost:8000/inference/remove-clouds \
  -F "file=@cloudy_image.tif" \
  -F "model_type=baseline" \
  -F "mask_threshold=0.5"
```

### Response

```json
{
  "status": "success",
  "model_used": "baseline",
  "cloud_coverage_pct": 42.3,
  "processing_time_ms": 648.2,
  "output_filename": "reconstructed_abc12345.png",
  "mask_filename": "mask_abc12345.png"
}
```

### Download Result

```bash
curl http://localhost:8000/inference/download/reconstructed_abc12345.png \
  -o result.png
```

---

## 🔬 Explainability

The system provides three levels of explainability:

**1. Encoder Feature Maps** — visualizes what spatial regions the model
focuses on at each encoder scale.

**2. MC Dropout Uncertainty** — runs 20 stochastic forward passes to
estimate per-pixel reconstruction confidence. High uncertainty regions
can be flagged for manual review.

**3. GradCAM** — gradient-weighted activation maps showing which input
regions most influence the reconstruction output.

```bash
python scripts/explain.py --model baseline --n_samples 4
```

---

## ☁️ Training on Google Colab (Free GPU)

Open the training notebook directly:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M-Srivatsav999/isro-cloud-removal/blob/main/notebooks/colab_training.ipynb)

The notebook handles:
- Data generation (200 synthetic LISS-IV images)
- Cloud mask training (30 epochs)
- Reconstruction training (60 epochs)
- Evaluation + metrics
- Checkpoint saving to Google Drive

---

## 🐳 Docker Deployment

```bash
# Build and run everything
docker-compose up --build

# Services:
# Streamlit demo  → http://localhost:8501
# FastAPI backend → http://localhost:8000
# API docs        → http://localhost:8000/docs
```

---

## 📈 Training Infrastructure

- **Mixed precision** training (AMP)
- **Cosine annealing** LR scheduler with warmup
- **Early stopping** with patience
- **Checkpoint resume** — never lose progress
- **W&B integration** for experiment tracking
- **ONNX export** for deployment

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Deep Learning | PyTorch 2.0+ |
| Geospatial | GDAL, Rasterio, PyProj |
| Computer Vision | OpenCV, Albumentations |
| Metrics | scikit-image, LPIPS |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Deployment | Docker, ONNX Runtime |
| Tracking | Weights & Biases |

---

## 🎯 Roadmap

- [x] Cloud detection U-Net
- [x] Baseline reconstruction model
- [x] Hybrid model with cross-attention
- [x] Spectral refinement head
- [x] FastAPI backend
- [x] Streamlit demo
- [x] ONNX export
- [x] GradCAM explainability
- [x] MC Dropout uncertainty
- [ ] Real LISS-IV data integration
- [ ] Sentinel-1 SAR fusion
- [ ] Temporal multi-date fusion
- [ ] QGIS plugin

---

## 👨‍💻 Author

**M. Srivatsav**
Fourth-year CSE Student, Sphoorthy Engineering College, Hyderabad

- GitHub: [@M-Srivatsav999](https://github.com/M-Srivatsav999)
- Project: [isro-cloud-removal](https://github.com/M-Srivatsav999/isro-cloud-removal)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- ISRO / NRSC for LISS-IV sensor specifications
- Copernicus Programme for Sentinel-2 data
- SEN12MS-CR dataset for cloud removal benchmarks
- PyTorch team for the deep learning framework

---

<div align="center">
Built with ❤️ for advancing Indian space technology
</div>