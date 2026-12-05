# Multi-Scale Attention and Masked Spectral Refinement for Cloud Removal in LISS-IV Multispectral Imagery

**M. Srivatsav**  
Department of Computer Science and Engineering, Sphoorthy Engineering College, Hyderabad, India  
`github.com/M-Srivatsav999/isro-cloud-removal`

---

## Abstract

Optical acquisitions from ISRO's Resourcesat-2/2A LISS-IV sensor (5.8 m spatial resolution; Green, Red, and Near-Infrared bands) are frequently degraded by persistent monsoon cloud cover over India. Because paired cloud-contaminated and cloud-free LISS-IV acquisitions are scarce without direct archival tasking, operational cloud removal models must balance strong spatial-spectral reconstruction with deployment reliability and explainability. We present an end-to-end cloud detection and reconstruction framework combining: (1) a U-Net cloud detector blended with physical NDVI/brightness/achromaticity priors; (2) a hybrid encoder-decoder incorporating Atrous Spatial Pyramid Pooling (ASPP), bottleneck 2D multi-head self-attention, CBAM decoder blocks, and optional cross-attention fusion for Sentinel-1 SAR and multi-temporal priors; (3) a masked spectral refinement head that matches reconstructed cloud statistics strictly to unoccluded background moments; and (4) a numerically stable spectral-structural objective combining boundary-weighted L1, SSIM, Sobel edge gradient loss, and cosine-distance Spectral Angle Mapper (SAM) loss, optionally regularized by a mask-conditioned PatchGAN discriminator. Evaluated on synthetic LISS-IV cloud benchmarks, the cloud detector achieves **0.9988 validation IoU** and the baseline U-Net reaches **27.84 dB validation PSNR**. Full real-imagery ablation results on EuroSAT and Sentinel-2 B03/B04/B08 (`[INSERT AFTER COLAB RUN]`) complete the empirical evaluation.

---

## 1. Introduction

Cloud contamination renders a substantial fraction of high-resolution optical remote sensing imagery unusable over tropical and monsoon regions. Unlike natural-image inpainting, satellite cloud removal must preserve radiometric consistency across multispectral bands—particularly the Red and NIR channels used for Normalized Difference Vegetation Index (NDVI) estimation—and retain geospatial metadata (`CRS`, affine transform) across large scenes via seamless tiling.

Our contributions are:
1. **LISS-IV-Aligned Pipeline & Streaming Data Engineering:** A memory-bounded incremental HDF5 pipeline (`IncrementalHDF5Writer`) with scene-level splitting and Sentinel-2 (`B03/B04/B08`) / SEN12MS-CR alignment.
2. **Global-Context Hybrid Architecture:** Integration of ASPP and bottleneck self-attention into a multi-modal cross-attention U-Net so optical-only inference still leverages non-local clear terrain context.
3. **Gradient-Stable Spectral & Edge Losses:** Eliminating `acos` derivative singularities in SAM optimization via smooth `1 - cos(θ)` loss combined with Sobel edge preservation and masked clear-pixel normalization.
4. **Uncertainty-Aware Operational Serving:** MC Dropout epistemic uncertainty, GradCAM attribution, Hann-feathered large-scene GeoTIFF inference, and ONNX export.

---

## 2. Methodology

### 2.1 Cloud Detection
Given normalized multispectral input $I \in [0,1]^{3 \times H \times W}$ (Green, Red, NIR), a `CloudMaskUNet` predicts probability map $P_{\text{net}}$ trained with `BCEDiceLoss`. At inference, $P_{\text{net}}$ can be blended (`0.7 / 0.3`) with a rule-based spectral detector enforcing high mean brightness, high NIR, low $|NDVI|$, and low inter-band spread.

### 2.2 Hybrid Reconstruction & Masked Spectral Refinement
Given cloudy image $I$ and binary mask $M \in \{0,1\}^{1 \times H \times W}$, the optical encoder processes $[I; M]$. At the bottleneck, ASPP aggregates multi-scale dilated context (`rates = 1, 2, 4, 6`) followed by 2D Multi-Head Self-Attention. When Sentinel-1 SAR ($S \in \mathbb{R}^{2 \times H \times W}$) or prior clear optical ($T \in \mathbb{R}^{3 \times H \times W}$) inputs are provided, `CrossAttentionFusion` and `TemporalFusionBlock` fuse auxiliary representations prior to CBAM-gated decoding. Final output is composited as:
$$\hat{I} = I \odot (1 - M) + \hat{Y} \odot M$$
An optional `SpectralRefinementHead` smooths boundary transitions and matches cloud-region moments $(\mu_{\hat{Y}}, \sigma_{\hat{Y}})$ toward clear-pixel moments computed strictly over $(1 - M)$.

### 2.3 Objective Function
$$\mathcal{L} = \lambda_{\text{L1}}\mathcal{L}_{\text{masked+ring}} + \lambda_{\text{SSIM}}(1 - \text{SSIM}) + \lambda_{\text{SAM}}(1 - \cos\theta_{\text{spec}}) + \lambda_{\text{edge}}\mathcal{L}_{\text{Sobel}} + \lambda_{\text{adv}}\mathcal{L}_{\text{LSGAN}}$$

---

## 3. Experimental Setup & Results

### 3.1 Datasets
- **Synthetic LISS-IV Benchmark:** Procedurally synthesized Green/Red/NIR terrain with Perlin clouds, Beer-Lambert cirrus halos, and azimuth-projected shadows.
- **Real Imagery Benchmark (EuroSAT & SEN12MS-CR):** 256×256 real Sentinel-2 patches split at the scene level (70% train / 15% val / 15% test).

### 3.2 Quantitative Results

| Model | Dataset | PSNR (dB) ↑ | SSIM ↑ | SAM (°) ↓ | NDVI MAE ↓ | LPIPS ↓ |
|---|---|---|---|---|---|---|
| Cloud Mask U-Net | Synthetic LISS-IV | — | — | — | — | IoU **0.9988** |
| Baseline U-Net | Synthetic LISS-IV | **27.84** | `[Measure]` | `[Measure]` | `[Measure]` | `[Measure]` |
| Baseline U-Net | EuroSAT Real | `[Pending Colab]` | `[Pending Colab]` | `[Pending Colab]` | `[Pending Colab]` | `[Pending Colab]` |
| Hybrid (ASPP+Attn) | EuroSAT Real | `[Pending Colab]` | `[Pending Colab]` | `[Pending Colab]` | `[Pending Colab]` | `[Pending Colab]` |
| Hybrid + Refinement | SEN12MS-CR (Opt+SAR) | `[Future Run]` | `[Future Run]` | `[Future Run]` | `[Future Run]` | `[Future Run]` |

---

## 4. Conclusion & Future Work

We presented a complete, reproducible cloud removal system tailored to ISRO LISS-IV spectral properties with end-to-end geospatial metadata preservation and explainability. Future work includes completing real-imagery ablation on EuroSAT and SEN12MS-CR (`B03/B04/B08 + VV/VH`) and validating on archival Resourcesat-2/2A LISS-IV acquisitions from NRSC Bhoonidhi.
