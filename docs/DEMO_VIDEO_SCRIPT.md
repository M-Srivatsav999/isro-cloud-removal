# 3-Minute Demo Video Script & Storyboard

**Target Length:** 2:45 – 3:00  
**Audience:** ISRO / Skyroot Aerospace technical reviewers & internship hiring managers  

---

### [0:00 – 0:25] Hook & Problem Statement
- **Visual:** Show `README.md` banner + a cloudy satellite image over India alongside a reconstructed preview.
- **Narration:**  
  *"Optical Earth observation satellites like ISRO's Resourcesat-2 LISS-IV capture 5.8-meter imagery in Green, Red, and NIR—but during India's monsoon season, cloud cover renders huge areas unusable. I built an end-to-end deep learning pipeline that automatically detects clouds, reconstructs obscured terrain, preserves GeoTIFF geospatial coordinates, and explains every prediction with uncertainty maps and GradCAM."*

### [0:25 – 1:05] Architecture & Technical Depth
- **Visual:** Scroll through the architecture diagram in `README.md`, briefly flash `src/models/reconstruction/hybrid.py` and `src/models/losses.py`.
- **Narration:**  
  *"The pipeline has three stages. First, a Cloud Mask U-Net—which achieved 0.9988 IoU on synthetic validation—is blended 70/30 with physical spectral thresholds like NDVI and brightness. Second, we support both a Baseline U-Net and an upgraded Hybrid architecture combining Atrous Spatial Pyramid Pooling, bottleneck self-attention, CBAM decoder blocks, and optional cross-attention for Sentinel-1 SAR and temporal priors, plus a PatchGAN adversarial option. Third, a masked spectral refinement head matches colors strictly to clear background pixels, while our training loss pairs boundary-weighted L1 and SSIM with Sobel edge gradients and a NaN-free cosine SAM loss."*

### [1:05 – 2:05] Live Streamlit Mission Control Demo
- **Visual:** Switch to `streamlit run app/streamlit_app.py`.
  1. Point out the **Checkpoint Status** panel in the sidebar (honest indicator showing which weights are loaded).
  2. Click **"Run Synthetic LISS-IV Benchmark Demo"** (or upload a GeoTIFF + optional ground truth).
  3. Show Step 1 (Cloud Mask & Coverage %), Step 2 (Baseline vs Hybrid side-by-side comparison), Step 3 (PSNR/SSIM/SAM/NDVI MAE cards), Step 4 (NDVI vegetation map), Step 5 (MC Dropout Uncertainty + GradCAM), and Step 6 (GeoTIFF & PNG downloads).
- **Narration:**  
  *"In the Streamlit Mission Control interface, large scenes are processed via overlapping Hann-feathered tiles so there are no grid seams, and GeoTIFF CRS and affine transforms remain intact. Notice that we only report PSNR, SSIM, and NDVI error when a true clear reference is available—for real uploads without ground truth, we display honest reference-free diagnostics and NDVI checks. Beneath that, MC Dropout flags high-uncertainty cloud cores for human review, and GradCAM shows which surrounding clear features drove the reconstruction."*

### [2:05 – 2:40] FastAPI, Testing & Real-Data Roadmap
- **Visual:** Open `http://localhost:8000/docs` (FastAPI Swagger UI), then show `pytest tests -v` passing in terminal, and show `notebooks/colab_training.ipynb`.
- **Narration:**  
  *"For operational integration, the system ships with a FastAPI REST service supporting optional ONNX Runtime execution, a Docker Compose stack, GitHub Actions CI, and a full pytest suite. To solve Colab RAM crashes when moving from synthetic data to real imagery, I engineered a streaming chunked HDF5 builder with scene-grouped splits and Sentinel-2 B03/B04/B08 and SEN12MS-CR ingest loaders."*

### [2:40 – 3:00] Closing
- **Visual:** Return to GitHub repo (`github.com/M-Srivatsav999/isro-cloud-removal`).
- **Narration:**  
  *"Everything is open-source, tested, and ready to review. I'm excited to bring this practical Earth-observation AI and engineering discipline to your team. Thanks for watching."*
