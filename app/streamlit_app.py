"""
ISRO Cloud Removal — Streamlit Demo Application

Features:
- Upload cloudy satellite imagery (PNG, JPG, GeoTIFF)
- Automatic cloud detection and mask generation
- AI-based cloud removal and reconstruction
- Side-by-side visual comparison
- Quality metrics display
- Explainability visualizations
- Download reconstructed output
"""

import os
import sys
import time
import json
import numpy as np
import torch
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import io
import cv2
from typing import Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─────────────────────────────────────────────
# Page config — must be first Streamlit call
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ISRO Cloud Removal",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1565C0;
        text-align: center;
        padding: 1rem 0 0.2rem 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #c5cae9;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1565C0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #666;
        margin-top: 0.2rem;
    }
    .status-box {
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .status-success {
        background: #e8f5e9;
        border-left: 4px solid #43a047;
        color: #2e7d32;
    }
    .status-info {
        background: #e3f2fd;
        border-left: 4px solid #1e88e5;
        color: #1565c0;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #333;
        border-bottom: 2px solid #1565C0;
        padding-bottom: 0.3rem;
        margin: 1.5rem 0 1rem 0;
    }
    div[data-testid="stSidebar"] {
        background: #f8f9ff;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Model loading (cached)
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading AI models...")
def load_models():
    """Load models once and cache for the session."""
    from src.models.cloud_mask.unet import CloudMaskUNet
    from src.models.reconstruction.baseline_unet import BaselineReconstructionUNet
    from src.models.reconstruction.hybrid import HybridCloudRemovalModel

    models = {}
    device = "cpu"

    # Cloud mask model
    mask_ckpt = "models/checkpoints/cloud_mask/best_model.pt"
    mask_model = CloudMaskUNet(features=[64, 128, 256, 512])
    if os.path.exists(mask_ckpt):
        ckpt = torch.load(mask_ckpt, map_location=device, weights_only=False)
        mask_model.load_state_dict(ckpt["model_state"])
    mask_model.eval()
    models["cloud_mask"] = mask_model

    # Baseline reconstruction
    baseline_ckpt = "models/checkpoints/baseline_recon/best_model.pt"
    baseline = BaselineReconstructionUNet(features=[64, 128, 256, 512])
    if os.path.exists(baseline_ckpt):
        ckpt = torch.load(
            baseline_ckpt, map_location=device, weights_only=False
        )
        baseline.load_state_dict(ckpt["model_state"])
    baseline.eval()
    models["baseline"] = baseline

    # Hybrid model
    hybrid_ckpt = "models/checkpoints/hybrid_recon/best_model.pt"
    hybrid = HybridCloudRemovalModel(
        features=[64, 128, 256, 512], embed_dim=128, num_heads=4
    )
    if os.path.exists(hybrid_ckpt):
        ckpt = torch.load(
            hybrid_ckpt, map_location=device, weights_only=False
        )
        hybrid.load_state_dict(ckpt["model_state"])
    hybrid.eval()
    models["hybrid"] = hybrid

    return models, device


# ─────────────────────────────────────────────
# Image utilities
# ─────────────────────────────────────────────

def load_uploaded_image(uploaded_file) -> np.ndarray:
    """
    Load uploaded file to (C, H, W) float32 in [0,1].
    Supports PNG, JPG, TIF.
    """
    filename = uploaded_file.name
    ext = os.path.splitext(filename)[1].lower()
    file_bytes = uploaded_file.read()

    if ext in [".tif", ".tiff"]:
        import rasterio
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        try:
            with rasterio.open(tmp_path) as src:
                array = src.read().astype(np.float32)
                if array.shape[0] > 3:
                    array = array[:3]
                elif array.shape[0] == 1:
                    array = np.repeat(array, 3, axis=0)
            for b in range(array.shape[0]):
                band = array[b]
                bmin, bmax = band.min(), band.max()
                if bmax > bmin:
                    array[b] = (band - bmin) / (bmax - bmin)
        finally:
            os.unlink(tmp_path)
        return array
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        img = np.array(img).astype(np.float32) / 255.0
        return np.transpose(img, (2, 0, 1))


def array_to_pil(array: np.ndarray) -> Image.Image:
    """(C, H, W) float32 -> PIL Image."""
    arr = np.clip(array, 0, 1)
    arr = (arr * 255).astype(np.uint8)
    arr = np.transpose(arr, (1, 2, 0))
    return Image.fromarray(arr)


def mask_to_pil(mask: np.ndarray) -> Image.Image:
    """(H, W) binary float32 -> PIL Image."""
    arr = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def array_to_bytes(array: np.ndarray) -> bytes:
    """Convert (C, H, W) array to PNG bytes for download."""
    pil = array_to_pil(array)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


# ─────────────────────────────────────────────
# Inference pipeline
# ─────────────────────────────────────────────

def run_cloud_detection(
    image: np.ndarray,
    mask_model,
    threshold: float = 0.5,
    use_spectral_fallback: bool = True
) -> Tuple[np.ndarray, float]:
    """
    Detect clouds. Returns (mask HW, cloud_pct).
    """
    image_t = torch.from_numpy(image).unsqueeze(0).float()

    with torch.no_grad():
        mask_prob = mask_model(image_t)

    mask = (mask_prob.squeeze().numpy() > threshold).astype(np.float32)

    # Optionally blend with spectral detection
    if use_spectral_fallback:
        from src.models.cloud_mask.spectral import SpectralCloudDetector
        spectral = SpectralCloudDetector()
        spec_mask = spectral.detect(image)
        mask = np.clip(mask * 0.7 + spec_mask * 0.3, 0, 1)
        mask = (mask > 0.5).astype(np.float32)

    cloud_pct = float(mask.mean() * 100)
    return mask, cloud_pct


def run_reconstruction(
    image: np.ndarray,
    mask: np.ndarray,
    recon_model,
    model_type: str
) -> np.ndarray:
    """Run reconstruction. Returns (C, H, W) float32."""
    image_t = torch.from_numpy(image).unsqueeze(0).float()
    mask_t  = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()

    with torch.no_grad():
        if model_type == "hybrid":
            pred = recon_model(image_t, mask_t, sar=None, temporal=None)
        else:
            pred = recon_model(image_t, mask_t)

    return pred.squeeze(0).numpy()


def compute_display_metrics(
    pred: np.ndarray,
    original: np.ndarray,
    mask: np.ndarray
) -> dict:
    """Compute metrics for display."""
    from src.evaluation.metrics import (
        compute_psnr, compute_ssim, compute_sam,
        compute_rmse, compute_mae, compute_masked_metrics
    )
    results = {
        "PSNR":  round(compute_psnr(pred, original), 2),
        "SSIM":  round(compute_ssim(pred, original), 4),
        "SAM":   round(compute_sam(pred, original), 2),
        "RMSE":  round(compute_rmse(pred, original), 4),
        "MAE":   round(compute_mae(pred, original), 4),
    }
    masked = compute_masked_metrics(pred, original, mask[np.newaxis])
    results["Cloud PSNR"] = round(masked["psnr"], 2)
    results["Cloud RMSE"] = round(masked["rmse"], 4)
    return results


def generate_comparison_figure(
    original: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray
) -> plt.Figure:
    """Generate side-by-side comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    titles = ["Cloudy Input", "Cloud Mask", "Reconstructed Output"]
    images = [
        np.transpose(np.clip(original, 0, 1), (1, 2, 0)),
        mask,
        np.transpose(np.clip(pred, 0, 1), (1, 2, 0))
    ]
    cmaps = [None, "gray", None]

    for ax, img, title, cmap in zip(axes, images, titles, cmaps):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.axis("off")

    plt.suptitle(
        "Cloud Removal Results",
        fontsize=15, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    return fig


def generate_uncertainty_figure(
    original: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    recon_model,
    n_passes: int = 8
) -> Tuple[plt.Figure, dict]:
    """Generate MC Dropout uncertainty figure."""
    from src.explainability.uncertainty import MCDropoutUncertainty

    mc = MCDropoutUncertainty(recon_model, n_passes=n_passes, device="cpu")
    image_t = torch.from_numpy(original).unsqueeze(0).float()
    mask_t  = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
    mean_pred, uncertainty, _ = mc.predict(image_t, mask_t)

    confidence = mc.compute_confidence_score(uncertainty, mask)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(
        np.transpose(np.clip(pred, 0, 1), (1, 2, 0)),
        vmin=0, vmax=1
    )
    axes[0].set_title("Reconstruction", fontweight="bold")
    axes[0].axis("off")

    im = axes[1].imshow(uncertainty, cmap="plasma")
    axes[1].set_title("Uncertainty Map", fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    axes[2].imshow(
        np.transpose(np.clip(mean_pred, 0, 1), (1, 2, 0)),
        vmin=0, vmax=1
    )
    axes[2].set_title(
        f"MC Mean Prediction\n(n={n_passes} passes)",
        fontweight="bold"
    )
    axes[2].axis("off")

    plt.suptitle(
        "MC Dropout Uncertainty Estimation",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    return fig, confidence


def generate_gradcam_figure(
    original: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    recon_model
) -> plt.Figure:
    """Generate GradCAM figure."""
    from src.explainability.gradcam import GradCAM, get_target_layer

    target_layer = get_target_layer(recon_model)
    gradcam = GradCAM(recon_model, target_layer, device="cpu")

    image_t = torch.from_numpy(original).unsqueeze(0).float()
    mask_t  = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
    cam = gradcam.compute(image_t, mask_t, target_mask=mask_t)
    gradcam.remove_hooks()

    original_rgb = np.transpose(np.clip(original, 0, 1), (1, 2, 0))
    pred_rgb     = np.transpose(np.clip(pred, 0, 1), (1, 2, 0))
    cam_colored  = plt.cm.jet(cam)[..., :3]
    overlay      = np.clip(0.5 * original_rgb + 0.5 * cam_colored, 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    data = [
        (original_rgb, "Cloudy Input",    None),
        (cam,          "GradCAM",         "jet"),
        (overlay,      "GradCAM Overlay", None),
        (pred_rgb,     "Reconstructed",   None),
    ]

    for ax, (img, title, cmap) in zip(axes, data):
        if cmap:
            im = ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046)
        else:
            ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontweight="bold")
        ax.axis("off")

    plt.suptitle(
        "GradCAM — Gradient Activation Maps",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/b/bd/Indian_Space_Research_Organisation_Logo.svg",
            width=80
        )
        st.markdown("### 🛰️ ISRO Cloud Removal")
        st.markdown("*Generative AI for LISS-IV Imagery*")
        st.divider()

        st.markdown("#### ⚙️ Model Settings")
        model_type = st.selectbox(
            "Reconstruction Model",
            ["baseline", "hybrid"],
            help="baseline: U-Net | hybrid: U-Net + Cross-Attention"
        )

        threshold = st.slider(
            "Cloud Detection Threshold",
            min_value=0.1, max_value=0.9,
            value=0.5, step=0.05,
            help="Lower = detect more clouds"
        )

        use_spectral = st.checkbox(
            "Blend Spectral Detection",
            value=True,
            help="Combine learned + spectral thresholding"
        )

        st.divider()
        st.markdown("#### 🔬 Explainability")
        show_uncertainty = st.checkbox("Show Uncertainty Map", value=True)
        show_gradcam     = st.checkbox("Show GradCAM", value=True)
        mc_passes        = st.slider(
            "MC Dropout Passes", 5, 20, 8,
            help="More passes = better uncertainty estimate"
        )

        st.divider()
        st.markdown("#### 📊 About")
        st.markdown("""
        **Pipeline:**
        1. Cloud Detection (U-Net)
        2. Spectral Thresholding
        3. AI Reconstruction
        4. Spectral Refinement

        **Metrics:** PSNR · SSIM · SAM · RMSE · MAE

        **Models:** Baseline U-Net · Hybrid (Cross-Attention)
        """)

    return model_type, threshold, use_spectral, show_uncertainty, show_gradcam, mc_passes


# ─────────────────────────────────────────────
# Main app
# ─────────────────────────────────────────────

def main():
    # Header
    st.markdown(
        '<div class="main-header">🛰️ ISRO Cloud Removal System</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-header">Generative AI-Based Cloud Removal '
        'and Reconstruction for LISS-IV Satellite Imagery</div>',
        unsafe_allow_html=True
    )

    # Sidebar settings
    model_type, threshold, use_spectral, \
        show_uncertainty, show_gradcam, mc_passes = render_sidebar()

    # Load models
    with st.spinner("Loading models..."):
        models, device = load_models()

    st.markdown(
        '<div class="status-box status-success">'
        '✅ Models loaded — Cloud Mask U-Net + Reconstruction Model ready'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # ── Upload section ──
    st.markdown(
        '<div class="section-title">📁 Upload Satellite Image</div>',
        unsafe_allow_html=True
    )

    col_upload, col_info = st.columns([2, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload a cloudy satellite image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            help="Supports PNG, JPG, and GeoTIFF formats"
        )

    with col_info:
        st.markdown("""
        **Supported formats:**
        - PNG / JPG (any RGB image)
        - GeoTIFF (LISS-IV, Sentinel-2)

        **Recommended:**
        - 3-band multispectral
        - Minimum 128×128 pixels
        - Normalized or raw DN values
        """)

    # ── Demo mode if no upload ──
    if uploaded_file is None:
        st.markdown(
            '<div class="status-box status-info">'
            '💡 No image uploaded — generating synthetic demo...</div>',
            unsafe_allow_html=True
        )
        if st.button("🎲 Run Demo with Synthetic Image", type="primary"):
            _run_demo(models, model_type, threshold, use_spectral,
                      show_uncertainty, show_gradcam, mc_passes)
        return

    # ── Process uploaded image ──
    with st.spinner("Loading image..."):
        try:
            image = load_uploaded_image(uploaded_file)
            st.success(
                f"Image loaded: {image.shape[1]}×{image.shape[2]} px, "
                f"{image.shape[0]} bands"
            )
        except Exception as e:
            st.error(f"Failed to load image: {e}")
            return

    _run_pipeline(
        image, models, model_type, threshold, use_spectral,
        show_uncertainty, show_gradcam, mc_passes
    )


def _run_demo(
    models, model_type, threshold,
    use_spectral, show_uncertainty, show_gradcam, mc_passes
):
    """Run pipeline on a synthetic demo image."""
    from src.data.synthetic_clouds import CloudSimulator
    from scipy.ndimage import gaussian_filter

    # Generate synthetic clear image
    np.random.seed(42)
    H, W = 256, 256
    image = np.zeros((3, H, W), dtype=np.float32)
    image[0] = np.random.uniform(0.2, 0.5, (H, W))
    image[1] = np.random.uniform(0.15, 0.4, (H, W))
    image[2] = np.random.uniform(0.1, 0.3, (H, W))

    # Vegetation patch
    image[0, 50:150, 50:150] = 0.1
    image[1, 50:150, 50:150] = 0.05
    image[2, 50:150, 50:150] = 0.6

    for b in range(3):
        image[b] = gaussian_filter(image[b], sigma=3)
    image = np.clip(image, 0, 1)

    # Apply synthetic clouds
    sim = CloudSimulator(seed=7)
    cloudy, _, _ = sim.generate_sample(image, cloud_fraction=0.4)

    _run_pipeline(
        cloudy, models, model_type, threshold, use_spectral,
        show_uncertainty, show_gradcam, mc_passes
    )


def _run_pipeline(
    image, models, model_type, threshold,
    use_spectral, show_uncertainty, show_gradcam, mc_passes
):
    """Full processing pipeline."""

    # ── Step 1: Cloud Detection ──
    st.markdown(
        '<div class="section-title">🔍 Step 1 — Cloud Detection</div>',
        unsafe_allow_html=True
    )

    with st.spinner("Detecting clouds..."):
        t0 = time.time()
        mask, cloud_pct = run_cloud_detection(
            image, models["cloud_mask"],
            threshold, use_spectral
        )
        detect_time = (time.time() - t0) * 1000

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(array_to_pil(image), caption="Cloudy Input", use_container_width=True)
    with col2:
        st.image(mask_to_pil(mask), caption="Cloud Mask", use_container_width=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{cloud_pct:.1f}%</div>
            <div class="metric-label">Cloud Coverage</div>
        </div>
        <br>
        <div class="metric-card">
            <div class="metric-value">{detect_time:.0f}ms</div>
            <div class="metric-label">Detection Time</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Step 2: Reconstruction ──
    st.markdown(
        '<div class="section-title">🔧 Step 2 — Cloud Removal & Reconstruction</div>',
        unsafe_allow_html=True
    )

    recon_model = models.get(model_type, models["baseline"])

    with st.spinner(f"Reconstructing with {model_type} model..."):
        t0 = time.time()
        pred = run_reconstruction(image, mask, recon_model, model_type)
        recon_time = (time.time() - t0) * 1000

    # Comparison figure
    fig = generate_comparison_figure(image, mask, pred)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.success(
        f"✅ Reconstruction complete in {recon_time:.0f}ms "
        f"using {model_type} model"
    )

    # ── Step 3: Metrics ──
    st.markdown(
        '<div class="section-title">📊 Step 3 — Quality Metrics</div>',
        unsafe_allow_html=True
    )

    with st.spinner("Computing metrics..."):
        metrics = compute_display_metrics(pred, image, mask)

    cols = st.columns(len(metrics))
    colors = {
        "PSNR": "🟦", "SSIM": "🟩", "SAM": "🟧",
        "RMSE": "🟥", "MAE": "🟪",
        "Cloud PSNR": "🔵", "Cloud RMSE": "🔴"
    }

    for col, (name, val) in zip(cols, metrics.items()):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{colors.get(name,'')} {name}</div>
            </div>
            """, unsafe_allow_html=True)

    st.caption(
        "ℹ️ Metrics computed against cloudy input as reference. "
        "Full metrics require paired clear ground truth."
    )

    # ── Step 4: Explainability ──
    if show_uncertainty or show_gradcam:
        st.markdown(
            '<div class="section-title">🔬 Step 4 — Explainability</div>',
            unsafe_allow_html=True
        )

    if show_uncertainty:
        with st.spinner(f"Computing uncertainty ({mc_passes} MC passes)..."):
            try:
                fig_unc, confidence = generate_uncertainty_figure(
                    image, mask, pred, recon_model, mc_passes
                )
                st.pyplot(fig_unc, use_container_width=True)
                plt.close(fig_unc)

                c1, c2, c3 = st.columns(3)
                c1.metric(
                    "Confidence Score",
                    f"{confidence['confidence_score']:.3f}"
                )
                c2.metric(
                    "Cloud Region Uncertainty",
                    f"{confidence['cloud_region_uncertainty']:.4f}"
                )
                c3.metric(
                    "Overall Uncertainty",
                    f"{confidence['overall_uncertainty']:.4f}"
                )
            except Exception as e:
                st.warning(f"Uncertainty estimation skipped: {e}")

    if show_gradcam:
        with st.spinner("Generating GradCAM..."):
            try:
                fig_cam = generate_gradcam_figure(
                    image, mask, pred, recon_model
                )
                st.pyplot(fig_cam, use_container_width=True)
                plt.close(fig_cam)
            except Exception as e:
                st.warning(f"GradCAM skipped: {e}")

    # ── Step 5: Download ──
    st.markdown(
        '<div class="section-title">💾 Step 5 — Download Results</div>',
        unsafe_allow_html=True
    )

    col_dl1, col_dl2, col_dl3 = st.columns(3)

    with col_dl1:
        st.download_button(
            label="⬇️ Download Reconstructed Image",
            data=array_to_bytes(pred),
            file_name="cloud_removed.png",
            mime="image/png",
            type="primary"
        )

    with col_dl2:
        st.download_button(
            label="⬇️ Download Cloud Mask",
            data=array_to_bytes(
                np.stack([mask, mask, mask], axis=0)
            ),
            file_name="cloud_mask.png",
            mime="image/png"
        )

    with col_dl3:
        metrics_json = json.dumps(metrics, indent=2)
        st.download_button(
            label="⬇️ Download Metrics JSON",
            data=metrics_json,
            file_name="metrics.json",
            mime="application/json"
        )

    st.divider()
    st.markdown(
        "**ISRO Hackathon 2024** | "
        "Generative AI-Based Cloud Removal for LISS-IV Satellite Imagery",
        help="Built with PyTorch, FastAPI, and Streamlit"
    )


if __name__ == "__main__":
    main()