"""
ISRO Cloud Removal — Mission Control Demo Application (Streamlit)

Features:
- Auto-loads any checkpoint architecture ([32..256] or [64..512], real or synthetic)
- Honest checkpoint status indicators (warns clearly if a model is untrained)
- Upload cloudy satellite imagery (PNG, JPG, GeoTIFF) + optional Clear Ground Truth
- Tiled overlapping Hann-blended inference for arbitrary GeoTIFF scene sizes
- GeoTIFF CRS/transform preservation & direct GeoTIFF / PNG / JSON downloads
- Honest metrics: true GT metrics when clear reference exists, reference-free diagnostics otherwise
- Side-by-side Baseline vs Hybrid comparison, NDVI vegetation map, MC Dropout & GradCAM
"""

import io
import json
import os
import sys
import tempfile
import time
from typing import Optional, Tuple, Dict, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.factory import load_model_from_checkpoint, tiled_cloud_mask, tiled_reconstruct
from src.utils.geospatial import compute_ndvi, normalize_image, write_geotiff

st.set_page_config(
    page_title="ISRO LISS-IV Cloud Removal",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #0D47A1;
        text-align: center;
        padding: 0.6rem 0 0.15rem 0;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #455A64;
        text-align: center;
        margin-bottom: 1.4rem;
    }
    .metric-card {
        background: #F4F7FB;
        border-radius: 10px;
        padding: 0.9rem;
        text-align: center;
        border: 1px solid #D0DCF0;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0D47A1;
    }
    .metric-label {
        font-size: 0.82rem;
        color: #546E7A;
        margin-top: 0.2rem;
    }
    .section-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1A237E;
        border-bottom: 2px solid #1565C0;
        padding-bottom: 0.25rem;
        margin: 1.3rem 0 0.85rem 0;
    }
</style>
""", unsafe_allow_html=True)


def _first_existing(candidates) -> Optional[str]:
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


@st.cache_resource(show_spinner="Loading AI models...")
def load_models() -> Tuple[Dict[str, torch.nn.Module], Dict[str, Dict[str, Any]], str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    specs = {
        "cloud_mask": ["models/checkpoints/cloud_mask/best_model.pt"],
        "baseline": [
            "models/checkpoints/real_baseline/best_model.pt",
            "models/checkpoints/baseline_recon/best_model.pt",
        ],
        "hybrid": [
            "models/checkpoints/real_hybrid/best_model.pt",
            "models/checkpoints/hybrid_recon/best_model.pt",
        ],
    }

    models: Dict[str, torch.nn.Module] = {}
    infos: Dict[str, Dict[str, Any]] = {}
    for name, candidates in specs.items():
        ckpt = _first_existing(candidates)
        model, info = load_model_from_checkpoint(name, ckpt, device=device, dropout=0.2)
        models[name] = model
        infos[name] = info

    return models, infos, device


def load_uploaded_image(uploaded_file) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    file_bytes = uploaded_file.getvalue()

    if ext in [".tif", ".tiff"]:
        import rasterio

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        try:
            with rasterio.open(tmp_path) as src:
                array = src.read().astype(np.float32)
                meta = src.meta.copy()
                meta["crs"] = src.crs
                meta["transform"] = src.transform
                if array.shape[0] > 3:
                    array = array[:3]
                elif array.shape[0] == 1:
                    array = np.repeat(array, 3, axis=0)
        finally:
            os.unlink(tmp_path)

        return normalize_image(array, method="minmax", clip_percentile=1.0, nodata_value=None), meta

    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1)), None


def array_to_pil(array: np.ndarray) -> Image.Image:
    arr = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def mask_to_pil(mask: np.ndarray) -> Image.Image:
    arr = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def array_to_png_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    array_to_pil(array).save(buf, format="PNG")
    return buf.getvalue()


def array_to_geotiff_bytes(array: np.ndarray, geo_meta: Dict[str, Any]) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        write_geotiff(tmp_path, array, geo_meta)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def run_cloud_detection(
    image: np.ndarray,
    mask_model: torch.nn.Module,
    mask_loaded: bool,
    threshold: float = 0.5,
    use_spectral_blend: bool = True,
    device: str = "cpu"
) -> Tuple[np.ndarray, float]:
    from src.models.cloud_mask.spectral import SpectralCloudDetector

    if mask_loaded:
        prob = tiled_cloud_mask(mask_model, image, patch_size=256, overlap=32, device=device)
        if use_spectral_blend:
            spec = SpectralCloudDetector().detect(image)
            prob = np.clip(0.7 * prob + 0.3 * spec, 0.0, 1.0)
        mask = (prob > threshold).astype(np.float32)
    else:
        mask = SpectralCloudDetector().detect(image)

    return mask, float((mask > 0.5).mean() * 100.0)


def compute_gt_metrics(pred: np.ndarray, clear_gt: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    from src.evaluation.metrics import (
        compute_psnr, compute_ssim, compute_sam,
        compute_rmse, compute_mae, compute_masked_metrics, compute_ndvi_error
    )

    masked = compute_masked_metrics(pred, clear_gt, mask[np.newaxis])
    return {
        "PSNR (dB)": round(compute_psnr(pred, clear_gt), 2),
        "SSIM": round(compute_ssim(pred, clear_gt), 4),
        "SAM (°)": round(compute_sam(pred, clear_gt), 2),
        "RMSE": round(compute_rmse(pred, clear_gt), 4),
        "MAE": round(compute_mae(pred, clear_gt), 4),
        "NDVI MAE": round(compute_ndvi_error(pred, clear_gt, mask), 4),
        "Cloud PSNR (dB)": round(masked["psnr"], 2),
    }


def compute_reference_free_diagnostics(
    cloudy: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray
) -> Dict[str, float]:
    clear_px = mask <= 0.5
    cloud_px = mask > 0.5
    clear_preserve_mae = float(np.abs(pred[:, clear_px] - cloudy[:, clear_px]).mean()) if clear_px.any() else 0.0
    cloud_delta = float(np.abs(pred[:, cloud_px] - cloudy[:, cloud_px]).mean()) if cloud_px.any() else 0.0
    return {
        "Cloud Cover (%)": round(float(cloud_px.mean() * 100.0), 2),
        "Clear Pixel Drift (MAE)": round(clear_preserve_mae, 6),
        "Cloud Region Change": round(cloud_delta, 4),
        "Reconstructed Mean": round(float(pred.mean()), 4),
    }


def generate_uncertainty_figure(
    original: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    recon_model: torch.nn.Module,
    n_passes: int,
    device: str
) -> Tuple[plt.Figure, dict]:
    from src.explainability.uncertainty import MCDropoutUncertainty

    # Run MC Dropout on central 256x256 crop if image is larger for interactive speed
    _, h, w = original.shape
    if h != 256 or w != 256:
        r0 = max(0, (h - 256) // 2)
        c0 = max(0, (w - 256) // 2)
        crop_img = original[:, r0:r0 + 256, c0:c0 + 256]
        crop_msk = mask[r0:r0 + 256, c0:c0 + 256]
        if crop_img.shape[1] < 256 or crop_img.shape[2] < 256:
            pad_h = max(0, 256 - crop_img.shape[1])
            pad_w = max(0, 256 - crop_img.shape[2])
            crop_img = np.pad(crop_img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
            crop_msk = np.pad(crop_msk, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        crop_img, crop_msk = original, mask

    mc = MCDropoutUncertainty(recon_model, n_passes=n_passes, device=device)
    img_t = torch.from_numpy(crop_img).unsqueeze(0).float()
    msk_t = torch.from_numpy(crop_msk).unsqueeze(0).unsqueeze(0).float()
    mean_pred, uncertainty, _ = mc.predict(img_t, msk_t)
    confidence = mc.compute_confidence_score(uncertainty, crop_msk)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].imshow(np.transpose(np.clip(crop_img, 0, 1), (1, 2, 0)))
    axes[0].set_title("Input Region", fontweight="bold")
    axes[0].axis("off")

    im = axes[1].imshow(uncertainty, cmap="plasma")
    axes[1].set_title("MC Dropout Uncertainty (Std)", fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    axes[2].imshow(np.transpose(np.clip(mean_pred, 0, 1), (1, 2, 0)))
    axes[2].set_title(f"MC Mean ({n_passes} passes)", fontweight="bold")
    axes[2].axis("off")
    plt.tight_layout()
    return fig, confidence


def generate_gradcam_figure(
    original: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    recon_model: torch.nn.Module,
    device: str
) -> plt.Figure:
    from src.explainability.gradcam import GradCAM, get_target_layer

    _, h, w = original.shape
    if h != 256 or w != 256:
        r0 = max(0, (h - 256) // 2)
        c0 = max(0, (w - 256) // 2)
        crop_img = original[:, r0:r0 + 256, c0:c0 + 256]
        crop_msk = mask[r0:r0 + 256, c0:c0 + 256]
        crop_pred = pred[:, r0:r0 + 256, c0:c0 + 256]
        if crop_img.shape[1] < 256 or crop_img.shape[2] < 256:
            pad_h = max(0, 256 - crop_img.shape[1])
            pad_w = max(0, 256 - crop_img.shape[2])
            crop_img = np.pad(crop_img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
            crop_msk = np.pad(crop_msk, ((0, pad_h), (0, pad_w)), mode="reflect")
            crop_pred = np.pad(crop_pred, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    else:
        crop_img, crop_msk, crop_pred = original, mask, pred

    target_layer = get_target_layer(recon_model)
    gradcam = GradCAM(recon_model, target_layer, device=device)
    img_t = torch.from_numpy(crop_img).unsqueeze(0).float()
    msk_t = torch.from_numpy(crop_msk).unsqueeze(0).unsqueeze(0).float()
    cam = gradcam.compute(img_t, msk_t, target_mask=msk_t)
    gradcam.remove_hooks()

    orig_rgb = np.transpose(np.clip(crop_img, 0, 1), (1, 2, 0))
    pred_rgb = np.transpose(np.clip(crop_pred, 0, 1), (1, 2, 0))
    overlay = np.clip(0.5 * orig_rgb + 0.5 * plt.cm.jet(cam)[..., :3], 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (img, title, cmap) in zip(
        axes,
        [(orig_rgb, "Cloudy Input", None), (cam, "GradCAM", "jet"), (overlay, "Overlay", None), (pred_rgb, "Reconstructed", None)],
    ):
        if cmap:
            im = ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046)
        else:
            ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    return fig


def render_sidebar(infos: Dict[str, Dict[str, Any]]):
    with st.sidebar:
        st.markdown("### 🛰️ ISRO LISS-IV Cloud Removal")
        st.caption("Resourcesat-2/2A · 5.8 m · Green / Red / NIR")
        st.divider()

        st.markdown("#### ⚙️ Model Settings")
        model_choice = st.selectbox(
            "Reconstruction Mode",
            ["baseline", "hybrid", "Compare Baseline vs Hybrid"],
            help="Compare both architectures side-by-side or run one model",
        )
        threshold = st.slider("Cloud Detection Threshold", 0.1, 0.9, 0.5, 0.05)
        use_spectral = st.checkbox("Blend Spectral Detector (70/30)", value=True)

        st.divider()
        st.markdown("#### 🔬 Analysis & Explainability")
        show_ndvi = st.checkbox("Show NDVI Vegetation Map", value=True)
        show_uncertainty = st.checkbox("Show MC Dropout Uncertainty", value=True)
        show_gradcam = st.checkbox("Show GradCAM", value=False)
        mc_passes = st.slider("MC Dropout Passes", 4, 20, 8)

        st.divider()
        st.markdown("#### 📦 Checkpoint Status")
        for key, label in [("cloud_mask", "Cloud Mask"), ("baseline", "Baseline U-Net"), ("hybrid", "Hybrid Model")]:
            inf = infos[key]
            if inf["loaded"]:
                st.success(f"{label}: loaded (epoch {inf['epoch']}, {inf['features']})")
            else:
                st.warning(f"{label}: no checkpoint (untrained / fallback)")

    return model_choice, threshold, use_spectral, show_ndvi, show_uncertainty, show_gradcam, mc_passes


def main():
    st.markdown('<div class="main-header">🛰️ ISRO LISS-IV Cloud Removal System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Deep Learning Cloud Detection, Multi-Scale Reconstruction & Geospatial Metadata Preservation</div>',
        unsafe_allow_html=True,
    )

    models, infos, device = load_models()
    (
        model_choice, threshold, use_spectral,
        show_ndvi, show_uncertainty, show_gradcam, mc_passes
    ) = render_sidebar(infos)

    st.markdown('<div class="section-title">📁 Upload Imagery (or Run Synthetic Benchmark)</div>', unsafe_allow_html=True)
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        uploaded_file = st.file_uploader(
            "Cloudy Satellite Image (PNG, JPG, GeoTIFF)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
        )
    with col_u2:
        reference_file = st.file_uploader(
            "Optional Clear Ground Truth (for true PSNR/SSIM/SAM/NDVI metrics)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
        )

    if uploaded_file is None:
        if st.button("🎲 Run Synthetic LISS-IV Benchmark Demo", type="primary"):
            from src.data.synthetic_clouds import CloudSimulator

            rng = np.random.RandomState(42)
            H, W = 256, 256
            clear_gt = np.zeros((3, H, W), dtype=np.float32)
            for b in range(3):
                clear_gt[b] = gaussian_filter(rng.rand(H, W).astype(np.float32), sigma=16.0) * 0.35 + 0.15
            clear_gt[0, 50:150, 50:150] = 0.12
            clear_gt[1, 50:150, 50:150] = 0.06
            clear_gt[2, 50:150, 50:150] = 0.65
            for b in range(3):
                clear_gt[b] = gaussian_filter(clear_gt[b], sigma=2.0)
            clear_gt = np.clip(clear_gt, 0.0, 1.0)

            cloudy, _, _ = CloudSimulator(seed=7).generate_sample(clear_gt, cloud_fraction=0.38)
            _run_pipeline(
                cloudy, clear_gt, None, models, infos, device,
                model_choice, threshold, use_spectral,
                show_ndvi, show_uncertainty, show_gradcam, mc_passes,
            )
        else:
            st.info("Upload a cloudy image above or click **Run Synthetic LISS-IV Benchmark Demo**.")
        return

    cloudy, geo_meta = load_uploaded_image(uploaded_file)
    clear_gt = None
    if reference_file is not None:
        ref_arr, _ = load_uploaded_image(reference_file)
        if ref_arr.shape == cloudy.shape:
            clear_gt = ref_arr
        else:
            st.warning(f"Ground truth shape {ref_arr.shape} != cloudy shape {cloudy.shape}; skipping GT metrics.")

    if geo_meta is not None:
        st.info(f"GeoTIFF loaded: {cloudy.shape[1]}×{cloudy.shape[2]} px | CRS: {geo_meta.get('crs')}")
    else:
        st.success(f"Image loaded: {cloudy.shape[1]}×{cloudy.shape[2]} px, {cloudy.shape[0]} bands")

    _run_pipeline(
        cloudy, clear_gt, geo_meta, models, infos, device,
        model_choice, threshold, use_spectral,
        show_ndvi, show_uncertainty, show_gradcam, mc_passes,
    )


def _run_pipeline(
    cloudy: np.ndarray,
    clear_gt: Optional[np.ndarray],
    geo_meta: Optional[Dict[str, Any]],
    models: Dict[str, torch.nn.Module],
    infos: Dict[str, Dict[str, Any]],
    device: str,
    model_choice: str,
    threshold: float,
    use_spectral: bool,
    show_ndvi: bool,
    show_uncertainty: bool,
    show_gradcam: bool,
    mc_passes: int,
):
    st.markdown('<div class="section-title">🔍 Step 1 — Cloud Detection</div>', unsafe_allow_html=True)
    t0 = time.time()
    mask, cloud_pct = run_cloud_detection(
        cloudy, models["cloud_mask"], infos["cloud_mask"]["loaded"],
        threshold=threshold, use_spectral_blend=use_spectral, device=device,
    )
    detect_ms = (time.time() - t0) * 1000.0

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(array_to_pil(cloudy), caption="Cloudy Input", use_container_width=True)
    with c2:
        st.image(mask_to_pil(mask), caption="Detected Cloud Mask", use_container_width=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card"><div class="metric-value">{cloud_pct:.1f}%</div><div class="metric-label">Cloud Coverage</div></div>
        <br>
        <div class="metric-card"><div class="metric-value">{detect_ms:.0f} ms</div><div class="metric-label">Detection Time</div></div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">🔧 Step 2 — Cloud Removal & Reconstruction</div>', unsafe_allow_html=True)
    run_types = ["baseline", "hybrid"] if model_choice == "Compare Baseline vs Hybrid" else [model_choice]
    preds: Dict[str, np.ndarray] = {}

    for mtype in run_types:
        if not infos[mtype]["loaded"]:
            st.warning(f"`{mtype}` has no trained checkpoint loaded locally; showing random/untrained weights output.")
        t0 = time.time()
        preds[mtype] = tiled_reconstruct(models[mtype], cloudy, mask, patch_size=256, overlap=32, device=device)
        st.caption(f"{mtype} completed in {(time.time() - t0) * 1000:.0f} ms")

    cols = st.columns(len(run_types) + (2 if clear_gt is not None else 1))
    cols[0].image(array_to_pil(cloudy), caption="Cloudy Input", use_container_width=True)
    for idx, mtype in enumerate(run_types, start=1):
        cols[idx].image(array_to_pil(preds[mtype]), caption=f"Reconstructed ({mtype})", use_container_width=True)
    if clear_gt is not None:
        cols[-1].image(array_to_pil(clear_gt), caption="Clear Ground Truth", use_container_width=True)

    primary_type = run_types[-1]
    primary_pred = preds[primary_type]

    # Metrics
    st.markdown('<div class="section-title">📊 Step 3 — Evaluation & Diagnostics</div>', unsafe_allow_html=True)
    metrics_export: Dict[str, Any] = {}
    if clear_gt is not None:
        for mtype in run_types:
            m_dict = compute_gt_metrics(preds[mtype], clear_gt, mask)
            metrics_export[mtype] = m_dict
            st.markdown(f"**Ground-Truth Metrics — `{mtype}`**")
            m_cols = st.columns(len(m_dict))
            for col, (k, v) in zip(m_cols, m_dict.items()):
                col.markdown(
                    f'<div class="metric-card"><div class="metric-value">{v}</div><div class="metric-label">{k}</div></div>',
                    unsafe_allow_html=True,
                )
    else:
        diag = compute_reference_free_diagnostics(cloudy, primary_pred, mask)
        metrics_export[primary_type] = diag
        d_cols = st.columns(len(diag))
        for col, (k, v) in zip(d_cols, diag.items()):
            col.markdown(
                f'<div class="metric-card"><div class="metric-value">{v}</div><div class="metric-label">{k}</div></div>',
                unsafe_allow_html=True,
            )
        st.caption("No clear ground truth provided — showing honest reference-free diagnostics (upload a clear reference above for PSNR/SSIM/SAM).")

    if show_ndvi:
        st.markdown('<div class="section-title">🌿 Step 4 — Spectral NDVI Vegetation Check</div>', unsafe_allow_html=True)
        fig_ndvi, ax = plt.subplots(1, 2, figsize=(12, 4))
        im0 = ax[0].imshow(compute_ndvi(cloudy), cmap="RdYlGn", vmin=-1, vmax=1)
        ax[0].set_title("Cloudy Input NDVI", fontweight="bold")
        ax[0].axis("off")
        plt.colorbar(im0, ax=ax[0], fraction=0.046)

        im1 = ax[1].imshow(compute_ndvi(primary_pred), cmap="RdYlGn", vmin=-1, vmax=1)
        ax[1].set_title(f"Reconstructed NDVI ({primary_type})", fontweight="bold")
        ax[1].axis("off")
        plt.colorbar(im1, ax=ax[1], fraction=0.046)
        plt.tight_layout()
        st.pyplot(fig_ndvi, use_container_width=True)
        plt.close(fig_ndvi)

    if show_uncertainty or show_gradcam:
        st.markdown('<div class="section-title">🔬 Step 5 — Explainability</div>', unsafe_allow_html=True)
        if show_uncertainty:
            try:
                fig_u, conf = generate_uncertainty_figure(cloudy, mask, primary_pred, models[primary_type], mc_passes, device)
                st.pyplot(fig_u, use_container_width=True)
                plt.close(fig_u)
                u1, u2, u3 = st.columns(3)
                u1.metric("Confidence Score", f"{conf['confidence_score']:.3f}")
                u2.metric("Cloud Region Uncertainty", f"{conf['cloud_region_uncertainty']:.4f}")
                u3.metric("Clear Region Uncertainty", f"{conf['clear_region_uncertainty']:.4f}")
            except Exception as e:
                st.warning(f"Uncertainty skipped: {e}")

        if show_gradcam:
            try:
                fig_g = generate_gradcam_figure(cloudy, mask, primary_pred, models[primary_type], device)
                st.pyplot(fig_g, use_container_width=True)
                plt.close(fig_g)
            except Exception as e:
                st.warning(f"GradCAM skipped: {e}")

    st.markdown('<div class="section-title">💾 Step 6 — Download Outputs</div>', unsafe_allow_html=True)
    dl_cols = st.columns(4 if geo_meta is not None else 3)
    dl_cols[0].download_button(
        "⬇️ Reconstructed PNG",
        data=array_to_png_bytes(primary_pred),
        file_name=f"cloud_removed_{primary_type}.png",
        mime="image/png",
        type="primary",
    )
    dl_cols[1].download_button(
        "⬇️ Cloud Mask PNG",
        data=array_to_png_bytes(np.stack([mask, mask, mask], axis=0)),
        file_name="cloud_mask.png",
        mime="image/png",
    )
    dl_cols[2].download_button(
        "⬇️ Diagnostics JSON",
        data=json.dumps(metrics_export, indent=2),
        file_name="metrics.json",
        mime="application/json",
    )
    if geo_meta is not None:
        dl_cols[3].download_button(
            "⬇️ Georeferenced GeoTIFF",
            data=array_to_geotiff_bytes(primary_pred, geo_meta),
            file_name=f"cloud_removed_{primary_type}.tif",
            mime="image/tiff",
        )


if __name__ == "__main__":
    main()
