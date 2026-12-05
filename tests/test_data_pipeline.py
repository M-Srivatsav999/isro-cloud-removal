import h5py
import numpy as np
import pytest

from src.data.preprocessing import IncrementalHDF5Writer, split_dataset
from src.data.sentinel2_loader import (
    derive_cloud_mask_from_pair,
    extract_lissiv_equivalent_bands,
    normalize_lissiv_10bit,
    normalize_sentinel1_sar,
    normalize_sentinel2_optical,
)
from src.data.synthetic_clouds import CloudSimulator
from src.utils.geospatial import (
    compute_ndvi,
    compute_ndwi,
    normalize_image,
    reconstruct_from_tiles,
    tile_image,
)


def test_tile_and_reconstruct_full_coverage():
    # Non-divisible size + smaller-than-patch size
    for shape in [(3, 311, 287), (3, 180, 200)]:
        img = np.random.rand(*shape).astype(np.float32)
        patches, positions = tile_image(img, patch_size=256, overlap=32)
        assert len(patches) >= 1
        rec = reconstruct_from_tiles(patches, positions, shape, patch_size=256, overlap=32, smooth_blend=True)
        assert rec.shape == shape
        assert np.allclose(rec, img, atol=1e-5)


def test_normalize_image_handles_constant_band_and_ndvi():
    arr = np.zeros((3, 32, 32), dtype=np.float32)
    arr[2] = 0.8  # constant NIR band
    arr[1] = np.linspace(0.0, 0.5, 32 * 32).reshape(32, 32)
    norm = normalize_image(arr, method="minmax", clip_percentile=2.0)
    assert np.isfinite(norm).all()
    assert norm[0].max() == 0.0

    img = np.zeros((3, 16, 16), dtype=np.float32)
    img[0] = 0.2
    img[1] = 0.1
    img[2] = 0.7
    ndvi = compute_ndvi(img)
    ndwi = compute_ndwi(img)
    assert ndvi.mean() > 0.7
    assert ndwi.mean() < -0.5


def test_cloud_simulator_and_aux_modalities():
    sim = CloudSimulator(seed=123)
    clear = np.random.rand(3, 128, 128).astype(np.float32)
    cloudy, mask, out_clear = sim.generate_sample(clear, cloud_fraction=0.35)
    assert cloudy.shape == (3, 128, 128)
    assert mask.shape == (1, 128, 128)
    assert np.allclose(out_clear, clear)
    assert 0.0 <= cloudy.min() and cloudy.max() <= 1.0

    aux = sim.simulate_auxiliary_modalities(clear)
    assert aux["sar"].shape == (2, 128, 128)
    assert aux["temporal"].shape == (3, 128, 128)


def test_incremental_hdf5_writer_and_scene_split(tmp_path):
    h5_path = str(tmp_path / "full.h5")
    with IncrementalHDF5Writer(h5_path, patch_size=64, flush_every=3, include_aux=True) as writer:
        for i in range(10):
            cloudy = np.random.rand(3, 64, 64).astype(np.float32)
            clear = np.random.rand(3, 64, 64).astype(np.float32)
            mask = (np.random.rand(1, 64, 64) > 0.5).astype(np.float32)
            sar = np.random.rand(2, 64, 64).astype(np.float32)
            temporal = np.random.rand(3, 64, 64).astype(np.float32)
            writer.add(cloudy, clear, mask, scene_id=i // 2, sar=sar, temporal=temporal)

    with h5py.File(h5_path, "r") as f:
        assert f["cloudy"].shape == (10, 3, 64, 64)
        assert f["sar"].shape == (10, 2, 64, 64)
        assert f.attrs["n_samples"] == 10

    splits = split_dataset(h5_path, str(tmp_path / "splits"), chunk_size=2, group_by_scene=True)
    scene_sets = {}
    total = 0
    for name, path in splits.items():
        with h5py.File(path, "r") as f:
            total += f["cloudy"].shape[0]
            scene_sets[name] = set(f["scene_id"][:].tolist())

    assert total == 10
    # Verify zero scene leakage across train/val/test
    assert scene_sets["train"].isdisjoint(scene_sets["val"])
    assert scene_sets["train"].isdisjoint(scene_sets["test"])
    assert scene_sets["val"].isdisjoint(scene_sets["test"])


def test_sentinel2_sar_and_lissiv_normalization():
    s2_13 = np.random.uniform(0, 5000, size=(13, 32, 32)).astype(np.float32)
    bands3 = extract_lissiv_equivalent_bands(s2_13)
    assert bands3.shape == (3, 32, 32)
    s2_norm = normalize_sentinel2_optical(bands3)
    assert 0.0 <= s2_norm.min() and s2_norm.max() <= 1.0

    sar_db = np.random.uniform(-25.0, 0.0, size=(2, 32, 32)).astype(np.float32)
    sar_norm = normalize_sentinel1_sar(sar_db)
    assert sar_norm.shape == (2, 32, 32)
    assert 0.0 <= sar_norm.min() and sar_norm.max() <= 1.0

    liss_10bit = np.random.uniform(0, 1023, size=(3, 32, 32)).astype(np.float32)
    liss_norm = normalize_lissiv_10bit(liss_10bit)
    assert 0.0 <= liss_norm.min() and liss_norm.max() <= 1.0

    clear = np.full((3, 64, 64), 0.2, dtype=np.float32)
    cloudy = clear.copy()
    cloudy[:, 10:30, 10:30] = 0.9
    pair_mask = derive_cloud_mask_from_pair(cloudy, clear)
    assert pair_mask.shape == (1, 64, 64)
    assert pair_mask[0, 15:25, 15:25].mean() > 0.8
