import io
import os
import pytest
import numpy as np
from fastapi import HTTPException
from PIL import Image

from api.main import app, model_registry
from api.routers import health as health_router
from api.routers import inference as inference_router
from src.models.factory import build_model


def _run_coro_sync(coro):
    """Drive a coroutine to completion without creating an asyncio socketpair."""
    try:
        while True:
            coro.send(None)
    except StopIteration as e:
        return e.value


class _DummyUpload:
    def __init__(self, filename: str, content: bytes):
        self.filename = filename
        self._content = content

    async def read(self) -> bytes:
        return self._content


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    arr = (np.random.rand(height, width, 3) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_api_routes_and_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(inference_router, "OUTPUT_DIR", str(tmp_path))
    model_registry["cloud_mask"] = build_model("cloud_mask", features=[16, 32, 64, 128])
    model_registry["baseline"] = build_model("baseline", features=[16, 32, 64, 128])

    # Health check
    health_resp = _run_coro_sync(health_router.health_check())
    assert health_resp.status == "ok"
    assert health_resp.models_loaded["cloud_mask"] is True
    assert health_resp.models_loaded["baseline"] is True

    # Inference with optional ground-truth reference
    png_bytes = _make_png_bytes()
    ref_bytes = _make_png_bytes()
    inf_resp = _run_coro_sync(
        inference_router.remove_clouds(
            file=_DummyUpload("cloudy.png", png_bytes),
            reference_file=_DummyUpload("clear.png", ref_bytes),
            model_type="baseline",
            mask_threshold=0.5,
            use_spectral_blend=True,
            return_mask=True,
        )
    )
    assert inf_resp.status == "success"
    assert inf_resp.checkpoint_loaded is True
    assert inf_resp.metrics is not None
    assert inf_resp.metrics.psnr is not None
    assert os.path.exists(tmp_path / inf_resp.output_filename)
    assert os.path.exists(tmp_path / inf_resp.mask_filename)

    # Download & list outputs
    dl_resp = _run_coro_sync(inference_router.download_file(inf_resp.output_filename))
    assert dl_resp.media_type == "image/png"

    listed = _run_coro_sync(inference_router.list_outputs())
    assert listed["count"] == 2

    # Invalid extension -> 400
    with pytest.raises(HTTPException) as exc:
        _run_coro_sync(
            inference_router.remove_clouds(
                file=_DummyUpload("bad.txt", b"hello"),
                reference_file=None,
                model_type="baseline",
                mask_threshold=0.5,
                use_spectral_blend=True,
                return_mask=True,
            )
        )
    assert exc.value.status_code == 400

    # OpenAPI schema builds cleanly
    schema = app.openapi()
    assert "/inference/remove-clouds" in schema["paths"]
