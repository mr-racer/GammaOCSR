"""Remote Celery / FastAPI serving helpers for GammaOCSR.

Wire-compatible with `molscribe.remote` / `rxnscribe.molscribe_client.CeleryMolScribe`:
accepts a list of base64-encoded PNG/JPEG images and returns the list from `predict_images`.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def encode_image(image) -> str:
    """RGB numpy array or PIL.Image -> base64 PNG (lossless)."""
    if isinstance(image, np.ndarray):
        pil_img = Image.fromarray(np.ascontiguousarray(image).astype(np.uint8)).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        pil_img = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_image(data: str) -> np.ndarray:
    """base64 PNG/JPEG -> RGB uint8 numpy array."""
    raw = base64.b64decode(data)
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def predict_encoded(model, encoded_images, batch_size=32, return_atoms_bonds=False, return_confidence=False):
    """Decode base64 images and call `model.predict_images(...)`."""
    images = [decode_image(data) for data in encoded_images]
    if not images:
        return []
    return _to_builtin(
        model.predict_images(
            images,
            batch_size=batch_size,
            return_atoms_bonds=return_atoms_bonds,
            return_confidence=return_confidence,
        )
    )


def register_celery_task(app, get_model, name="molscribe.predict_batch", **task_options):
    """Register the Celery batch task consumed by `rxnscribe.molscribe_client.CeleryMolScribe`."""

    @app.task(name=name, **task_options)
    def predict_batch(encoded_images, batch_size=32, return_atoms_bonds=False, return_confidence=False):
        return predict_encoded(get_model(), encoded_images, batch_size, return_atoms_bonds, return_confidence)

    return predict_batch
