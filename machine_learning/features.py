from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps


def lightweight(image):
    """Spatial colour plus edge direction, without external weights."""
    rgb = ImageOps.fit(image.convert("RGB"), (64, 64))
    small = np.asarray(rgb.resize((8, 8)), dtype=np.float32) / 255.
    pixels = np.asarray(rgb, dtype=np.float32) / 255.
    hist = np.histogramdd(pixels.reshape(-1, 3), bins=6,
                          range=[(0, 1)] * 3)[0].ravel()
    dy, dx = np.gradient(pixels.mean(axis=2))
    edges = np.histogram(np.arctan2(dy, dx), bins=12, range=(-np.pi, np.pi),
                         weights=np.hypot(dx, dy))[0]
    parts = [(1 - small).ravel(), np.sqrt(hist), edges]
    return np.concatenate([v / max(np.linalg.norm(v), 1e-8) for v in parts]).astype("float32")


@lru_cache(maxsize=1)
def resnet():
    from tensorflow.keras.applications import ResNet50
    return ResNet50(weights="imagenet", include_top=False, pooling="avg")


def features(image, mode):
    if mode == "quick":
        return lightweight(image)
    if mode != "resnet50":
        raise ValueError("Unknown encoder")
    from tensorflow.keras.applications.resnet50 import preprocess_input
    array = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)
    return resnet()(preprocess_input(array[None].copy()), training=False).numpy()[0]


def encode(items, mode):
    for item in items:
        with Image.open(item["path"]) as image:
            yield features(ImageOps.exif_transpose(image), mode)
