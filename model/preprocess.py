"""Image loading, validation and preprocessing shared by training and inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

import config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class InvalidImageError(ValueError):
    """Raised when an image cannot be read or fails validation."""


def validate_and_open(path: str | Path) -> Image.Image:
    """Open an image from disk, verify it is not corrupted, and return an RGB PIL image."""
    path = Path(path)
    try:
        with Image.open(path) as probe:
            probe.verify()  # detects truncated / corrupted files
        img = Image.open(path)
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("The file is not a valid or readable image.") from exc

    if img.format not in ("JPEG", "PNG"):
        raise InvalidImageError("Unsupported image content. Only JPG, JPEG and PNG are allowed.")
    w, h = img.size
    if w * h > config.MAX_IMAGE_PIXELS:
        raise InvalidImageError("Image resolution is too large.")
    if min(w, h) < config.MIN_IMAGE_SIDE:
        raise InvalidImageError(f"Image is too small (minimum side {config.MIN_IMAGE_SIDE}px).")
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def pil_to_tensor(img: Image.Image, size: int = config.IMAGE_SIZE) -> torch.Tensor:
    """Resize to size x size, scale to [0,1], ImageNet-normalise. Returns (3, H, W)."""
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def load_tensor(path: str | Path, size: int = config.IMAGE_SIZE) -> torch.Tensor:
    return pil_to_tensor(validate_and_open(path), size)
