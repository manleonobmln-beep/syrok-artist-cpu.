"""Post-generation checks: the bytes must be a real, decodable, non-degenerate image."""
import io
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

FORMAT_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}

MIN_GRAY_STD = 8.0        # flat/one-colour images have std ~0
MIN_DYNAMIC_RANGE = 40    # p99 - p1 of gray levels
MIN_UNIQUE_COLORS = 256
MIN_NEIGHBOR_CORR = 0.6   # white noise ~0, photos/paintings > 0.9


class ImageValidationError(Exception):
    pass


def validate_image(
    data: bytes,
    expected_format: str,
    expected_size: Optional[Tuple[int, int]] = None,
) -> Dict:
    expected_format = expected_format.upper()
    if not data:
        raise ImageValidationError("empty image payload")

    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise ImageValidationError(f"image does not decode: {exc}")

    if img.format != expected_format:
        raise ImageValidationError(f"format is {img.format}, expected {expected_format}")
    if expected_size and img.size != tuple(expected_size):
        raise ImageValidationError(f"size is {img.size}, expected {tuple(expected_size)}")

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    gray = rgb.mean(axis=2)
    std = float(gray.std())
    lo, hi = np.percentile(gray, [1, 99])
    dyn = float(hi - lo)
    unique_colors = int(len(np.unique(rgb.reshape(-1, 3).astype(np.uint8), axis=0)))

    a, b = gray[:, :-1].ravel(), gray[:, 1:].ravel()
    if a.std() < 1e-6 or b.std() < 1e-6:
        corr = 0.0
    else:
        corr = float(np.corrcoef(a, b)[0, 1])

    metrics = {
        "format": img.format,
        "mime_type": FORMAT_MIME.get(img.format, "application/octet-stream"),
        "width": img.size[0],
        "height": img.size[1],
        "bytes": len(data),
        "gray_std": round(std, 2),
        "dynamic_range": round(dyn, 1),
        "unique_colors": unique_colors,
        "neighbor_correlation": round(corr, 3),
        "mean_rgb": [round(float(v), 1) for v in rgb.reshape(-1, 3).mean(axis=0)],
    }

    if not np.isfinite(rgb).all():
        raise ImageValidationError("image contains invalid pixel values")
    if std < MIN_GRAY_STD or dyn < MIN_DYNAMIC_RANGE:
        raise ImageValidationError(f"image is flat or near-uniform (std={std:.1f}, range={dyn:.0f})")
    if unique_colors < MIN_UNIQUE_COLORS:
        raise ImageValidationError(f"image has too few distinct colours ({unique_colors})")
    if corr < MIN_NEIGHBOR_CORR:
        raise ImageValidationError(
            f"image looks like random noise (neighbour-pixel correlation {corr:.2f} < {MIN_NEIGHBOR_CORR})"
        )
    metrics["passed"] = True
    return metrics


def images_differ(a: bytes, b: bytes) -> float:
    """Mean absolute pixel difference (0-255) between two images, resized to a common size."""
    ia = Image.open(io.BytesIO(a)).convert("RGB").resize((128, 128))
    ib = Image.open(io.BytesIO(b)).convert("RGB").resize((128, 128))
    return float(np.abs(np.asarray(ia, np.float32) - np.asarray(ib, np.float32)).mean())
