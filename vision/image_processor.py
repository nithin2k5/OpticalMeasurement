"""Low-level image-processing primitives shared by the detectors.

All functions are pure (no global state) and operate on NumPy arrays so they
can be unit-tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


class ImageError(ValueError):
    """Raised when an input image is missing or unusable."""


@dataclass(frozen=True)
class ProcessingParams:
    """Image-processing parameters (mirrors ``processing`` in measurement_config.json)."""

    blur_kernel: int = 5
    threshold_mode: str = "otsu"          # otsu | adaptive | fixed
    fixed_threshold: int = 128
    adaptive_block_size: int = 51
    adaptive_c: float = 5.0
    morph_kernel: int = 5
    canny_low: float = 20.0
    canny_high: float = 60.0
    cable_polarity: str = "dark"          # dark | light (cable relative to background)
    cable_min_area_px: float = 5000.0
    cable_min_aspect: float = 4.0
    axis_mode: str = "auto"               # auto | fixed
    fixed_axis_angle_deg: float = 0.0
    band_fraction: float = 0.7
    min_edge_strength: float = 8.0
    min_uniqueness: float = 0.25
    min_confidence: float = 0.5
    blob_min_area_px: float = 200.0
    blob_min_contrast: float = 30.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProcessingParams":
        known = {f: data[f] for f in cls.__dataclass_fields__ if f in data}
        return cls(**known)


def validate_image(image: np.ndarray | None) -> np.ndarray:
    """Ensure ``image`` is a non-empty 8-bit grayscale or BGR image."""
    if image is None:
        raise ImageError("No image available")
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageError("Image is empty")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise ImageError(f"Unsupported image shape {image.shape}")
    if image.dtype != np.uint8:
        raise ImageError(f"Unsupported image depth {image.dtype} (expected uint8)")
    if min(image.shape[:2]) < 16:
        raise ImageError(f"Image too small ({image.shape[1]}x{image.shape[0]})")
    return image


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA/single-channel image to single-channel grayscale."""
    image = validate_image(image)
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert any supported image to 3-channel BGR (for drawing overlays)."""
    image = validate_image(image)
    if image.ndim == 2 or image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _odd(value: int, minimum: int = 1) -> int:
    value = max(int(value), minimum)
    return value if value % 2 == 1 else value + 1


def gaussian_blur(gray: np.ndarray, kernel: int) -> np.ndarray:
    """Gaussian blur with an odd kernel size; ``kernel <= 1`` returns the input."""
    if kernel <= 1:
        return gray
    k = _odd(kernel)
    return cv2.GaussianBlur(gray, (k, k), 0)


def threshold(gray: np.ndarray, params: ProcessingParams, *, foreground_dark: bool) -> np.ndarray:
    """Binarise ``gray`` so that the foreground (cable/marker) becomes 255.

    ``foreground_dark`` selects whether the object of interest is darker than
    its surroundings (inverted thresholding) or brighter.
    """
    inv = cv2.THRESH_BINARY_INV if foreground_dark else cv2.THRESH_BINARY
    if params.threshold_mode == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, inv | cv2.THRESH_OTSU)
    elif params.threshold_mode == "adaptive":
        block = _odd(params.adaptive_block_size, 3)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, inv,
                                       block, params.adaptive_c)
    elif params.threshold_mode == "fixed":
        _, binary = cv2.threshold(gray, params.fixed_threshold, 255, inv)
    else:
        raise ValueError(f"Unknown threshold mode {params.threshold_mode!r}")
    return binary


def morphology_clean(binary: np.ndarray, kernel: int) -> np.ndarray:
    """Opening (remove specks) followed by closing (fill small gaps)."""
    if kernel <= 1:
        return binary
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(kernel), int(kernel)))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)


def canny_edges(gray: np.ndarray, params: ProcessingParams) -> np.ndarray:
    """Canny edge map using the configured hysteresis thresholds."""
    return cv2.Canny(gray, params.canny_low, params.canny_high, L2gradient=True)


def sobel_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (Gx, Gy) Sobel gradients as float32, normalised to grey levels/pixel."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return gx, gy


def clip_roi(roi: tuple[int, int, int, int] | list[int], shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Clip an (x, y, w, h) ROI to the image bounds. Raises if nothing remains."""
    x, y, w, h = (int(v) for v in roi)
    img_h, img_w = shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img_w, x + w), min(img_h, y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ImageError(f"ROI {list(roi)} lies outside the {img_w}x{img_h} image")
    return x0, y0, x1 - x0, y1 - y0


@dataclass
class PreprocessedImage:
    """Intermediate products computed once per frame and shared by detectors."""

    gray: np.ndarray
    blurred: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    edges: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.gray.shape[:2]


def preprocess(image: np.ndarray, params: ProcessingParams) -> PreprocessedImage:
    """Run the common preprocessing chain (gray → blur → gradients → Canny)."""
    gray = to_gray(image)
    blurred = gaussian_blur(gray, params.blur_kernel)
    gx, gy = sobel_gradients(blurred)
    edges = canny_edges(blurred, params)
    return PreprocessedImage(gray=gray, blurred=blurred, gx=gx, gy=gy, edges=edges)
