import numpy as np
import pytest

from calibration.calibrator import CalibrationError
from tools.ruler_calibration import calibrate_from_ruler


def _ruler(px_per_mm: float, n_ticks: int = 200, x_start: float = 40.0,
           missing: tuple[int, ...] = (), width: int = 1000, height: int = 60) -> np.ndarray:
    """Bright strip with dark 1-px-wide (anti-aliased) ticks every 1 mm."""
    img = np.full((height, width), 200.0)
    cols = np.arange(width, dtype=np.float64)
    for i in range(n_ticks):
        if i in missing:
            continue
        x = x_start + i * px_per_mm
        img[20:40] -= 120.0 * np.clip(1.0 - np.abs(cols - x), 0.0, 1.0)
    return img.clip(0, 255).astype(np.uint8)


def test_uniform_ruler_scale_recovered():
    img = _ruler(4.4, missing=(5, 77, 150))
    cal, fit = calibrate_from_ruler(img, (25, 35), (30, 930), (10, 180))
    assert cal.mm_per_px == pytest.approx(1 / 4.4, rel=1e-3)
    assert fit.uniform_max_dev_px < 0.3
    assert cal.details["known_length_mm"] == 170.0


def test_ticks_out_of_range_rejected():
    img = _ruler(4.4)
    with pytest.raises(CalibrationError):
        calibrate_from_ruler(img, (25, 35), (30, 930), (10, 500))
