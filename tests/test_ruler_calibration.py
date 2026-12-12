import numpy as np
import pytest

from calibration.calibrator import CalibrationError
from tools.ruler_calibration import calibrate_from_ruler


def _ruler(xs: np.ndarray, hidden=(), width: int = 1400, long_ticks: bool = True) -> np.ndarray:
    """Bright strip with dark anti-aliased ticks at ``xs`` (tick i = i mm).

    Ticks grow up from the bottom edge (row 50): 10 px for 1 mm, 20 px for
    5 mm and 28 px for 10 mm, as on a steel rule.
    """
    img = np.full((70, width), 200.0)
    cols = np.arange(width, dtype=np.float64)
    for i, x in enumerate(xs):
        if i in hidden:
            continue
        length = 10
        if long_ticks and i % 10 == 0:
            length = 28
        elif long_ticks and i % 5 == 0:
            length = 20
        img[50 - length:50] -= 120.0 * np.clip(1.0 - np.abs(cols - x), 0.0, 1.0)
    return img.clip(0, 255).astype(np.uint8)


BAND = (42, 48)


def test_uniform_ruler_scale_recovered():
    xs = 40 + 4.4 * np.arange(200)
    cal, fit = calibrate_from_ruler(_ruler(xs, hidden={5, 77, 150}), BAND, (30, 930), (10, 180))
    assert fit.anchored
    assert cal.mm_per_px == pytest.approx(1 / 4.4, rel=1e-3)
    assert fit.uniform_max_dev_px < 0.3
    assert cal.details["known_length_mm"] == 170.0


@pytest.mark.parametrize("long_ticks", [True, False])
def test_long_gap_on_varying_scale_counted_correctly(long_ticks):
    # Pitch shrinks 4.55 -> 4.25 px/mm (like a tilted camera) and 17 ticks
    # in the middle are hidden, as by glare on the ruler.
    i = np.arange(290)
    xs = 40 + 4.55 * i - 0.00052 * i ** 2
    img = _ruler(xs, hidden=set(range(110, 127)), long_ticks=long_ticks)
    cal, fit = calibrate_from_ruler(img, BAND, (30, 1350), (10, 280))
    assert fit.anchored is long_ticks
    assert int(fit.indices[-1]) == 289
    assert cal.mm_per_px == pytest.approx(270 / (xs[280] - xs[10]), rel=1e-3)


def test_spurious_marks_between_ticks_ignored():
    # Digit strokes printed between graduations must not shift the numbering.
    i = np.arange(200)
    xs = 40 + 4.4 * i
    img = _ruler(xs).astype(np.float64)
    cols = np.arange(img.shape[1], dtype=np.float64)
    for x in xs[[20, 21, 60, 61, 62, 140]] + 2.2:
        img[38:50] -= 120.0 * np.clip(1.0 - np.abs(cols - x), 0.0, 1.0)
    img = img.clip(0, 255).astype(np.uint8)
    cal, fit = calibrate_from_ruler(img, BAND, (30, 930), (10, 180))
    assert int(fit.indices[-1]) == 199
    assert cal.mm_per_px == pytest.approx(1 / 4.4, rel=1e-3)


def test_ticks_out_of_range_rejected():
    xs = 40 + 4.4 * np.arange(200)
    with pytest.raises(CalibrationError):
        calibrate_from_ruler(_ruler(xs), BAND, (30, 930), (10, 500))
