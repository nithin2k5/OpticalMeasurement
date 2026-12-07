"""Shared pytest fixtures.

Detection and measurement tests use SYNTHETIC images from
``tools.sample_generator`` whose exact ground truth is known. They check the
algorithms. They do not establish real-world accuracy (see docs/VALIDATION.md).
"""

from __future__ import annotations

import copy
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration.calibration_manager import CalibrationLimits, CalibrationStatus, evaluate_calibration  # noqa: E402
from calibration.calibrator import Calibration  # noqa: E402
from core.config_manager import DEFAULT_MEASUREMENT_CONFIG  # noqa: E402
from tools.sample_generator import CableScene, render_cable  # noqa: E402

MM_PER_PX = 0.1


@lru_cache(maxsize=32)
def _render_cached(**kwargs):
    return render_cable(CableScene(**kwargs))


def render(**kwargs):
    """Render (and cache) a synthetic cable image; returns (image, truth)."""
    img, truth = _render_cached(**kwargs)
    return img.copy(), truth


@pytest.fixture
def scale_calibration() -> Calibration:
    return Calibration(method="two_point", mm_per_px=MM_PER_PX, image_size=(1920, 1080), rms_error_mm=0.01,
                       created_at=datetime.now().isoformat(timespec="seconds"), version=1)


@pytest.fixture
def valid_status(scale_calibration) -> CalibrationStatus:
    status = evaluate_calibration(scale_calibration, CalibrationLimits(), (1920, 1080))
    assert status.is_valid, status.message
    return status


@pytest.fixture
def measurement_config() -> dict:
    """Default config with explicit edge polarities matching the synthetic scene."""
    cfg = copy.deepcopy(DEFAULT_MEASUREMENT_CONFIG)
    cfg["references"]["R1"]["polarity"] = "falling"
    cfg["references"]["R2"]["polarity"] = "rising"
    cfg["references"]["R3"]["polarity"] = "rising"
    return cfg
