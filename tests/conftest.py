import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.calibration import CalibrationData  # noqa: E402
from core.config import AppSettings  # noqa: E402
from tests.synthetic import Part, Scene  # noqa: E402

# A compact part and scene keep rendering fast while keeping realistic proportions.
SMALL_PART = dict(cap_px=190.0, foam_px=230.0, cap_section_px=60.0, r_cap=10.0, r_conduit=6.0, r_foam=13.0,
                  r_wire=1.5)
SMALL_SCENE = dict(size=(900, 300), center=(450.0, 150.0))


def part(**kw) -> Part:
    return Part(**{**SMALL_PART, **kw})


def scene(**kw) -> Scene:
    return Scene(**{**SMALL_SCENE, **kw})


@pytest.fixture
def settings() -> AppSettings:
    s = AppSettings()
    s.tolerances.cap_min_mm, s.tolerances.cap_max_mm = 18.0, 20.0
    s.tolerances.foam_min_mm, s.tolerances.foam_max_mm = 22.0, 24.0
    return s


@pytest.fixture
def calibration() -> CalibrationData:
    """0.1 mm/px at the small scene's resolution: A = 19.0 mm, B = 23.0 mm."""
    return CalibrationData(calibration_id="CAL-TEST", method="two_point", mm_per_pixel=0.1,
                           image_size=[900, 300])
