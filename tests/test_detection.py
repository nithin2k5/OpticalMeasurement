"""Detection of P1, P2, P3 on rendered parts with exact ground truth, and on
the supplied reference photograph."""
from pathlib import Path

import numpy as np
import pytest

from core.calibration import CalibrationData
from core.config import AppSettings
from core.image_processor import ImageLoadError, load_image
from core.measurement_engine import MeasurementEngine
from tests.conftest import part, scene
from tests.synthetic import render

DATA = Path(__file__).parent / "data"


def run(p, s, settings=None):
    img, truth = render(p, s)
    res = MeasurementEngine(settings or AppSettings(), CalibrationData()).inspect(img, "test")
    return res, truth


def errors_along_axis(res, truth):
    return {k: float(np.dot(np.asarray(res.points[k]) - truth[k], truth["u"])) for k in ("P1", "P2", "P3")}


ACCEPT_CASES = {
    "nominal": (part(), scene()),
    "rotated +4 deg": (part(), scene(angle_deg=4.0)),
    "rotated -3 deg": (part(), scene(angle_deg=-3.0, seed=11)),
    "cap same grey as foam": (part(cap_level=95.0), scene(seed=5)),
    "black cap": (part(cap_level=30.0), scene(seed=6)),
    "dim lighting": (part(), scene(brightness=0.55, seed=7)),
    "bright lighting": (part(), scene(brightness=1.3, seed=8)),
    "fixture across conduit": (part(), scene(occluders=[(375, 0, 388, 300, 40.0)])),
    "shifted position": (part(), scene(center=(420.0, 140.0), seed=9)),
    "different lengths": (part(cap_px=150.0, foam_px=300.0), scene(seed=12)),
}


@pytest.mark.parametrize("name", list(ACCEPT_CASES))
def test_boundaries_found_accurately(name):
    p, s = ACCEPT_CASES[name]
    res, truth = run(p, s)
    assert res.accepted, res.errors
    err = errors_along_axis(res, truth)
    assert all(abs(e) <= 0.75 for e in err.values()), err
    assert res.confidence >= 0.8
    # lengths in px (no calibration -> INVALID, but the px values are reported)
    assert res.cap_px == pytest.approx(p.cap_px, abs=1.0)
    assert res.foam_px == pytest.approx(p.foam_px, abs=1.0)


def test_axis_follows_component_not_image_rows():
    res, truth = run(part(), scene(angle_deg=4.0))
    assert res.details["tilt_deg"] == pytest.approx(4.0, abs=0.2)
    d = res.axis.u
    assert abs(float(np.dot(d, truth["u"]))) == pytest.approx(1.0, abs=1e-4)


def test_cap_on_the_right_with_expected_angle_180():
    s = AppSettings()
    s.detection.expected_angle_deg = 180.0
    res, truth = run(part(), scene(angle_deg=180.0, seed=13), s)
    assert res.accepted, res.errors
    err = errors_along_axis(res, truth)
    assert all(abs(e) <= 0.75 for e in err.values()), err


@pytest.mark.parametrize("name, p, s, expected", [
    ("blurred", part(), scene(blur_sigma=4.0), "blurry"),
    ("foam end obstructed", part(), scene(occluders=[(560, 90, 760, 210, 60.0)]), "obstructed"),
    ("excessively tilted", part(), scene(angle_deg=20.0), "tilted"),
])
def test_rejected_with_reason(name, p, s, expected):
    res, _ = run(p, s)
    assert not res.accepted
    assert res.overall.value == "INVALID"
    assert res.cap_mm is None and res.foam_mm is None
    assert any(expected in e for e in res.errors), res.errors


def test_no_component_is_invalid():
    res, _ = run(part(r_cap=0, r_foam=0, r_conduit=0, r_wire=0), scene())
    assert not res.accepted
    assert res.overall.value == "INVALID"


def test_low_contrast_cap_is_never_accepted_with_a_wrong_tip():
    """Cap nearly the background's grey: either measured correctly or rejected."""
    for seed, angle in ((3, -4.0), (10, 0.0), (14, 2.0)):
        res, truth = run(part(cap_level=170.0), scene(seed=seed, angle_deg=angle))
        if res.accepted:
            assert abs(errors_along_axis(res, truth)["P1"]) <= 1.0, (seed, res.points)


def test_uploaded_and_camera_images_share_the_pipeline():
    img, _ = render(part(), scene())
    engine = MeasurementEngine(AppSettings(), CalibrationData())
    a, b = engine.inspect(img, "file.png"), engine.inspect(img.copy(), "camera 0")
    assert a.points == b.points


def test_reference_photograph():
    """The supplied photo (877 px wide, annotated by hand). P1 and P3 agree with
    the hand-drawn lines; P2 lies a few px before the line, where the foam's
    tapered start meets the steel plate's edge and a yellow tape mark."""
    img = load_image(DATA / "reference_annotated.png")
    s = AppSettings()
    s.detection.roi = [0.1, 0.4, 0.6, 0.55]
    s.detection.max_half_width_px = 15
    res = MeasurementEngine(s, CalibrationData()).inspect(img, "reference")
    assert res.accepted, res.errors
    x = {k: v[0] for k, v in res.points.items()}
    assert x["P1"] == pytest.approx(133, abs=4)
    assert x["P2"] == pytest.approx(300, abs=9)
    assert x["P3"] == pytest.approx(376, abs=3)
    assert res.details["tilt_deg"] == pytest.approx(-1.9, abs=0.5)


def _machine_photo(roi):
    img = load_image(DATA / "machine_eyelet_bent.png")
    s = AppSettings()
    s.detection.roi = roi
    return MeasurementEngine(s, CalibrationData()).inspect(img, "machine")


@pytest.mark.parametrize("roi", [[0.0, 0.42, 0.6, 0.62],  # includes the eyelet terminal beyond the cap
                                 [0.03, 0.45, 0.55, 0.58]])
def test_machine_photo_bent_cable_with_eyelet(roi):
    """Second supplied photo (1599x899): the cable bends by a few degrees between
    cap and foam, and a ring terminal lies beyond the cap on the bare wire.
    P1 is the black cap's tip (x~119 as marked by the operator), not the
    eyelet; P2/P3 are the foam's ends."""
    res = _machine_photo(roi)
    assert res.accepted, res.errors
    x = {k: v[0] for k, v in res.points.items()}
    assert x["P1"] == pytest.approx(121, abs=4)
    assert x["P2"] == pytest.approx(377, abs=3)  # middle of the slanted foam face
    assert x["P3"] == pytest.approx(749.5, abs=4)
    assert res.axis.bend is not None


def test_machine_photo_full_frame_is_never_accepted_wrong():
    """Whole machine in view: the cap is lost among the fixture blocks. The
    result may be rejected, but if accepted the points must be right."""
    res = _machine_photo([0.0, 0.0, 1.0, 1.0])
    if res.accepted:
        x = {k: v[0] for k, v in res.points.items()}
        assert x["P1"] == pytest.approx(121, abs=4)
        assert x["P2"] == pytest.approx(377, abs=3)  # middle of the slanted foam face
        assert x["P3"] == pytest.approx(749.5, abs=4)


def test_corrupted_and_unsupported_files(tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image at all")
    with pytest.raises(ImageLoadError, match="corrupted"):
        load_image(bad)
    with pytest.raises(ImageLoadError, match="Unsupported"):
        load_image(tmp_path / "scan.tiff")
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    with pytest.raises(ImageLoadError, match="empty"):
        load_image(empty)
    with pytest.raises(ImageLoadError, match="not found"):
        load_image(tmp_path / "missing.bmp")


def test_tiny_or_empty_image_is_invalid():
    engine = MeasurementEngine(AppSettings(), CalibrationData())
    assert engine.inspect(np.zeros((20, 20, 3), np.uint8)).overall.value == "INVALID"
    assert engine.inspect(np.zeros((0, 0, 3), np.uint8)).overall.value == "INVALID"
