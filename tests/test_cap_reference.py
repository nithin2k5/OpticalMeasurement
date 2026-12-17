"""Taught cap ("Teach cap"): the cap is located by its appearance."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.calibration import CalibrationData
from core.cap_reference import CapReference, cut_reference, encode_reference
from core.config import AppSettings, DetectionSettings
from core.image_processor import load_image
from core.measurement_engine import MeasurementEngine
from tests.conftest import part, scene
from tests.synthetic import render

DATA = Path(__file__).parent / "data"


def taught_settings(image, rect) -> AppSettings:
    s = AppSettings()
    s.detection.cap_reference = encode_reference(cut_reference(image, rect))
    s.detection.cap_reference_width = image.shape[1]
    return s


def synthetic_teacher():
    p = part()
    img, truth = render(p, scene())
    x, y = truth["P1"]
    r = p.r_cap + 3
    return taught_settings(img, (x, y - r, x + p.cap_section_px, y + r))


CASES = {
    "same scene": scene(),
    "shifted": scene(center=(410.0, 135.0), seed=21),
    "rotated +3 deg": scene(angle_deg=3.0, seed=22),
    "dim": scene(brightness=0.6, seed=23),
    "fixture across conduit": scene(occluders=[(375, 0, 388, 300, 40.0)], seed=24),
}


@pytest.mark.parametrize("name", list(CASES))
def test_taught_cap_on_synthetic_parts(name):
    s = synthetic_teacher()
    img, truth = render(part(), CASES[name])
    res = MeasurementEngine(s, CalibrationData()).inspect(img, name)
    assert res.accepted, res.errors
    assert res.details["cap_match_score"] > 0.8
    for k in ("P1", "P2", "P3"):
        err = float(np.dot(np.asarray(res.points[k]) - truth[k], truth["u"]))
        assert abs(err) <= 0.75, (k, err)


def test_cap_missing_is_invalid_not_guessed():
    s = synthetic_teacher()
    # Hide the cap section behind a plate: the best match is then poor.
    img, truth = render(part(), scene(occluders=[(0, 0, 330, 300, 170.0)], seed=25))
    res = MeasurementEngine(s, CalibrationData()).inspect(img, "no cap")
    assert not res.accepted
    assert any("Cap not found" in e or "cap" in e.lower() for e in res.errors), res.errors


def test_reference_round_trip_and_bad_data():
    img, _ = render(part(), scene())
    crop = cut_reference(img, (100, 100, 180, 130))
    cfg = DetectionSettings(cap_reference=encode_reference(crop), cap_reference_width=900)
    ref = CapReference.from_settings(cfg)
    assert ref.image.shape == crop.shape and np.array_equal(ref.image, crop)
    assert CapReference.from_settings(DetectionSettings()) is None
    res = MeasurementEngine(AppSettings(detection=DetectionSettings(cap_reference="bm90IGEgcG5n")),
                            CalibrationData()).inspect(img, "bad")
    assert not res.accepted and "teach the cap again" in " ".join(res.errors)
    with pytest.raises(ValueError):
        cut_reference(img, (10, 10, 12, 11))


# Machine photo: cap taught from it, then found in the whole frame among the
# fixture blocks (without a taught cap the full frame is rejected).
CAP_BOX = (121, 470, 233, 497)
EXPECTED = {"P1": (121.0, 483.4), "P2": (377.3, 467.4), "P3": (749.2, 446.2)}


def test_machine_photo_full_frame_with_taught_cap():
    img = load_image(DATA / "machine_eyelet_bent.png")
    res = MeasurementEngine(taught_settings(img, CAP_BOX), CalibrationData()).inspect(img, "machine")
    assert res.accepted, res.errors
    for k, (x, _) in EXPECTED.items():
        assert res.points[k][0] == pytest.approx(x, abs=2.5), k


def test_machine_photo_moved_rotated_dimmed():
    """The part shifted, turned 2.5 deg and 20 % darker than when taught."""
    img = load_image(DATA / "machine_eyelet_bent.png")
    s = taught_settings(img, CAP_BOX)
    M = cv2.getRotationMatrix2D((800, 450), 2.5, 1.0)
    M[0, 2] += 70
    M[1, 2] -= 20
    moved = cv2.warpAffine((img * 0.8).astype(np.uint8), M, (img.shape[1], img.shape[0]),
                           borderMode=cv2.BORDER_REPLICATE)
    res = MeasurementEngine(s, CalibrationData()).inspect(moved, "moved")
    assert res.accepted, res.errors
    exp = {k: M @ np.array([x, y, 1.0]) for k, (x, y) in EXPECTED.items()}
    u = (exp["P3"] - exp["P1"]) / np.linalg.norm(exp["P3"] - exp["P1"])
    for k in EXPECTED:  # position along the cable is what the lengths depend on
        err = float(np.dot(np.asarray(res.points[k]) - exp[k], u))
        assert abs(err) <= 2.0, (k, err)


def test_machine_photo_second_cable_and_bare_wire():
    """Full frame with another cable above: the cable line must run through
    the located cap, and the bare wire between cap and foam (thinner than the
    conduit) must not be taken for the conduit."""
    img = load_image(DATA / "machine_pink_cap.jpg")
    res = MeasurementEngine(taught_settings(img, (167, 462, 247, 486)), CalibrationData()).inspect(img, "pink")
    assert res.accepted, res.errors
    for k, x in {"P1": 164.0, "P2": 477.0, "P3": 721.0}.items():
        assert res.points[k][0] == pytest.approx(x, abs=3.0), k
