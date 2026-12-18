"""Taught cap ("Teach cap"): the cap is located by its appearance."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.calibration import CalibrationData
from core.cap_reference import CONTEXT_PX, CapReference, cut_reference, encode_reference, library_entry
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
    s.detection.cap_reference_pad = CONTEXT_PX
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


# Caps come in any colour: the taught cap is matched by its outline, so a cap
# taught in one colour is found in another.
GREEN_BOX = (365, 516, 488, 553)
PINK_ZOOMED_BOX = (360, 512, 482, 550)


@pytest.mark.parametrize("teach, box, target, p1_x", [
    ("machine_green_cap.jpg", GREEN_BOX, "machine_pink_cap_zoomed.jpg", 360.0),
    ("machine_pink_cap_zoomed.jpg", PINK_ZOOMED_BOX, "machine_green_cap.jpg", 368.0),
])
def test_cap_of_another_colour_machine_photos(teach, box, target, p1_x):
    s = taught_settings(load_image(DATA / teach), box)
    res = MeasurementEngine(s, CalibrationData()).inspect(load_image(DATA / target), target)
    assert res.accepted, res.errors
    assert res.details["cap_match_score"] > 0.7
    assert res.points["P1"][0] == pytest.approx(p1_x, abs=3.0)


PINK_BOX = (167, 462, 247, 486)
COLOURS = {"black": (35, 35, 35), "white": (225, 225, 225), "green": (60, 160, 40), "yellow": (30, 200, 230)}


def recoloured(img: np.ndarray, colour) -> np.ndarray:
    """The pink cap of machine_pink_cap.jpg painted ``colour`` (BGR), keeping its shading."""
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    pink = ((h > 150) | (h < 8)) & (s > 80) & (v > 80)
    m = np.zeros(img.shape[:2], np.uint8)
    m[455:495, 150:260] = pink[455:495, 150:260]
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shade = (grey / grey[m > 0].mean())[..., None] ** 0.7
    paint = np.clip(np.array(colour, np.float32) * shade, 0, 255)
    mf = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0)[..., None]
    return (img * (1 - mf) + paint * mf).astype(np.uint8)


@pytest.mark.parametrize("teach, target", [("pink", "black"), ("pink", "white"), ("pink", "green"),
                                           ("black", "pink"), ("black", "white"), ("yellow", "pink")])
def test_cap_of_another_colour_recoloured(teach, target):
    """A pink cap is lighter than the conduit, a black one is not, a white one
    is lighter than the background: grey-level matching fails between them."""
    img = load_image(DATA / "machine_pink_cap.jpg")
    paint = lambda c: img if c == "pink" else recoloured(img, COLOURS[c])
    res = MeasurementEngine(taught_settings(paint(teach), PINK_BOX), CalibrationData()).inspect(paint(target), target)
    assert res.accepted, res.errors
    assert res.points["P1"][0] == pytest.approx(164.0, abs=3.5)


def test_featureless_region_is_not_a_match():
    """Correlation is undefined on a flat patch (OpenCV reports ~1 there)."""
    img = load_image(DATA / "machine_pink_cap.jpg")
    s = taught_settings(img, PINK_BOX)
    flat = np.full_like(img, 90)
    res = MeasurementEngine(s, CalibrationData()).inspect(flat, "flat")
    assert not res.accepted
    assert res.details.get("cap_match_score", 0.0) < s.detection.cap_match_min


def test_cap_taught_before_colour_support_still_works():
    """A reference saved by earlier versions: greyscale, without context."""
    img = load_image(DATA / "machine_pink_cap.jpg")
    x0, y0, x1, y1 = PINK_BOX
    s = AppSettings()
    s.detection.cap_reference = encode_reference(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    s.detection.cap_reference_width = img.shape[1]
    res = MeasurementEngine(s, CalibrationData()).inspect(img, "legacy")
    assert res.accepted, res.errors
    assert res.details["cap_match_score"] > 0.95
    assert res.points["P1"][0] == pytest.approx(164.0, abs=3.0)


# Machine photos with several cap designs, coloured bands on the conduit and
# fixture bars behind it, all with the operator's region of interest.
MACHINE_ROI = [0.0165, 0.4218, 0.9874, 0.7038]
TAUGHT = {"machine_black_cap.jpg": (304, 530, 412, 563),
          "machine_white_cap.jpg": (283, 520, 409, 553),
          "machine_orange_bands_light_foam.jpg": (349, 574, 466, 606)}
# P1, P2, P3 x positions (px) read off the photos.
TRUTH = {"machine_black_cap.jpg": (305, 626, 1366),
         "machine_white_cap.jpg": (283, 577, 1016),
         "machine_orange_bands_light_foam.jpg": (349, 589, 1148),
         "machine_red_bands.jpg": (437, 1055, 1265)}


def library_settings(names) -> AppSettings:
    s = AppSettings()
    s.detection.roi = list(MACHINE_ROI)
    s.detection.cap_library = [library_entry(cut_reference(load_image(DATA / n), TAUGHT[n]), 1599) for n in names]
    return s


@pytest.mark.parametrize("name", list(TRUTH))
def test_several_taught_cap_designs(name):
    """Each photo is measured with all three designs taught: the right cap
    is chosen, and the foam is found despite bands and fixture bars."""
    res = MeasurementEngine(library_settings(TAUGHT), CalibrationData()).inspect(load_image(DATA / name), name)
    assert res.accepted, res.errors
    for k, x in zip(("P1", "P2", "P3"), TRUTH[name]):
        assert res.points[k][0] == pytest.approx(x, abs=6.0), k


def test_foam_not_taken_from_conduit_between_cap_and_foam():
    """Red bands and a white bar on the conduit between cap and foam: with
    the conduit's width misjudged, the conduit there looked like foam."""
    name = "machine_red_bands.jpg"
    res = MeasurementEngine(library_settings(["machine_black_cap.jpg"]), CalibrationData()).inspect(
        load_image(DATA / name), name)
    assert res.accepted, res.errors
    assert res.points["P2"][0] == pytest.approx(1055, abs=6.0)
    assert res.points["P3"][0] == pytest.approx(1265, abs=6.0)


def test_untaught_cap_design_is_not_measured():
    """A white cap of a design not taught is reported, not measured from
    another design's best guess."""
    name = "machine_white_cap.jpg"
    res = MeasurementEngine(library_settings(["machine_black_cap.jpg", "machine_orange_bands_light_foam.jpg"]),
                            CalibrationData()).inspect(load_image(DATA / name), name)
    assert not res.accepted


def test_library_and_single_taught_cap_together():
    """A cap taught by an earlier version (``cap_reference``) is matched
    along with the library."""
    img = load_image(DATA / "machine_black_cap.jpg")
    s = library_settings(["machine_white_cap.jpg"])
    s.detection.cap_reference = encode_reference(cut_reference(img, TAUGHT["machine_black_cap.jpg"]))
    s.detection.cap_reference_width, s.detection.cap_reference_pad = img.shape[1], CONTEXT_PX
    assert len(CapReference.all_from_settings(s.detection)) == 2
    res = MeasurementEngine(s, CalibrationData()).inspect(img, "black")
    assert res.accepted, res.errors
    assert res.points["P1"][0] == pytest.approx(305, abs=6.0)
