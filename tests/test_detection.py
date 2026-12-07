"""Tests: cable detection, reference detection, invalid-reference handling."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from tests.conftest import render
from vision.cable_detector import CableDetector, normalise_direction
from vision.image_processor import ImageError, ProcessingParams, preprocess, to_gray, validate_image
from vision.reference_detector import ReferenceConfig, ReferenceDetector

PARAMS = ProcessingParams()


def _ref(key, roi, polarity="any", method="edge", select="strongest"):
    return ReferenceConfig(key=key, label=key, roi=tuple(roi), method=method, polarity=polarity, edge_select=select)


class TestImageProcessor:
    def test_rejects_bad_images(self):
        for bad in (None, np.zeros((0, 0), np.uint8), np.zeros((50, 50), np.float32), np.zeros((8, 8), np.uint8)):
            with pytest.raises(ImageError):
                validate_image(bad)

    def test_gray_conversion(self):
        assert to_gray(np.zeros((20, 30, 3), np.uint8)).shape == (20, 30)
        assert to_gray(np.zeros((20, 30, 4), np.uint8)).shape == (20, 30)


class TestNormaliseDirection:
    @pytest.mark.parametrize("vec,expected", [((-1, 0), (1, 0)), ((1, 0.1), (1, 0.1)),
                                              ((0, -1), (0, 1)), ((-1, -0.2), (1, 0.2))])
    def test_direction(self, vec, expected):
        ux, uy = normalise_direction(*vec)
        ex, ey = np.array(expected) / np.hypot(*expected)
        assert (ux, uy) == pytest.approx((ex, ey))


class TestCableDetector:
    @pytest.mark.parametrize("angle", [0.0, 2.0, -3.0])
    def test_axis_angle_and_width(self, angle):
        img, _ = render(angle_deg=angle, seed=31)
        det = CableDetector(PARAMS).detect(preprocess(img, PARAMS))
        assert det.found and det.method == "contour"
        assert det.angle_deg == pytest.approx(angle, abs=0.15)
        assert det.width_px == pytest.approx(60.0, abs=3.0)

    def test_no_cable(self):
        blank = np.full((1080, 1920, 3), 215, np.uint8)
        det = CableDetector(PARAMS).detect(preprocess(blank, PARAMS))
        assert not det.found
        assert det.message

    def test_fixed_axis_mode(self):
        img, _ = render(seed=32)
        params = ProcessingParams(axis_mode="fixed", fixed_axis_angle_deg=0.0)
        det = CableDetector(params).detect(preprocess(img, params))
        assert det.found and det.method == "fixed"
        assert det.axis_point[1] == pytest.approx(540, abs=5)

    def test_light_cable_on_dark_background(self):
        img = np.full((600, 1000), 30, np.uint8)
        cv2.rectangle(img, (100, 280), (900, 330), 200, -1)
        params = ProcessingParams(cable_polarity="light")
        det = CableDetector(params).detect(preprocess(img, params))
        assert det.found
        assert det.width_px == pytest.approx(51, abs=3)


class TestReferenceDetector:
    def _detect(self, img, ref, params=PARAMS):
        pre = preprocess(img, params)
        cable = CableDetector(params).detect(pre)
        return ReferenceDetector(params).detect(pre, cable, ref)

    @pytest.mark.parametrize("key,roi,polarity", [("R1", (220, 400, 160, 280), "falling"),
                                                  ("R2", (1020, 400, 160, 280), "rising"),
                                                  ("R3", (1620, 400, 160, 280), "rising")])
    def test_subpixel_accuracy(self, key, roi, polarity):
        img, truth = render(seed=41)
        det = self._detect(img, _ref(key, roi, polarity))
        assert det.valid, det.message
        assert det.point[0] == pytest.approx(truth[f"{key}_px"][0], abs=0.25)
        assert det.confidence >= 0.8

    def test_polarity_selects_correct_edge(self):
        # ROI covering both sleeve edges (start = rising at x=1100, end = falling at x=1250).
        img, _ = render(seed=42)
        rising = self._detect(img, _ref("R2", (1040, 400, 260, 280), "rising"))
        falling = self._detect(img, _ref("R2", (1040, 400, 260, 280), "falling"))
        assert rising.valid and falling.valid
        assert rising.point[0] == pytest.approx(1100, abs=0.3)
        assert falling.point[0] == pytest.approx(1250, abs=0.3)

    def test_first_last_selection(self):
        img, _ = render(seed=43)
        first = self._detect(img, _ref("R2", (1040, 400, 260, 280), "any", select="first"))
        last = self._detect(img, _ref("R2", (1040, 400, 260, 280), "any", select="last"))
        assert first.point[0] == pytest.approx(1100, abs=0.3)
        assert last.point[0] == pytest.approx(1250, abs=0.3)

    def test_ambiguous_edges_rejected(self):
        # With polarity "any" both sleeve edges are equally strong -> must not guess.
        img, _ = render(seed=44)
        det = self._detect(img, _ref("R2", (1040, 400, 260, 280), "any", select="strongest"))
        assert not det.valid
        assert "Ambiguous" in det.message

    def test_missing_feature_is_invalid(self):
        img, _ = render(remove_reference="R2", seed=45)
        det = self._detect(img, _ref("R2", (1020, 400, 160, 280), "rising"))
        assert not det.valid and det.point is None

    def test_roi_off_cable_is_invalid(self):
        img, _ = render(seed=46)
        det = self._detect(img, _ref("R2", (1020, 50, 160, 100), "rising"))
        assert not det.valid
        assert "does not pass" in det.message

    def test_roi_outside_image_is_invalid(self):
        img, _ = render(seed=47)
        det = self._detect(img, _ref("R2", (5000, 5000, 100, 100)))
        assert not det.valid

    def test_noise_robustness(self):
        img, truth = render(noise_sigma=10.0, seed=48)
        det = self._detect(img, _ref("R3", (1620, 400, 160, 280), "rising"))
        assert det.valid, det.message
        assert det.point[0] == pytest.approx(truth["R3_px"][0], abs=0.5)

    def test_blob_method(self):
        # Bright tape marker on a dark cable: leading edge at x=800, trailing at x=860.
        img = np.full((600, 1400), 215, np.uint8)
        cv2.rectangle(img, (100, 270), (1300, 329), 45, -1)
        cv2.rectangle(img, (800, 270), (859, 329), 240, -1)
        img = cv2.GaussianBlur(img, (0, 0), 1.0)
        params = ProcessingParams()
        lead = self._detect(img, _ref("R2", (740, 200, 180, 200), method="blob", select="first"), params)
        trail = self._detect(img, _ref("R2", (740, 200, 180, 200), method="blob", select="last"), params)
        centre = self._detect(img, _ref("R2", (740, 200, 180, 200), method="blob", select="strongest"), params)
        assert lead.valid and trail.valid and centre.valid
        assert lead.point[0] == pytest.approx(800, abs=1.5)
        assert trail.point[0] == pytest.approx(859, abs=1.5)
        assert centre.point[0] == pytest.approx(829.5, abs=1.0)

    def test_blob_missing(self):
        img = np.full((600, 1400), 215, np.uint8)
        cv2.rectangle(img, (100, 270), (1300, 329), 45, -1)
        det = self._detect(img, _ref("R2", (740, 200, 180, 200), method="blob"))
        assert not det.valid
