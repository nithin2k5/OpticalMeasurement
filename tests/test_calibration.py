"""Tests: calibration algorithms, validity rules, persistence and versioning."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from calibration.calibration_manager import (CalibrationLimits, CalibrationManager, CalibrationState,
                                             evaluate_calibration)
from calibration.calibrator import (Calibration, CalibrationError, calibrate_checkerboard, calibrate_two_point,
                                    find_checkerboard)
from tools.sample_generator import render_checkerboard


class TestTwoPoint:
    def test_scale(self):
        cal = calibrate_two_point((100, 200), (1100, 200), 100.0, (1920, 1080))
        assert cal.mm_per_px == pytest.approx(0.1)
        assert cal.perspective_corrected is False
        assert cal.details["rms_is_estimate"] is True

    def test_diagonal(self):
        cal = calibrate_two_point((0, 0), (300, 400), 25.0, (1920, 1080))
        assert cal.mm_per_px == pytest.approx(0.05)

    @pytest.mark.parametrize("p2,length", [((105, 200), 10.0), ((1100, 200), 0.0), ((1100, 200), -5.0)])
    def test_rejects_bad_input(self, p2, length):
        with pytest.raises(CalibrationError):
            calibrate_two_point((100, 200), p2, length, (1920, 1080))


class TestCheckerboard:
    def test_fronto_parallel(self):
        img = render_checkerboard(square_px=100.0)
        cal = calibrate_checkerboard(img, (9, 6), 10.0)
        assert cal.mm_per_px == pytest.approx(0.1, rel=2e-3)
        assert cal.rms_error_mm < 0.05
        assert cal.perspective_corrected
        assert cal.distance_mm((100, 500), (1100, 500)) == pytest.approx(100.0, rel=2e-3)

    def test_perspective_correction(self):
        """A tilted view: perspective-corrected distances must match the plate geometry."""
        src = np.float32([[0, 0], [1920, 0], [1920, 1080], [0, 1080]])
        dst = np.float32([[60, 20], [1880, 70], [1850, 1060], [90, 1010]])
        warp = cv2.getPerspectiveTransform(src, dst)
        img = render_checkerboard(square_px=100.0, homography=warp)
        cal = calibrate_checkerboard(img, (9, 6), 10.0, perspective_correction=True)
        assert cal.rms_error_mm < 0.05

        # Two plate points 70 mm apart (7 squares along a row), seen through the warp.
        a = np.float32([[[460 + 100, 190 + 300]], [[460 + 800, 190 + 300]]])
        a_img = cv2.perspectiveTransform(a, warp).reshape(-1, 2)
        assert cal.distance_mm(a_img[0], a_img[1]) == pytest.approx(70.0, abs=0.1)

        # Without perspective correction the same distance is biased by the tilt.
        flat = calibrate_checkerboard(img, (9, 6), 10.0, perspective_correction=False)
        assert flat.homography is None

    def test_missing_board(self):
        with pytest.raises(CalibrationError):
            find_checkerboard(np.full((480, 640), 200, np.uint8), (9, 6))

    def test_wrong_pattern_size(self):
        with pytest.raises(CalibrationError):
            calibrate_checkerboard(render_checkerboard(), (7, 7), 10.0)


def _cal(**kw) -> Calibration:
    base = dict(method="two_point", mm_per_px=0.1, image_size=(1920, 1080), rms_error_mm=0.01,
                created_at=datetime.now().isoformat(timespec="seconds"), version=3)
    base.update(kw)
    return Calibration(**base)


class TestValidity:
    limits = CalibrationLimits(max_age_days=30, max_rms_error_mm=0.1, min_mm_per_px=0.001, max_mm_per_px=5)

    def test_valid(self):
        assert evaluate_calibration(_cal(), self.limits, (1920, 1080)).state is CalibrationState.VALID

    def test_missing(self):
        status = evaluate_calibration(None, self.limits)
        assert status.state is CalibrationState.MISSING and not status.is_valid

    @pytest.mark.parametrize("kw", [dict(mm_per_px=0.0), dict(mm_per_px=10.0), dict(rms_error_mm=0.5),
                                    dict(perspective_corrected=True, homography=None),
                                    dict(created_at="not-a-date")])
    def test_invalid(self, kw):
        assert evaluate_calibration(_cal(**kw), self.limits).state is CalibrationState.INVALID

    def test_expired(self):
        old = (datetime.now() - timedelta(days=31)).isoformat(timespec="seconds")
        assert evaluate_calibration(_cal(created_at=old), self.limits).state is CalibrationState.EXPIRED

    def test_expiry_disabled_with_zero_age(self):
        old = (datetime.now() - timedelta(days=999)).isoformat(timespec="seconds")
        limits = CalibrationLimits(max_age_days=0)
        assert evaluate_calibration(_cal(created_at=old), limits).is_valid

    def test_resolution_mismatch(self):
        status = evaluate_calibration(_cal(), self.limits, (1280, 720))
        assert status.state is CalibrationState.RESOLUTION_MISMATCH


class TestManager:
    def test_save_load_and_versioning(self, tmp_path):
        mgr = CalibrationManager(tmp_path / "cal.json", tmp_path / "hist", CalibrationLimits())
        assert mgr.status().state is CalibrationState.MISSING

        first = mgr.save(calibrate_two_point((0, 0), (1000, 0), 100.0, (1920, 1080)))
        second = mgr.save(calibrate_two_point((0, 0), (500, 0), 100.0, (1920, 1080)))
        assert (first.version, second.version) == (1, 2)
        assert sorted(p.name for p in (tmp_path / "hist").iterdir()) == \
            ["calibration_v0001.json", "calibration_v0002.json"]

        reloaded = CalibrationManager(tmp_path / "cal.json", tmp_path / "hist", CalibrationLimits())
        assert reloaded.calibration.version == 2
        assert reloaded.calibration.mm_per_px == pytest.approx(0.2)
        assert reloaded.status((1920, 1080)).is_valid

    def test_round_trip_homography(self, tmp_path):
        cal = calibrate_checkerboard(render_checkerboard(), (9, 6), 10.0)
        mgr = CalibrationManager(tmp_path / "cal.json", tmp_path / "hist", CalibrationLimits())
        mgr.save(cal)
        loaded = CalibrationManager(tmp_path / "cal.json", tmp_path / "hist", CalibrationLimits()).calibration
        assert loaded.distance_mm((100, 100), (900, 400)) == pytest.approx(cal.distance_mm((100, 100), (900, 400)))

    def test_corrupt_file_is_invalid(self, tmp_path):
        (tmp_path / "cal.json").write_text("{not json", encoding="utf-8")
        mgr = CalibrationManager(tmp_path / "cal.json", tmp_path / "hist", CalibrationLimits())
        assert mgr.status().state is CalibrationState.INVALID

    def test_malformed_file_is_invalid(self, tmp_path):
        (tmp_path / "cal.json").write_text(json.dumps({"method": "x"}), encoding="utf-8")
        mgr = CalibrationManager(tmp_path / "cal.json", tmp_path / "hist", CalibrationLimits())
        assert mgr.status().state is CalibrationState.INVALID
