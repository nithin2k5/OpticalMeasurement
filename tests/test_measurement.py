"""Tests: pixel→mm conversion, M1/M2 calculation, tolerances, overall classification."""

from __future__ import annotations

import math

import numpy as np
import pytest

from calibration.calibration_manager import CalibrationLimits, evaluate_calibration
from calibration.calibrator import Calibration
from tests.conftest import render
from vision.measurement_engine import (MeasurementEngine, MeasurementResult, Status, ToleranceSpec,
                                       compute_measurement, overall_status)
from vision.reference_detector import ReferenceDetection

# Synthetic images are noise-free in geometry; 0.05 mm = 0.5 px at 0.1 mm/px.
ALGORITHM_TOLERANCE_MM = 0.05


# --------------------------------------------------------------------------- #
# 1. Pixel-to-mm conversion
# --------------------------------------------------------------------------- #
class TestPixelToMm:
    def test_uniform_scale(self, scale_calibration):
        assert scale_calibration.distance_mm((100, 100), (1100, 100)) == pytest.approx(100.0)
        assert scale_calibration.distance_mm((0, 0), (300, 400)) == pytest.approx(50.0)

    def test_homography_conversion(self):
        # Homography that scales by 0.2 mm/px and translates - distances only see the scale.
        h = [[0.2, 0.0, 5.0], [0.0, 0.2, -3.0], [0.0, 0.0, 1.0]]
        cal = Calibration("checkerboard", 0.2, (1920, 1080), 0.01, perspective_corrected=True, homography=h)
        assert cal.distance_mm((10, 10), (510, 10)) == pytest.approx(100.0)
        world = cal.to_world([[0, 0]])
        np.testing.assert_allclose(world, [[5.0, -3.0]])

    def test_scale_ignores_homography_when_not_perspective(self):
        cal = Calibration("two_point", 0.5, (100, 100), 0.0, perspective_corrected=False,
                          homography=[[9, 0, 0], [0, 9, 0], [0, 0, 1]])
        assert cal.distance_mm((0, 0), (10, 0)) == pytest.approx(5.0)


# --------------------------------------------------------------------------- #
# 4. Independent tolerance evaluation
# --------------------------------------------------------------------------- #
class TestTolerance:
    spec = ToleranceSpec(nominal_mm=80.0, upper_tol_mm=0.5, lower_tol_mm=0.3)

    @pytest.mark.parametrize("value,expected", [
        (80.0, Status.OK), (80.5, Status.OK), (79.7, Status.OK),      # inclusive limits
        (80.5001, Status.NG), (79.6999, Status.NG), (100.0, Status.NG),
        (None, Status.ERROR), (math.nan, Status.ERROR),
    ])
    def test_evaluate(self, value, expected):
        assert self.spec.evaluate(value) is expected

    def test_limits_and_deviation(self):
        assert self.spec.upper_limit == pytest.approx(80.5)
        assert self.spec.lower_limit == pytest.approx(79.7)
        assert self.spec.deviation(80.2) == pytest.approx(0.2)

    @pytest.mark.parametrize("kwargs", [dict(nominal_mm=0, upper_tol_mm=1, lower_tol_mm=1),
                                        dict(nominal_mm=10, upper_tol_mm=-1, lower_tol_mm=1)])
    def test_invalid_spec(self, kwargs):
        with pytest.raises(ValueError):
            ToleranceSpec(**kwargs)


def _ref(key, x, valid=True, conf=0.9):
    return ReferenceDetection(key=key, valid=valid, point=(x, 540.0) if valid else None, t=x,
                              confidence=conf, message="" if valid else "not found")


# --------------------------------------------------------------------------- #
# 2./3. M1 and M2 calculation
# --------------------------------------------------------------------------- #
class TestComputeMeasurement:
    def test_m1_from_r1_r2(self, scale_calibration):
        spec = ToleranceSpec(80.0, 0.5, 0.5, "M1")
        m = compute_measurement("M1", spec, _ref("R1", 300.0), _ref("R2", 1100.0), scale_calibration)
        assert m.value_mm == pytest.approx(80.0)
        assert m.pixel_distance == pytest.approx(800.0)
        assert m.deviation_mm == pytest.approx(0.0)
        assert m.status is Status.OK

    def test_m2_from_r2_r3(self, scale_calibration):
        spec = ToleranceSpec(60.0, 0.5, 0.5, "M2")
        m = compute_measurement("M2", spec, _ref("R2", 1100.0), _ref("R3", 1712.0), scale_calibration)
        assert m.value_mm == pytest.approx(61.2)
        assert m.deviation_mm == pytest.approx(1.2)
        assert m.status is Status.NG

    def test_confidence_is_minimum_of_references(self, scale_calibration):
        m = compute_measurement("M1", ToleranceSpec(80, 1, 1), _ref("R1", 300, conf=0.95),
                                _ref("R2", 1100, conf=0.6), scale_calibration)
        assert m.confidence == pytest.approx(0.6)

    def test_invalid_reference_gives_error_not_value(self, scale_calibration):
        m = compute_measurement("M1", ToleranceSpec(80, 1, 1), _ref("R1", 300),
                                _ref("R2", 0, valid=False), scale_calibration)
        assert m.status is Status.ERROR
        assert m.value_mm is None and m.deviation_mm is None
        assert "R2" in m.error


# --------------------------------------------------------------------------- #
# 5. Overall OK/NG classification
# --------------------------------------------------------------------------- #
def _mr(status):
    return MeasurementResult(key="M", spec=ToleranceSpec(1, 0, 0), status=status)


@pytest.mark.parametrize("s1,s2,expected", [
    (Status.OK, Status.OK, Status.OK),
    (Status.OK, Status.NG, Status.NG),
    (Status.NG, Status.OK, Status.NG),
    (Status.NG, Status.NG, Status.NG),
    (Status.OK, Status.ERROR, Status.ERROR),
    (Status.NG, Status.ERROR, Status.ERROR),
    (Status.NOT_MEASURED, Status.NOT_MEASURED, Status.NOT_MEASURED),
])
def test_overall_status(s1, s2, expected):
    assert overall_status([_mr(s1), _mr(s2)]) is expected


# --------------------------------------------------------------------------- #
# End-to-end engine on synthetic images with known ground truth
# --------------------------------------------------------------------------- #
class TestEngineEndToEnd:
    @pytest.mark.parametrize("scene", [
        dict(seed=11),
        dict(angle_deg=2.0, seed=12),
        dict(angle_deg=-1.5, m1_mm=79.2, m2_mm=60.8, seed=13),
        dict(m1_mm=80.4, m2_mm=59.6, seed=14),
    ])
    def test_measures_ground_truth(self, measurement_config, valid_status, scene):
        img, truth = render(**scene)
        result = MeasurementEngine(measurement_config).measure(img, valid_status)
        assert result.m1.value_mm == pytest.approx(truth["m1_mm"], abs=ALGORITHM_TOLERANCE_MM)
        assert result.m2.value_mm == pytest.approx(truth["m2_mm"], abs=ALGORITHM_TOLERANCE_MM)

    def test_independent_classification(self, measurement_config, valid_status):
        img, _ = render(m1_mm=81.0, m2_mm=60.0, seed=21)     # M1 out (+1.0), M2 in
        result = MeasurementEngine(measurement_config).measure(img, valid_status)
        assert result.m1.status is Status.NG
        assert result.m2.status is Status.OK
        assert result.overall is Status.NG

    def test_shared_reference(self, measurement_config, valid_status):
        img, _ = render(seed=22)
        result = MeasurementEngine(measurement_config).measure(img, valid_status)
        assert result.m1.end_point == result.m2.start_point == result.references["R2"].point

    def test_missing_shared_reference_errors_both(self, measurement_config, valid_status):
        img, _ = render(remove_reference="R2", seed=23)
        result = MeasurementEngine(measurement_config).measure(img, valid_status)
        assert result.m1.status is Status.ERROR and result.m2.status is Status.ERROR
        assert result.m1.value_mm is None and result.m2.value_mm is None
        assert result.overall is Status.ERROR

    def test_missing_r3_only_errors_m2(self, measurement_config, valid_status):
        img, _ = render(remove_reference="R3", seed=24)
        result = MeasurementEngine(measurement_config).measure(img, valid_status)
        assert result.m1.status is Status.OK
        assert result.m2.status is Status.ERROR
        assert result.overall is Status.ERROR

    def test_blocked_without_calibration(self, measurement_config):
        img, _ = render(seed=25)
        status = evaluate_calibration(None, CalibrationLimits())
        result = MeasurementEngine(measurement_config).measure(img, status)
        assert result.overall is Status.ERROR
        assert result.m1.value_mm is None and result.m2.value_mm is None
        assert "Calibration" in result.errors[0]

    def test_rejects_resolution_mismatch(self, measurement_config, valid_status):
        img, _ = render(seed=26)
        result = MeasurementEngine(measurement_config).measure(img[:720, :1280], valid_status)
        assert result.overall is Status.ERROR

    @pytest.mark.parametrize("image", [None, np.zeros((0, 0, 3), np.uint8), np.zeros((10, 10), np.float32)])
    def test_invalid_images(self, measurement_config, valid_status, image):
        result = MeasurementEngine(measurement_config).measure(image, valid_status)
        assert result.overall is Status.ERROR
        assert result.errors[0].startswith("Image error")

    def test_reference_order_violation(self, measurement_config, valid_status):
        # Swap ROIs of R1 and R3 so R1 lies after R2 on the cable.
        cfg = measurement_config
        cfg["references"]["R1"]["roi"], cfg["references"]["R3"]["roi"] = \
            cfg["references"]["R3"]["roi"], cfg["references"]["R1"]["roi"]
        cfg["references"]["R1"]["polarity"] = cfg["references"]["R3"]["polarity"] = "any"
        img, _ = render(seed=27)
        result = MeasurementEngine(cfg).measure(img, valid_status)
        assert result.overall is Status.ERROR
        assert any("order" in e for e in result.errors)
