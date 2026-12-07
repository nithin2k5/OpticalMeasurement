"""Dual-zone measurement engine: M1 = R1→R2, M2 = R2→R3.

The engine is GUI-independent. Given an image, a measurement configuration
and a calibration, it returns an :class:`InspectionResult`. It never makes
up a value:

* missing/invalid calibration       → every measurement is ERROR
* cable not detected                 → every measurement is ERROR
* a reference position invalid       → the measurement(s) using it are ERROR

Overall result: OK only when both M1 and M2 are OK; ERROR if any measurement
could not be made; otherwise NG.
"""

from __future__ import annotations

import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np

from calibration.calibration_manager import CalibrationStatus
from calibration.calibrator import Calibration
from core.config_manager import MEASUREMENT_KEYS, MEASUREMENT_REFERENCES, REFERENCE_KEYS
from vision.cable_detector import CableDetection, CableDetector
from vision.image_processor import ImageError, ProcessingParams, preprocess
from vision.reference_detector import ReferenceConfig, ReferenceDetection, ReferenceDetector

log = logging.getLogger(__name__)

#: Absolute slack used in tolerance comparisons to absorb float round-off.
_TOL_EPS = 1e-9


class Status(str, Enum):
    OK = "OK"
    NG = "NG"
    ERROR = "ERROR"
    NOT_MEASURED = "NOT MEASURED"


@dataclass(frozen=True)
class ToleranceSpec:
    """Nominal length with asymmetric tolerances (both stored as positive magnitudes)."""

    nominal_mm: float
    upper_tol_mm: float
    lower_tol_mm: float
    name: str = ""

    def __post_init__(self) -> None:
        if self.nominal_mm <= 0:
            raise ValueError("Nominal length must be positive")
        if self.upper_tol_mm < 0 or self.lower_tol_mm < 0:
            raise ValueError("Tolerances must be non-negative magnitudes")

    @property
    def upper_limit(self) -> float:
        return self.nominal_mm + self.upper_tol_mm

    @property
    def lower_limit(self) -> float:
        return self.nominal_mm - self.lower_tol_mm

    def deviation(self, value_mm: float) -> float:
        return value_mm - self.nominal_mm

    def evaluate(self, value_mm: float | None) -> Status:
        """OK if lower_limit <= value <= upper_limit (inclusive), NG otherwise."""
        if value_mm is None or not math.isfinite(value_mm):
            return Status.ERROR
        if self.lower_limit - _TOL_EPS <= value_mm <= self.upper_limit + _TOL_EPS:
            return Status.OK
        return Status.NG

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToleranceSpec":
        return cls(nominal_mm=float(data["nominal_mm"]), upper_tol_mm=float(data["upper_tol_mm"]),
                   lower_tol_mm=float(data["lower_tol_mm"]), name=str(data.get("name", "")))


@dataclass
class MeasurementResult:
    key: str                                   # "M1" / "M2"
    spec: ToleranceSpec
    status: Status = Status.NOT_MEASURED
    value_mm: float | None = None
    deviation_mm: float | None = None
    pixel_distance: float | None = None
    start_ref: str = ""
    end_ref: str = ""
    start_point: tuple[float, float] | None = None
    end_point: tuple[float, float] | None = None
    confidence: float = 0.0
    error: str = ""

    @property
    def name(self) -> str:
        return self.spec.name or self.key


def overall_status(results: list[MeasurementResult]) -> Status:
    """OK only if every measurement is OK; ERROR beats NG; NOT_MEASURED if none ran."""
    statuses = [r.status for r in results]
    if not statuses or all(s is Status.NOT_MEASURED for s in statuses):
        return Status.NOT_MEASURED
    if any(s in (Status.ERROR, Status.NOT_MEASURED) for s in statuses):
        return Status.ERROR
    if all(s is Status.OK for s in statuses):
        return Status.OK
    return Status.NG


def compute_measurement(key: str, spec: ToleranceSpec, start: ReferenceDetection,
                        end: ReferenceDetection, calibration: Calibration) -> MeasurementResult:
    """Compute one measurement from two reference detections (pure function)."""
    result = MeasurementResult(key=key, spec=spec, start_ref=start.key, end_ref=end.key,
                               start_point=start.point, end_point=end.point)
    problems = [f"{d.key} {d.message or 'invalid'}" for d in (start, end) if not d.valid or d.point is None]
    if problems:
        result.status = Status.ERROR
        result.error = "Reference not detected: " + "; ".join(problems)
        return result
    result.pixel_distance = float(math.dist(start.point, end.point))
    result.value_mm = calibration.distance_mm(start.point, end.point)
    result.deviation_mm = spec.deviation(result.value_mm)
    result.confidence = min(start.confidence, end.confidence)
    result.status = spec.evaluate(result.value_mm)
    return result


@dataclass
class InspectionResult:
    """Complete outcome of one inspection (one image)."""

    inspection_uuid: str
    timestamp: datetime
    measurements: dict[str, MeasurementResult]
    overall: Status
    references: dict[str, ReferenceDetection] = field(default_factory=dict)
    cable: CableDetection | None = None
    calibration_version: int | None = None
    calibration_message: str = ""
    errors: list[str] = field(default_factory=list)
    frame_id: int | None = None
    frame_timestamp: float | None = None
    source_label: str = ""
    processing_ms: float = 0.0
    image: np.ndarray | None = field(default=None, repr=False)

    @property
    def m1(self) -> MeasurementResult:
        return self.measurements["M1"]

    @property
    def m2(self) -> MeasurementResult:
        return self.measurements["M2"]


class MeasurementEngine:
    """Runs the full pipeline on one image."""

    def __init__(self, measurement_config: dict[str, Any]):
        self.update_config(measurement_config)

    def update_config(self, measurement_config: dict[str, Any]) -> None:
        self.params = ProcessingParams.from_dict(measurement_config["processing"])
        self.specs = {k: ToleranceSpec.from_dict(measurement_config["measurements"][k]) for k in MEASUREMENT_KEYS}
        self.references = {k: ReferenceConfig.from_dict(k, measurement_config["references"][k])
                           for k in REFERENCE_KEYS}
        self.cable_detector = CableDetector(self.params)
        self.reference_detector = ReferenceDetector(self.params)

    def _empty_result(self, errors: list[str], **kwargs: Any) -> InspectionResult:
        measurements = {k: MeasurementResult(key=k, spec=self.specs[k], status=Status.ERROR,
                                             start_ref=MEASUREMENT_REFERENCES[k][0],
                                             end_ref=MEASUREMENT_REFERENCES[k][1], error=errors[0])
                        for k in MEASUREMENT_KEYS}
        return InspectionResult(inspection_uuid=uuid.uuid4().hex, timestamp=datetime.now(),
                                measurements=measurements, overall=Status.ERROR, errors=errors, **kwargs)

    def measure(self, image: np.ndarray | None, calibration_status: CalibrationStatus, *,
                frame_id: int | None = None, frame_timestamp: float | None = None,
                source_label: str = "") -> InspectionResult:
        t_start = time.perf_counter()
        meta = dict(frame_id=frame_id, frame_timestamp=frame_timestamp, source_label=source_label, image=image)
        cal = calibration_status.calibration
        cal_kwargs = dict(calibration_version=cal.version if cal else None,
                          calibration_message=calibration_status.message)

        # 1. Calibration gate: no production value without a valid calibration.
        if not calibration_status.is_valid or cal is None:
            msg = f"Calibration {calibration_status.state.value}: {calibration_status.message}"
            log.warning("Inspection blocked - %s", msg)
            return self._empty_result([msg], **meta, **cal_kwargs)

        # 2. Image sanity.
        try:
            pre = preprocess(image, self.params)
        except ImageError as exc:
            log.error("Inspection image rejected: %s", exc)
            return self._empty_result([f"Image error: {exc}"], **meta, **cal_kwargs)
        img_size = (pre.shape[1], pre.shape[0])
        if img_size != tuple(cal.image_size):
            msg = f"Image size {img_size} differs from calibrated size {tuple(cal.image_size)}"
            return self._empty_result([msg], **meta, **cal_kwargs)

        # 3. Cable detection.
        cable = self.cable_detector.detect(pre)
        if not cable.found:
            msg = f"Cable not detected: {cable.message}"
            log.warning(msg)
            return self._empty_result([msg], cable=cable, **meta, **cal_kwargs)

        # 4. Reference positions (R2 detected once and shared).
        refs = {k: self.reference_detector.detect(pre, cable, cfg) for k, cfg in self.references.items()}

        # 5. Measurements.
        measurements = {}
        for key in MEASUREMENT_KEYS:
            start_key, end_key = MEASUREMENT_REFERENCES[key]
            measurements[key] = compute_measurement(key, self.specs[key], refs[start_key], refs[end_key], cal)
        errors = [m.error for m in measurements.values() if m.error]
        errors += self._sanity_checks(refs, measurements)
        errors = list(dict.fromkeys(errors))   # shared R2 failures would otherwise repeat

        result = InspectionResult(
            inspection_uuid=uuid.uuid4().hex, timestamp=datetime.now(), measurements=measurements,
            overall=overall_status(list(measurements.values())), references=refs, cable=cable,
            errors=errors, processing_ms=(time.perf_counter() - t_start) * 1000.0, **meta, **cal_kwargs)
        log.info("Inspection %s: M1=%s (%s) M2=%s (%s) -> %s [%.0f ms]", result.inspection_uuid[:8],
                 _fmt(result.m1.value_mm), result.m1.status.value, _fmt(result.m2.value_mm),
                 result.m2.status.value, result.overall.value, result.processing_ms)
        return result

    @staticmethod
    def _sanity_checks(refs: dict[str, ReferenceDetection],
                       measurements: dict[str, MeasurementResult]) -> list[str]:
        """References must appear in order R1 < R2 < R3 along the cable axis."""
        errors: list[str] = []
        t = {k: r.t for k, r in refs.items() if r.valid and r.t is not None}
        for a, b in (("R1", "R2"), ("R2", "R3")):
            if a in t and b in t and not t[a] < t[b]:
                msg = f"Reference order violated: {a} is not before {b} along the cable"
                errors.append(msg)
                for m in measurements.values():
                    if a in (m.start_ref, m.end_ref) and b in (m.start_ref, m.end_ref):
                        m.status, m.error = Status.ERROR, msg
                        m.value_mm = m.deviation_mm = None
        return errors


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"
