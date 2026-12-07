"""Inspection workflow orchestration (GUI-independent).

Puts together a frame, the measurement engine, the calibration gate, image
storage and the inspection database. The Tkinter dashboard calls this
service from a worker thread and only presents the results.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from pathlib import Path

import cv2

from calibration.calibration_manager import CalibrationLimits, CalibrationManager, CalibrationStatus
from core import paths
from core.config_manager import ConfigManager
from database.db_manager import DatabaseManager
from database.models import InspectionRecord
from vision.camera import Frame
from vision.measurement_engine import InspectionResult, MeasurementEngine
from vision.visualization import render_inspection

log = logging.getLogger(__name__)

DECISION_ACCEPTED = "ACCEPTED"
DECISION_REJECTED = "REJECTED"
DECISION_AUTO = "AUTO"


class InspectionService:
    def __init__(self, config: ConfigManager, calibration: CalibrationManager | None = None,
                 database: DatabaseManager | None = None):
        self.config = config
        settings = config.settings
        self.calibration = calibration or CalibrationManager(
            settings["calibration"]["file"], settings["calibration"]["history_dir"],
            CalibrationLimits.from_settings(settings["calibration"]))
        self.database = database or DatabaseManager(settings["storage"]["database"])
        self._lock = threading.Lock()
        self.engine = MeasurementEngine(config.measurement)

    # -- configuration ------------------------------------------------------- #
    def reload_config(self) -> None:
        """Apply the current configuration to the engine and calibration limits."""
        with self._lock:
            self.engine = MeasurementEngine(self.config.measurement)
            self.calibration.limits = CalibrationLimits.from_settings(self.config.settings["calibration"])
        log.info("Inspection service reloaded configuration")

    def calibration_status(self, image_size: tuple[int, int] | None = None) -> CalibrationStatus:
        return self.calibration.status(image_size)

    # -- inspection ---------------------------------------------------------- #
    def inspect(self, frame: Frame | None) -> InspectionResult:
        """Measure one frame. Never raises for image/detection problems: returns ERROR results."""
        with self._lock:
            engine = self.engine
        if frame is None:
            status = self.calibration.status()
            return engine.measure(None, status, source_label="no frame")
        status = self.calibration.status(frame.size)
        return engine.measure(frame.image, status, frame_id=frame.frame_id, frame_timestamp=frame.timestamp,
                              source_label=frame.source_label)

    # -- persistence --------------------------------------------------------- #
    def _image_dir(self, when: datetime) -> Path:
        return paths.ensure_dir(Path(self.config.settings["storage"]["captures_dir"]) / f"{when:%Y%m%d}")

    def record(self, result: InspectionResult, decision: str, *, test_mode: bool) -> int:
        """Store an inspection (images + database row). Returns the record id."""
        settings = self.config.settings
        image_path: str | None = None
        if settings["storage"].get("save_inspection_images", True) and result.image is not None:
            directory = self._image_dir(result.timestamp)
            stem = f"insp_{result.timestamp:%H%M%S}_{result.inspection_uuid[:8]}"
            raw = directory / f"{stem}.png"
            if cv2.imwrite(str(raw), result.image):
                image_path = str(raw.relative_to(paths.PROJECT_ROOT)) if raw.is_relative_to(paths.PROJECT_ROOT) \
                    else str(raw)
                overlay = render_inspection(result, self.config.measurement["references"], test_mode=test_mode)
                cv2.imwrite(str(directory / f"{stem}_overlay.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
            else:
                log.error("Failed to write inspection image %s", raw)

        m1, m2 = result.m1, result.m2
        cam = dict(settings["camera"])
        if result.image is not None:
            cam["actual_size"] = [int(result.image.shape[1]), int(result.image.shape[0])]
        cam["source_label"] = result.source_label
        record = InspectionRecord(
            inspection_uuid=result.inspection_uuid, timestamp=result.timestamp,
            m1_status=m1.status.value, m2_status=m2.status.value, overall=result.overall.value,
            m1_nominal_mm=m1.spec.nominal_mm, m1_upper_tol_mm=m1.spec.upper_tol_mm,
            m1_lower_tol_mm=m1.spec.lower_tol_mm, m2_nominal_mm=m2.spec.nominal_mm,
            m2_upper_tol_mm=m2.spec.upper_tol_mm, m2_lower_tol_mm=m2.spec.lower_tol_mm,
            source_mode="IMAGE_TEST" if test_mode else "CAMERA", operator_decision=decision,
            m1_mm=m1.value_mm, m2_mm=m2.value_mm, m1_deviation_mm=m1.deviation_mm,
            m2_deviation_mm=m2.deviation_mm, m1_confidence=m1.confidence if m1.value_mm is not None else None,
            m2_confidence=m2.confidence if m2.value_mm is not None else None,
            calibration_version=result.calibration_version, camera_config=cam, image_path=image_path,
            error_message="; ".join(result.errors) or None)
        return self.database.insert(record)

    def save_capture(self, frame: Frame) -> Path:
        """Save a raw frame (Capture Image button) and return its path."""
        when = datetime.fromtimestamp(frame.timestamp)
        path = self._image_dir(when) / f"capture_{when:%H%M%S_%f}_{frame.frame_id}.png"
        if not cv2.imwrite(str(path), frame.image):
            raise OSError(f"Could not write {path}")
        log.info("Captured frame #%d to %s", frame.frame_id, path)
        return path
