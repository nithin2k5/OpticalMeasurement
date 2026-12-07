"""Persistence, versioning and validity checks for calibrations.

The active calibration lives in ``config/calibration.json``. Every saved
calibration gets the next version number and is also archived to
``config/calibration_history/calibration_vNNNN.json`` for traceability: each
inspection record stores the calibration version it was measured with.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

from calibration.calibrator import Calibration, CalibrationError
from core import paths
from core.config_manager import save_json_atomic

log = logging.getLogger(__name__)


class CalibrationState(str, Enum):
    VALID = "VALID"
    MISSING = "MISSING"
    INVALID = "INVALID"
    EXPIRED = "EXPIRED"
    RESOLUTION_MISMATCH = "RESOLUTION MISMATCH"


@dataclass
class CalibrationStatus:
    state: CalibrationState
    message: str
    calibration: Calibration | None = None

    @property
    def is_valid(self) -> bool:
        return self.state is CalibrationState.VALID


@dataclass
class CalibrationLimits:
    max_age_days: float = 30.0
    max_rms_error_mm: float = 0.10
    min_mm_per_px: float = 0.001
    max_mm_per_px: float = 5.0

    @classmethod
    def from_settings(cls, cal_settings: dict[str, Any]) -> "CalibrationLimits":
        return cls(max_age_days=float(cal_settings.get("max_age_days", 30)),
                   max_rms_error_mm=float(cal_settings.get("max_rms_error_mm", 0.1)),
                   min_mm_per_px=float(cal_settings.get("min_mm_per_px", 0.001)),
                   max_mm_per_px=float(cal_settings.get("max_mm_per_px", 5.0)))


def evaluate_calibration(cal: Calibration | None, limits: CalibrationLimits,
                         image_size: tuple[int, int] | None = None,
                         now: datetime | None = None) -> CalibrationStatus:
    """Decide whether ``cal`` may be used for production measurements."""
    if cal is None:
        return CalibrationStatus(CalibrationState.MISSING, "No calibration - calibrate before measuring")

    if not (limits.min_mm_per_px <= cal.mm_per_px <= limits.max_mm_per_px):
        return CalibrationStatus(CalibrationState.INVALID,
                                 f"Scale {cal.mm_per_px:.5f} mm/px outside the allowed range "
                                 f"[{limits.min_mm_per_px}, {limits.max_mm_per_px}]", cal)
    if cal.perspective_corrected and not cal.homography:
        return CalibrationStatus(CalibrationState.INVALID, "Perspective calibration lacks a homography", cal)
    if cal.rms_error_mm > limits.max_rms_error_mm:
        return CalibrationStatus(CalibrationState.INVALID,
                                 f"Calibration error {cal.rms_error_mm:.4f} mm exceeds the limit "
                                 f"{limits.max_rms_error_mm:.4f} mm", cal)
    if image_size is not None and tuple(image_size) != tuple(cal.image_size):
        return CalibrationStatus(CalibrationState.RESOLUTION_MISMATCH,
                                 f"Calibrated at {cal.image_size[0]}x{cal.image_size[1]}, "
                                 f"camera delivers {image_size[0]}x{image_size[1]}", cal)
    try:
        created = datetime.fromisoformat(cal.created_at)
    except ValueError:
        return CalibrationStatus(CalibrationState.INVALID, "Calibration timestamp unreadable", cal)
    now = now or datetime.now()
    if limits.max_age_days > 0 and now - created > timedelta(days=limits.max_age_days):
        return CalibrationStatus(CalibrationState.EXPIRED,
                                 f"Calibration from {created:%Y-%m-%d} is older than "
                                 f"{limits.max_age_days:g} days - recalibrate", cal)
    return CalibrationStatus(CalibrationState.VALID,
                             f"v{cal.version} {cal.method} {cal.mm_per_px:.5f} mm/px "
                             f"(RMS {cal.rms_error_mm:.4f} mm)", cal)


class CalibrationManager:
    """Loads, saves and validates the active calibration (thread-safe)."""

    def __init__(self, calibration_file: str | Path, history_dir: str | Path, limits: CalibrationLimits):
        self.file = paths.resolve(calibration_file)
        self.history_dir = paths.resolve(history_dir)
        self.limits = limits
        self._lock = threading.RLock()
        self._calibration: Calibration | None = None
        self._load_error: str | None = None
        self.load()

    def load(self) -> None:
        with self._lock:
            self._calibration, self._load_error = None, None
            if not self.file.exists():
                log.warning("No calibration file at %s", self.file)
                return
            try:
                with open(self.file, "r", encoding="utf-8") as fh:
                    self._calibration = Calibration.from_dict(json.load(fh))
                log.info("Loaded calibration v%s (%s)", self._calibration.version, self._calibration.method)
            except (OSError, json.JSONDecodeError, CalibrationError) as exc:
                self._load_error = f"Calibration file unreadable: {exc}"
                log.error(self._load_error)

    @property
    def calibration(self) -> Calibration | None:
        with self._lock:
            return self._calibration

    def status(self, image_size: tuple[int, int] | None = None) -> CalibrationStatus:
        with self._lock:
            if self._load_error:
                return CalibrationStatus(CalibrationState.INVALID, self._load_error)
            return evaluate_calibration(self._calibration, self.limits, image_size)

    def _next_version(self) -> int:
        version = self._calibration.version if self._calibration else 0
        if self.history_dir.exists():
            for f in self.history_dir.glob("calibration_v*.json"):
                try:
                    version = max(version, int(f.stem.split("_v")[-1]))
                except ValueError:
                    continue
        return version + 1

    def save(self, cal: Calibration) -> Calibration:
        """Assign the next version, archive and activate ``cal``. Returns the saved object."""
        with self._lock:
            cal.version = self._next_version()
            cal.created_at = datetime.now().isoformat(timespec="seconds")
            data = cal.to_dict()
            self.history_dir.mkdir(parents=True, exist_ok=True)
            save_json_atomic(self.history_dir / f"calibration_v{cal.version:04d}.json", data)
            save_json_atomic(self.file, data)
            self._calibration, self._load_error = cal, None
            log.info("Saved calibration v%d: %s, %.6f mm/px, RMS %.4f mm",
                     cal.version, cal.method, cal.mm_per_px, cal.rms_error_mm)
            return cal
