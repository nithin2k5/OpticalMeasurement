"""Loading, validation and persistence of OptiLength 2D configuration.

Two JSON documents are managed:

* ``settings.json``            - camera, storage, calibration and UI settings.
* ``measurement_config.json``  - M1/M2 specifications, reference regions and
                                 image-processing parameters.

Every value written by the GUI goes through :func:`validate_settings` /
:func:`validate_measurement_config` before it is saved, so a corrupted or
out-of-range configuration never reaches the measurement engine.  Files are
written atomically (temporary file + rename) to survive power loss mid-write.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from core import paths

log = logging.getLogger(__name__)

REFERENCE_KEYS = ("R1", "R2", "R3")
MEASUREMENT_KEYS = ("M1", "M2")
#: Measurement definitions are fixed by the inspection task: M1 spans R1->R2,
#: M2 spans R2->R3.  R2 is the shared reference position.
MEASUREMENT_REFERENCES = {"M1": ("R1", "R2"), "M2": ("R2", "R3")}

DETECTION_METHODS = ("edge", "blob")
EDGE_POLARITIES = ("any", "rising", "falling")
EDGE_SELECTIONS = ("strongest", "first", "last")
THRESHOLD_MODES = ("otsu", "adaptive", "fixed")
CABLE_POLARITIES = ("dark", "light")
AXIS_MODES = ("auto", "fixed")
SOURCE_TYPES = ("camera", "image")


class ConfigError(ValueError):
    """Raised when a configuration document fails validation."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


# --------------------------------------------------------------------------- #
# Defaults (used to fill keys missing from older configuration files)
# --------------------------------------------------------------------------- #
DEFAULT_SETTINGS: dict[str, Any] = {
    "camera": {
        "source_type": "image",
        "device_index": 0,
        "backend": "auto",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "exposure": None,
        "autofocus": False,
        "sample_image_path": "storage/samples",
        "reconnect_interval_s": 2.0,
        "max_read_failures": 10,
    },
    "storage": {
        "captures_dir": "storage/captures",
        "reports_dir": "storage/reports",
        "database": "storage/inspections.db",
        "log_dir": "storage/logs",
        "save_inspection_images": True,
    },
    "calibration": {
        "file": "config/calibration.json",
        "history_dir": "config/calibration_history",
        "max_age_days": 30,
        "max_rms_error_mm": 0.10,
        "min_mm_per_px": 0.001,
        "max_mm_per_px": 5.0,
        "checkerboard_cols": 9,
        "checkerboard_rows": 6,
        "checkerboard_square_mm": 10.0,
    },
    "inspection": {
        "require_operator_accept": True,
        "fresh_frame_timeout_s": 3.0,
    },
    "ui": {"preview_interval_ms": 66},
    "security": {"config_pin_salt": "", "config_pin_hash": ""},
}

DEFAULT_MEASUREMENT_CONFIG: dict[str, Any] = {
    "measurements": {
        "M1": {"name": "Measurement 1", "nominal_mm": 80.0, "upper_tol_mm": 0.5, "lower_tol_mm": 0.5},
        "M2": {"name": "Measurement 2", "nominal_mm": 60.0, "upper_tol_mm": 0.5, "lower_tol_mm": 0.5},
    },
    "references": {
        "R1": {"label": "Reference 1", "roi": [220, 400, 160, 280], "method": "edge",
               "polarity": "any", "edge_select": "strongest"},
        "R2": {"label": "Reference 2", "roi": [1020, 400, 160, 280], "method": "edge",
               "polarity": "any", "edge_select": "strongest"},
        "R3": {"label": "Reference 3", "roi": [1620, 400, 160, 280], "method": "edge",
               "polarity": "any", "edge_select": "strongest"},
    },
    "processing": {
        "blur_kernel": 5,
        "threshold_mode": "otsu",
        "fixed_threshold": 128,
        "adaptive_block_size": 51,
        "adaptive_c": 5,
        "morph_kernel": 5,
        "canny_low": 20,
        "canny_high": 60,
        "cable_polarity": "dark",
        "cable_min_area_px": 5000,
        "cable_min_aspect": 4.0,
        "axis_mode": "auto",
        "fixed_axis_angle_deg": 0.0,
        "band_fraction": 0.7,
        "min_edge_strength": 8.0,
        "min_uniqueness": 0.25,
        "min_confidence": 0.5,
        "blob_min_area_px": 200,
        "blob_min_contrast": 30,
    },
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` recursively updated with ``override`` (inputs untouched)."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ConfigError([f"{path.name}: top-level JSON value must be an object"])
    return data


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write JSON to ``path`` atomically (write temp file, then replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_number(errors: list[str], where: str, value: Any, *, min_value: float | None = None,
                  max_value: float | None = None, integer: bool = False,
                  min_inclusive: bool = True) -> None:
    if not _is_number(value) or (integer and not float(value).is_integer()):
        errors.append(f"{where}: must be {'an integer' if integer else 'a number'} (got {value!r})")
        return
    if min_value is not None:
        if (min_inclusive and value < min_value) or (not min_inclusive and value <= min_value):
            op = ">=" if min_inclusive else ">"
            errors.append(f"{where}: must be {op} {min_value} (got {value})")
    if max_value is not None and value > max_value:
        errors.append(f"{where}: must be <= {max_value} (got {value})")


def _check_choice(errors: list[str], where: str, value: Any, choices: tuple[str, ...]) -> None:
    if value not in choices:
        errors.append(f"{where}: must be one of {', '.join(choices)} (got {value!r})")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_measurement_config(cfg: dict[str, Any],
                                image_size: tuple[int, int] | None = None) -> list[str]:
    """Validate a measurement configuration. Returns a list of error messages.

    ``image_size`` (width, height), when given, is used to check that every
    reference ROI lies fully inside the camera image.
    """
    errors: list[str] = []
    measurements = cfg.get("measurements", {})
    for key in MEASUREMENT_KEYS:
        spec = measurements.get(key)
        if not isinstance(spec, dict):
            errors.append(f"{key}: specification missing")
            continue
        _check_number(errors, f"{key} nominal length", spec.get("nominal_mm"),
                      min_value=0.0, min_inclusive=False, max_value=10000.0)
        _check_number(errors, f"{key} upper tolerance", spec.get("upper_tol_mm"), min_value=0.0)
        _check_number(errors, f"{key} lower tolerance", spec.get("lower_tol_mm"), min_value=0.0)
        if (_is_number(spec.get("nominal_mm")) and _is_number(spec.get("lower_tol_mm"))
                and spec["lower_tol_mm"] >= spec["nominal_mm"]):
            errors.append(f"{key}: lower tolerance must be smaller than the nominal length")

    references = cfg.get("references", {})
    for key in REFERENCE_KEYS:
        ref = references.get(key)
        if not isinstance(ref, dict):
            errors.append(f"{key}: reference definition missing")
            continue
        roi = ref.get("roi")
        if (not isinstance(roi, (list, tuple)) or len(roi) != 4
                or not all(_is_number(v) and float(v).is_integer() for v in roi)):
            errors.append(f"{key} ROI: must be four integers [x, y, width, height]")
        else:
            x, y, w, h = (int(v) for v in roi)
            if x < 0 or y < 0:
                errors.append(f"{key} ROI: x and y must be >= 0")
            if w < 8 or h < 8:
                errors.append(f"{key} ROI: width and height must be at least 8 px")
            if image_size is not None:
                img_w, img_h = image_size
                if x + w > img_w or y + h > img_h:
                    errors.append(f"{key} ROI: extends outside the {img_w}x{img_h} image")
        _check_choice(errors, f"{key} method", ref.get("method"), DETECTION_METHODS)
        _check_choice(errors, f"{key} polarity", ref.get("polarity"), EDGE_POLARITIES)
        _check_choice(errors, f"{key} edge selection", ref.get("edge_select"), EDGE_SELECTIONS)

    p = cfg.get("processing", {})
    _check_number(errors, "Blur kernel", p.get("blur_kernel"), min_value=1, max_value=31, integer=True)
    if _is_number(p.get("blur_kernel")) and int(p["blur_kernel"]) % 2 == 0:
        errors.append("Blur kernel: must be odd")
    _check_choice(errors, "Threshold mode", p.get("threshold_mode"), THRESHOLD_MODES)
    _check_number(errors, "Fixed threshold", p.get("fixed_threshold"), min_value=0, max_value=255, integer=True)
    _check_number(errors, "Adaptive block size", p.get("adaptive_block_size"), min_value=3, max_value=255,
                  integer=True)
    if _is_number(p.get("adaptive_block_size")) and int(p["adaptive_block_size"]) % 2 == 0:
        errors.append("Adaptive block size: must be odd")
    _check_number(errors, "Adaptive C", p.get("adaptive_c"), min_value=-50, max_value=50)
    _check_number(errors, "Morphology kernel", p.get("morph_kernel"), min_value=1, max_value=51, integer=True)
    _check_number(errors, "Canny low", p.get("canny_low"), min_value=0, max_value=1000)
    _check_number(errors, "Canny high", p.get("canny_high"), min_value=0, max_value=1000)
    if _is_number(p.get("canny_low")) and _is_number(p.get("canny_high")) and p["canny_low"] >= p["canny_high"]:
        errors.append("Canny thresholds: low must be smaller than high")
    _check_choice(errors, "Cable polarity", p.get("cable_polarity"), CABLE_POLARITIES)
    _check_number(errors, "Cable minimum area", p.get("cable_min_area_px"), min_value=1)
    _check_number(errors, "Cable minimum aspect", p.get("cable_min_aspect"), min_value=1.0)
    _check_choice(errors, "Axis mode", p.get("axis_mode"), AXIS_MODES)
    _check_number(errors, "Fixed axis angle", p.get("fixed_axis_angle_deg"), min_value=-90, max_value=90)
    _check_number(errors, "Band fraction", p.get("band_fraction"), min_value=0.05, max_value=1.0)
    _check_number(errors, "Minimum edge strength", p.get("min_edge_strength"), min_value=0.0)
    _check_number(errors, "Minimum uniqueness", p.get("min_uniqueness"), min_value=0.0, max_value=1.0)
    _check_number(errors, "Minimum confidence", p.get("min_confidence"), min_value=0.0, max_value=1.0)
    _check_number(errors, "Blob minimum area", p.get("blob_min_area_px"), min_value=1)
    _check_number(errors, "Blob minimum contrast", p.get("blob_min_contrast"), min_value=0, max_value=255)
    return errors


def validate_settings(settings: dict[str, Any]) -> list[str]:
    """Validate application settings. Returns a list of error messages."""
    errors: list[str] = []
    cam = settings.get("camera", {})
    _check_choice(errors, "Camera source", cam.get("source_type"), SOURCE_TYPES)
    _check_number(errors, "Camera device index", cam.get("device_index"), min_value=0, max_value=63, integer=True)
    _check_number(errors, "Camera width", cam.get("width"), min_value=160, max_value=10000, integer=True)
    _check_number(errors, "Camera height", cam.get("height"), min_value=120, max_value=10000, integer=True)
    _check_number(errors, "Camera FPS", cam.get("fps"), min_value=1, max_value=240)
    if cam.get("exposure") is not None:
        _check_number(errors, "Camera exposure", cam.get("exposure"), min_value=-20, max_value=100000)
    _check_number(errors, "Reconnect interval", cam.get("reconnect_interval_s"), min_value=0.1, max_value=60)
    _check_number(errors, "Max read failures", cam.get("max_read_failures"), min_value=1, max_value=1000,
                  integer=True)

    cal = settings.get("calibration", {})
    _check_number(errors, "Calibration max age", cal.get("max_age_days"), min_value=0, max_value=3650)
    _check_number(errors, "Calibration max RMS error", cal.get("max_rms_error_mm"), min_value=0.0,
                  min_inclusive=False)
    _check_number(errors, "Min mm/px", cal.get("min_mm_per_px"), min_value=0.0, min_inclusive=False)
    _check_number(errors, "Max mm/px", cal.get("max_mm_per_px"), min_value=0.0, min_inclusive=False)
    if (_is_number(cal.get("min_mm_per_px")) and _is_number(cal.get("max_mm_per_px"))
            and cal["min_mm_per_px"] >= cal["max_mm_per_px"]):
        errors.append("Calibration mm/px range: minimum must be smaller than maximum")
    _check_number(errors, "Checkerboard columns", cal.get("checkerboard_cols"), min_value=2, max_value=50,
                  integer=True)
    _check_number(errors, "Checkerboard rows", cal.get("checkerboard_rows"), min_value=2, max_value=50,
                  integer=True)
    _check_number(errors, "Checkerboard square size", cal.get("checkerboard_square_mm"), min_value=0.0,
                  min_inclusive=False)

    insp = settings.get("inspection", {})
    if not isinstance(insp.get("require_operator_accept"), bool):
        errors.append("Require operator accept: must be true or false")
    _check_number(errors, "Fresh frame timeout", insp.get("fresh_frame_timeout_s"), min_value=0.1, max_value=60)
    _check_number(errors, "Preview interval", settings.get("ui", {}).get("preview_interval_ms"),
                  min_value=10, max_value=2000, integer=True)
    return errors


# --------------------------------------------------------------------------- #
# Manager
# --------------------------------------------------------------------------- #
class ConfigManager:
    """Thread-safe owner of the two configuration documents."""

    def __init__(self, settings_file: Path | None = None, measurement_file: Path | None = None):
        self.settings_file = Path(settings_file or paths.SETTINGS_FILE)
        self.measurement_file = Path(measurement_file or paths.MEASUREMENT_CONFIG_FILE)
        self._lock = threading.RLock()
        self._settings: dict[str, Any] = {}
        self._measurement: dict[str, Any] = {}
        self._session: dict[str, dict[str, Any]] = {}
        self.reload()

    # -- loading --------------------------------------------------------- #
    def reload(self) -> None:
        """(Re)load both documents from disk, falling back to defaults if absent."""
        with self._lock:
            self._settings = self._load(self.settings_file, DEFAULT_SETTINGS, validate_settings)
            self._measurement = self._load(self.measurement_file, DEFAULT_MEASUREMENT_CONFIG,
                                           validate_measurement_config)

    @staticmethod
    def _load(path: Path, defaults: dict[str, Any], validator) -> dict[str, Any]:
        if not path.exists():
            log.warning("Configuration file %s not found - using defaults", path)
            return copy.deepcopy(defaults)
        merged = deep_merge(defaults, load_json(path))
        errors = validator(merged)
        if errors:
            raise ConfigError([f"{path.name}: {e}" for e in errors])
        return merged

    # -- session overrides (command-line options; never written to disk) -- #
    def set_session_overrides(self, overrides: dict[str, dict[str, Any]]) -> None:
        """Override settings for this session only, e.g. ``{"camera": {"source_type": "image"}}``."""
        merged = deep_merge(self._settings, overrides)
        errors = validate_settings(merged)
        if errors:
            raise ConfigError(errors)
        with self._lock:
            self._session = copy.deepcopy(overrides)

    @property
    def session_overrides(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._session)

    # -- accessors (return copies so callers cannot mutate shared state) -- #
    @property
    def settings(self) -> dict[str, Any]:
        """Effective settings: persisted values with session overrides applied."""
        with self._lock:
            return deep_merge(self._settings, self._session)

    @property
    def persisted_settings(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._settings)

    @property
    def measurement(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._measurement)

    # -- saving ---------------------------------------------------------- #
    def save_settings(self, settings: dict[str, Any]) -> None:
        """Persist effective ``settings``.

        Values that still equal a session override keep their persisted value,
        so a ``--test-mode`` session never silently switches the station to test
        mode for good. A value the operator changed explicitly is saved, and the
        override for that key is dropped so the change takes effect.
        """
        errors = validate_settings(settings)
        if errors:
            raise ConfigError(errors)
        with self._lock:
            to_save = copy.deepcopy(settings)
            session = copy.deepcopy(self._session)
            for section, values in self._session.items():
                for key, value in values.items():
                    if to_save.get(section, {}).get(key) == value:
                        to_save[section][key] = copy.deepcopy(self._settings.get(section, {}).get(key))
                    else:
                        session[section].pop(key, None)
            save_json_atomic(self.settings_file, to_save)
            self._settings = to_save
            self._session = {k: v for k, v in session.items() if v}
        log.info("Application settings saved to %s", self.settings_file)

    def save_measurement(self, cfg: dict[str, Any], image_size: tuple[int, int] | None = None) -> None:
        errors = validate_measurement_config(cfg, image_size)
        if errors:
            raise ConfigError(errors)
        with self._lock:
            save_json_atomic(self.measurement_file, cfg)
            self._measurement = copy.deepcopy(cfg)
        log.info("Measurement configuration saved to %s", self.measurement_file)
