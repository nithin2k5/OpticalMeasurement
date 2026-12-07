"""Tests: configuration validation and persistence."""

from __future__ import annotations

import copy
import json

import pytest

from core.config_manager import (DEFAULT_MEASUREMENT_CONFIG, DEFAULT_SETTINGS, ConfigError, ConfigManager,
                                 validate_measurement_config, validate_settings)
from core.paths import MEASUREMENT_CONFIG_FILE, SETTINGS_FILE


def test_shipped_configuration_is_valid():
    assert validate_settings(json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))) == []
    cfg = json.loads(MEASUREMENT_CONFIG_FILE.read_text(encoding="utf-8"))
    assert validate_measurement_config(cfg, (1920, 1080)) == []


def test_defaults_are_valid():
    assert validate_settings(DEFAULT_SETTINGS) == []
    assert validate_measurement_config(DEFAULT_MEASUREMENT_CONFIG) == []


@pytest.mark.parametrize("path,value,fragment", [
    (("measurements", "M1", "nominal_mm"), 0, "M1 nominal"),
    (("measurements", "M2", "upper_tol_mm"), -0.1, "M2 upper"),
    (("measurements", "M1", "lower_tol_mm"), 100.0, "smaller than the nominal"),
    (("measurements", "M1", "nominal_mm"), "80", "number"),
    (("references", "R2", "roi"), [0, 0, 4, 100], "at least 8"),
    (("references", "R1", "roi"), [0, 0, 10], "four integers"),
    (("references", "R3", "method"), "magic", "method"),
    (("processing", "blur_kernel"), 4, "odd"),
    (("processing", "canny_low"), 200, "low must be smaller"),
    (("processing", "min_confidence"), 1.5, "Minimum confidence"),
])
def test_measurement_validation_errors(path, value, fragment):
    cfg = copy.deepcopy(DEFAULT_MEASUREMENT_CONFIG)
    target = cfg
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    errors = validate_measurement_config(cfg)
    assert any(fragment in e for e in errors), errors


def test_roi_outside_image():
    cfg = copy.deepcopy(DEFAULT_MEASUREMENT_CONFIG)
    cfg["references"]["R3"]["roi"] = [1800, 400, 200, 100]
    assert any("outside" in e for e in validate_measurement_config(cfg, (1920, 1080)))


@pytest.mark.parametrize("section,key,value", [("camera", "width", 50), ("camera", "source_type", "x"),
                                               ("calibration", "max_rms_error_mm", 0),
                                               ("inspection", "require_operator_accept", "yes")])
def test_settings_validation_errors(section, key, value):
    s = copy.deepcopy(DEFAULT_SETTINGS)
    s[section][key] = value
    assert validate_settings(s)


def test_save_and_reload(tmp_path):
    mgr = ConfigManager(tmp_path / "s.json", tmp_path / "m.json")      # files absent -> defaults
    cfg = mgr.measurement
    cfg["measurements"]["M1"]["nominal_mm"] = 123.4
    mgr.save_measurement(cfg)
    assert ConfigManager(tmp_path / "s.json", tmp_path / "m.json").measurement["measurements"]["M1"][
        "nominal_mm"] == 123.4


def test_invalid_save_is_rejected_and_file_untouched(tmp_path):
    mgr = ConfigManager(tmp_path / "s.json", tmp_path / "m.json")
    mgr.save_measurement(mgr.measurement)
    before = (tmp_path / "m.json").read_text()
    bad = mgr.measurement
    bad["measurements"]["M2"]["nominal_mm"] = -1
    with pytest.raises(ConfigError):
        mgr.save_measurement(bad)
    assert (tmp_path / "m.json").read_text() == before


def test_missing_keys_filled_from_defaults(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({"measurements": {"M1": {"nominal_mm": 50.0}}}))
    mgr = ConfigManager(tmp_path / "s.json", tmp_path / "m.json")
    assert mgr.measurement["measurements"]["M1"]["nominal_mm"] == 50.0
    assert mgr.measurement["measurements"]["M1"]["upper_tol_mm"] == 0.5
    assert "R3" in mgr.measurement["references"]


def test_accessors_return_copies(tmp_path):
    mgr = ConfigManager(tmp_path / "s.json", tmp_path / "m.json")
    mgr.measurement["measurements"]["M1"]["nominal_mm"] = 1.0
    assert mgr.measurement["measurements"]["M1"]["nominal_mm"] == 80.0


def test_session_override_not_persisted(tmp_path):
    mgr = ConfigManager(tmp_path / "s.json", tmp_path / "m.json")
    base = mgr.settings
    base["camera"]["source_type"] = "camera"
    mgr.save_settings(base)

    mgr.set_session_overrides({"camera": {"source_type": "image"}})
    assert mgr.settings["camera"]["source_type"] == "image"          # effective for this session
    edited = mgr.settings
    edited["ui"]["preview_interval_ms"] = 100                         # operator edits something else
    mgr.save_settings(edited)
    on_disk = json.loads((tmp_path / "s.json").read_text())
    assert on_disk["camera"]["source_type"] == "camera"               # override not written
    assert on_disk["ui"]["preview_interval_ms"] == 100
    assert mgr.settings["camera"]["source_type"] == "image"           # still overridden in session


def test_explicit_change_replaces_session_override(tmp_path):
    mgr = ConfigManager(tmp_path / "s.json", tmp_path / "m.json")
    mgr.set_session_overrides({"camera": {"source_type": "image", "device_index": 3}})
    edited = mgr.settings
    edited["camera"]["device_index"] = 5                              # operator chose a value explicitly
    mgr.save_settings(edited)
    on_disk = json.loads((tmp_path / "s.json").read_text())
    assert on_disk["camera"]["device_index"] == 5
    assert mgr.settings["camera"]["device_index"] == 5
    assert mgr.session_overrides == {"camera": {"source_type": "image"}}


def test_invalid_session_override_rejected(tmp_path):
    mgr = ConfigManager(tmp_path / "s.json", tmp_path / "m.json")
    with pytest.raises(ConfigError):
        mgr.set_session_overrides({"camera": {"source_type": "webcam"}})
