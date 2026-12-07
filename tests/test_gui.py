"""Dashboard integration tests: calibration gate, stale results, operator decisions.

These tests create real Tk windows. They are skipped automatically when no
display is available (for example a headless CI agent).
"""

from __future__ import annotations

import copy
import gc
import time
import tkinter as tk

import cv2
import pytest

from calibration.calibration_manager import CalibrationLimits, CalibrationManager
from calibration.calibrator import calibrate_two_point
from core.config_manager import DEFAULT_SETTINGS, ConfigManager, save_json_atomic
from core.inspection_service import InspectionService
from database.db_manager import DatabaseManager
from tests.conftest import render


@pytest.fixture(scope="module")
def tk_app():
    """One Tcl/Tk interpreter per module: repeatedly creating and destroying Tk
    interpreters in one process intermittently fails on Windows ("Can't find a
    usable tk.tcl"). The application itself only ever creates one."""
    try:
        app = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display available for Tk ({exc})")
    app.withdraw()
    yield app
    app.destroy()
    gc.collect()      # finalise Tk objects here, on the Tk thread (see app/dashboard.py)


@pytest.fixture
def tk_root(tk_app):
    """A fresh top-level window acting as the dashboard root for each test."""
    win = tk.Toplevel(tk_app)
    yield win
    try:
        win.destroy()
    except tk.TclError:
        pass
    gc.collect()


def pump(root, predicate, timeout=10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        root.update()
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def dashboard(tk_root, tmp_path, measurement_config, monkeypatch):
    from app import dashboard as dash_mod

    samples = tmp_path / "samples"
    samples.mkdir()
    img, _ = render(seed=71)
    cv2.imwrite(str(samples / "a_ok.png"), img)

    settings = copy.deepcopy(DEFAULT_SETTINGS)
    settings["camera"]["sample_image_path"] = str(samples)
    settings["storage"]["captures_dir"] = str(tmp_path / "captures")
    save_json_atomic(tmp_path / "settings.json", settings)
    save_json_atomic(tmp_path / "measurement.json", measurement_config)
    config = ConfigManager(tmp_path / "settings.json", tmp_path / "measurement.json")
    cal = CalibrationManager(tmp_path / "cal.json", tmp_path / "hist", CalibrationLimits())
    service = InspectionService(config, cal, DatabaseManager(tmp_path / "db.sqlite"))

    asked = []
    monkeypatch.setattr(dash_mod.messagebox, "askyesno", lambda *a, **k: asked.append(a[0]) or False)
    monkeypatch.setattr(dash_mod.messagebox, "showwarning", lambda *a, **k: asked.append(a[0]))
    monkeypatch.setattr(dash_mod.messagebox, "showerror", lambda *a, **k: asked.append(a[0]))
    d = dash_mod.Dashboard(tk_root, config, service)
    d.asked = asked
    assert pump(tk_root, lambda: d.camera.is_streaming), "test-mode source did not start"
    yield d
    d._pending = None
    if not d._closing:
        d.close()


def _calibrate(d):
    d.service.calibration.save(calibrate_two_point((0, 0), (1000, 0), 100.0, (1920, 1080)))


def test_inspection_blocked_without_calibration(dashboard):
    seq = dashboard._seq
    dashboard.start_inspection()
    assert dashboard.asked == ["Calibration required"]
    assert dashboard._seq == seq and not dashboard._busy
    assert dashboard.service.database.count() == 0


def test_accept_stores_record(dashboard):
    _calibrate(dashboard)
    dashboard.start_inspection()
    assert dashboard._busy
    assert pump(dashboard.root, lambda: dashboard._pending is not None)
    result, test_mode = dashboard._pending
    assert test_mode and result.overall.value == "OK"
    assert str(dashboard.start_btn.cget("state")) == "disabled"      # no new inspection until reviewed
    dashboard.decide("ACCEPTED")
    assert pump(dashboard.root, lambda: dashboard.service.database.count() == 1)
    rec = dashboard.service.database.query()[0]
    assert rec.operator_decision == "ACCEPTED" and rec.source_mode == "IMAGE_TEST"


def test_reject_is_recorded_as_rejected(dashboard):
    _calibrate(dashboard)
    dashboard.start_inspection()
    assert pump(dashboard.root, lambda: dashboard._pending is not None)
    dashboard.decide("REJECTED")
    assert pump(dashboard.root, lambda: dashboard.service.database.count() == 1)
    assert dashboard.service.database.query()[0].operator_decision == "REJECTED"


def test_stale_result_is_discarded(dashboard):
    _calibrate(dashboard)
    dashboard.start_inspection()
    dashboard._invalidate("configuration changed")          # e.g. tolerances edited mid-inspection
    time.sleep(1.5)
    pump(dashboard.root, lambda: False, timeout=1.0)
    assert dashboard._pending is None
    assert dashboard.overall._label.cget("text") == "NOT MEASURED"


def test_auto_store_when_review_disabled(dashboard):
    _calibrate(dashboard)
    settings = dashboard.config.settings
    settings["inspection"]["require_operator_accept"] = False
    dashboard.config.save_settings(settings)
    dashboard.start_inspection()
    assert pump(dashboard.root, lambda: dashboard.service.database.count() == 1)
    assert dashboard.service.database.query()[0].operator_decision == "AUTO"
    assert dashboard._pending is None
