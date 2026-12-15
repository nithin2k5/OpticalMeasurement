"""Millimetre conversion, verdicts, manual correction, storage and reports."""
import copy
import sqlite3
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from camera.image_capture import InspectionTrigger
from core.calibration import CalibrationData
from core.config import AppSettings, load_settings, save_settings
from core.inspection_service import InspectionService, Job
from core.measurement_engine import MeasurementEngine, Status, classify
from database.db_manager import DatabaseManager
from database.models import InspectionRecord
from reports.report_generator import accuracy_report, export_csv, export_excel
from tests.conftest import part, scene
from tests.synthetic import render


@pytest.fixture(scope="module")
def nominal():
    return render(part(), scene())


def test_lengths_in_mm_and_pass(nominal, settings, calibration):
    img, truth = nominal
    r = MeasurementEngine(settings, calibration).inspect(img)
    assert r.overall is Status.PASS, r.errors
    assert r.cap_mm == pytest.approx(19.0, abs=0.075)  # 0.75 px at 0.1 mm/px
    assert r.foam_mm == pytest.approx(23.0, abs=0.075)
    assert r.cap_mm == pytest.approx(r.cap_px * 0.1, rel=1e-6)
    assert r.calibration_id == "CAL-TEST"


def test_fail_when_one_length_is_out_of_limits(nominal, settings, calibration):
    settings.tolerances.foam_min_mm, settings.tolerances.foam_max_mm = 10.0, 20.0
    r = MeasurementEngine(settings, calibration).inspect(nominal[0])
    assert r.cap_status is Status.PASS
    assert r.foam_status is Status.FAIL
    assert r.overall is Status.FAIL


def test_missing_calibration_gives_invalid_without_mm(nominal, settings):
    r = MeasurementEngine(settings, CalibrationData()).inspect(nominal[0])
    assert r.overall is Status.INVALID
    assert r.cap_mm is None and r.foam_mm is None
    assert r.cap_px is not None  # detection still shown in px
    assert any("calibration" in e.lower() for e in r.errors)


def test_resolution_mismatch_is_invalid(nominal, settings, calibration):
    calibration.image_size = [1920, 1080]
    r = MeasurementEngine(settings, calibration).inspect(nominal[0])
    assert r.overall is Status.INVALID
    assert r.cap_mm is None
    assert any("1920x1080" in e for e in r.errors)


def test_unconfigured_limits_are_invalid_not_pass(nominal, calibration):
    r = MeasurementEngine(AppSettings(), calibration).inspect(nominal[0])
    assert r.overall is Status.INVALID
    assert r.cap_mm is not None
    assert any("not configured" in e for e in r.errors)


def test_homography_calibration(nominal, settings):
    # Plane mapping that scales by 0.1 mm/px: same result as the plain scale.
    H = [[0.1, 0, 5.0], [0, 0.1, -3.0], [0, 0, 1]]
    cal = CalibrationData(calibration_id="CAL-H", method="chessboard_plane", homography=H, image_size=[900, 300])
    r = MeasurementEngine(settings, cal).inspect(nominal[0])
    assert r.cap_mm == pytest.approx(r.cap_px * 0.1, rel=1e-6)


def test_classify_limits():
    assert classify(10.0, 9.0, 11.0) is Status.PASS
    assert classify(9.0, 9.0, 11.0) is Status.PASS  # limits inclusive
    assert classify(11.01, 9.0, 11.0) is Status.FAIL
    assert classify(None, 9.0, 11.0) is Status.INVALID
    assert classify(10.0, None, 11.0) is Status.INVALID


def test_manual_correction_projects_onto_axis(nominal, settings, calibration):
    img, truth = nominal
    engine = MeasurementEngine(settings, calibration)
    auto = engine.inspect(img)
    n = auto.axis.n
    # Operator clicks slightly off the axis: positions along the axis are what count.
    pts = {k: tuple(np.asarray(truth[k]) + 7 * n * (-1) ** i) for i, k in enumerate(("P1", "P2", "P3"))}
    corr = engine.recompute_manual(auto, pts)
    assert corr.manual and corr.accepted
    assert corr.cap_mm == pytest.approx(19.0, abs=0.02)
    assert corr.foam_mm == pytest.approx(23.0, abs=0.02)
    for k in ("P1", "P2", "P3"):
        assert abs(auto.axis.project(corr.points[k])[1]) < 1e-6


def test_manual_correction_out_of_order_is_invalid(nominal, settings, calibration):
    engine = MeasurementEngine(settings, calibration)
    auto = engine.inspect(nominal[0])
    t = nominal[1]
    corr = engine.recompute_manual(auto, {"P1": t["P2"], "P2": t["P1"], "P3": t["P3"]})
    assert corr.overall is Status.INVALID
    assert corr.cap_mm is None


def test_manual_correction_after_failed_detection(settings, calibration):
    img, truth = render(part(), scene(blur_sigma=4.0))
    engine = MeasurementEngine(settings, calibration)
    auto = engine.inspect(img)
    assert not auto.accepted
    corr = engine.recompute_manual(auto, {k: tuple(truth[k]) for k in ("P1", "P2", "P3")})
    assert corr.overall is Status.PASS
    assert corr.cap_mm == pytest.approx(19.0, abs=0.01)


# ------------------------------------------------------------------ storage
def _record(**kw):
    base = dict(timestamp=datetime.now().isoformat(timespec="seconds"), cap_status="PASS", foam_status="PASS",
                overall_result="PASS", cap_length_mm=19.0, foam_length_mm=23.0)
    base.update(kw)
    return InspectionRecord(**base)


def test_database_roundtrip_and_filters(tmp_path):
    db = DatabaseManager(tmp_path / "t.db")
    old = (datetime.now() - timedelta(days=3)).isoformat(timespec="seconds")
    db.insert(_record())
    db.insert(_record(timestamp=old, cap_status="FAIL", overall_result="FAIL", cap_length_mm=25.0))
    db.insert(_record(cap_status="INVALID", foam_status="INVALID", overall_result="INVALID",
                      cap_length_mm=None, foam_length_mm=None))
    assert len(db.query()) == 3
    assert [r.overall_result for r in db.query(result="FAIL")] == ["FAIL"]
    assert len(db.query(date_from=date.today())) == 2
    assert len(db.query(date_to=date.today() - timedelta(days=1))) == 1
    s = db.summary(db.query())
    assert s["PASS"] == 1 and s["FAIL"] == 1 and s["INVALID"] == 1
    # history survives reopening
    assert len(DatabaseManager(tmp_path / "t.db").query()) == 3


def test_invalid_measurement_can_never_be_stored_as_pass(tmp_path):
    db = DatabaseManager(tmp_path / "t.db")
    with pytest.raises(ValueError):
        db.insert(_record(foam_status="INVALID", foam_length_mm=None))
    # ... not even by writing SQL directly: the schema enforces it too.
    with sqlite3.connect(tmp_path / "t.db") as con, pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO inspections (timestamp, cap_status, foam_status, overall_result) "
                    "VALUES ('2026-01-01T00:00:00', 'PASS', 'FAIL', 'PASS')")


def test_service_saves_images_and_record(tmp_path, nominal, settings, calibration):
    db = DatabaseManager(tmp_path / "t.db")
    service = InspectionService(MeasurementEngine(settings, calibration), db, tmp_path / "images")
    try:
        r = service.process(Job(nominal[0], "unit"))
        rec = db.get(r.record_id)
        assert rec.overall_result == "PASS"
        assert rec.cap_length_mm == pytest.approx(r.cap_mm)
        assert rec.calibration_id == "CAL-TEST"
        assert rec.p2_x == pytest.approx(r.points["P2"][0])
        assert (tmp_path / "images").exists()
        from pathlib import Path
        assert Path(rec.image_filename).is_file() and Path(rec.annotated_filename).is_file()

        corr = MeasurementEngine(settings, calibration).recompute_manual(
            r, {k: tuple(nominal[1][k]) for k in ("P1", "P2", "P3")})
        service.store_correction(corr)
        rec2 = db.get(r.record_id)
        assert rec2.manual_correction == 1
        assert len(db.query()) == 1  # corrected in place, not duplicated
    finally:
        service.shutdown()


def test_exports(tmp_path):
    recs = [_record(id=1), _record(id=2, cap_status="FAIL", overall_result="FAIL", cap_length_mm=21.0)]
    csv = export_csv(recs, tmp_path / "h.csv")
    df = pd.read_csv(csv, encoding="utf-8-sig")
    assert list(df["Overall"]) == ["PASS", "FAIL"]
    xlsx = export_excel(recs, tmp_path / "h.xlsx")
    sheets = pd.read_excel(xlsx, sheet_name=None)
    assert set(sheets) == {"Inspections", "Summary"}
    assert len(sheets["Inspections"]) == 2


def test_accuracy_report():
    df = pd.DataFrame({
        "part_id": ["a", "a", "a", "b", "b"],
        "measured_cap_mm": [19.1, 19.2, 19.0, 25.0, None],
        "actual_cap_mm": [19.0, 19.0, 19.0, 25.1, 25.1],
        "measured_foam_mm": [23.0, 23.1, 22.9, 30.2, 30.0],
        "actual_foam_mm": [23.0, 23.0, 23.0, 30.0, 30.0],
    })
    detail, summary = accuracy_report(df)
    cap = summary.set_index("Measurement").loc["Cap A"]
    assert cap["Measured"] == 4 and cap["Not measured (INVALID)"] == 1
    assert cap["Mean error / bias (mm)"] == pytest.approx((0.1 + 0.2 + 0.0 - 0.1) / 4)
    assert cap["Max abs error (mm)"] == pytest.approx(0.2)
    assert cap["Repeatability std (mm)"] == pytest.approx(0.1)  # part a: 19.1, 19.2, 19.0
    assert detail["cap_error_mm"].iloc[0] == pytest.approx(0.1)


# ------------------------------------------------------------------ live trigger
def test_motion_trigger_fires_once_per_part():
    t = InspectionTrigger("motion", motion_threshold=5.0, stable_frames=3)
    still = np.full((120, 160), 100, np.uint8)
    moved = still.copy()
    moved[30:90, 40:120] = 200
    fired = [t.update(still) for _ in range(10)]
    assert sum(fired) == 1  # the part present at start
    fired = [t.update(moved)] + [t.update(moved) for _ in range(10)]
    assert sum(fired) == 1  # the new part, once
    assert sum(t.update(moved) for _ in range(20)) == 0


def test_interval_and_manual_trigger():
    t = InspectionTrigger("interval", interval_s=2.0)
    f = np.zeros((10, 10), np.uint8)
    assert t.update(f, now=100.0)
    assert not t.update(f, now=101.0)
    assert t.update(f, now=102.5)
    m = InspectionTrigger("manual")
    assert not m.update(f)
    m.request()
    assert m.update(f) and not m.update(f)


def test_settings_roundtrip_and_validation(tmp_path):
    s = AppSettings()
    s.tolerances.cap_min_mm, s.tolerances.cap_max_mm = 5.0, 4.0
    assert any("Cap" in e for e in s.validate())
    s.tolerances.cap_max_mm = 6.0
    s.detection.roi = [0.1, 0.2, 0.9, 0.8]
    save_settings(s, tmp_path / "s.json")
    loaded = load_settings(tmp_path / "s.json")
    assert loaded == s
    assert not loaded.validate()
