"""Tests: database record creation, filtering, CSV generation, service persistence."""

from __future__ import annotations

import copy
import csv
import uuid
from datetime import date, datetime, timedelta

import pytest

from calibration.calibration_manager import CalibrationLimits, CalibrationManager
from calibration.calibrator import calibrate_two_point
from core import paths
from core.config_manager import DEFAULT_SETTINGS, ConfigManager, save_json_atomic
from core.inspection_service import DECISION_ACCEPTED, InspectionService
from database.db_manager import DatabaseManager
from database.models import CSV_COLUMNS, InspectionRecord
from database.report_exporter import export_csv
from tests.conftest import render
from vision.camera import Frame


def make_record(ts: datetime, overall="OK", m1=80.0, m2=60.0, **kw) -> InspectionRecord:
    base = dict(inspection_uuid=uuid.uuid4().hex, timestamp=ts, m1_status="OK", m2_status="OK", overall=overall,
                m1_nominal_mm=80, m1_upper_tol_mm=0.5, m1_lower_tol_mm=0.5, m2_nominal_mm=60,
                m2_upper_tol_mm=0.5, m2_lower_tol_mm=0.5, source_mode="CAMERA", operator_decision="ACCEPTED",
                m1_mm=m1, m2_mm=m2, calibration_version=4, camera_config={"width": 1920, "height": 1080},
                image_path="storage/captures/x.png")
    base.update(kw)
    return InspectionRecord(**base)


@pytest.fixture
def db(tmp_path):
    return DatabaseManager(tmp_path / "test.db")


def test_record_creation(db):
    rec = make_record(datetime(2026, 5, 1, 10, 30), m1=80.123, m2=None, m2_status="ERROR", overall="ERROR",
                      error_message="R3 not found")
    rec_id = db.insert(rec)
    assert rec_id == rec.id == 1
    loaded = db.get(rec_id)
    assert loaded.m1_mm == pytest.approx(80.123)
    assert loaded.m2_mm is None
    assert loaded.overall == "ERROR" and loaded.m2_status == "ERROR"
    assert loaded.calibration_version == 4
    assert loaded.camera_config == {"width": 1920, "height": 1080}
    assert loaded.timestamp == datetime(2026, 5, 1, 10, 30)
    assert db.count() == 1


def test_duplicate_uuid_rejected(db):
    rec = make_record(datetime.now())
    db.insert(rec)
    from database.db_manager import DatabaseError
    with pytest.raises(DatabaseError):
        db.insert(copy.copy(rec))


def test_filter_by_date_and_result(db):
    day = datetime(2026, 6, 10, 23, 59, 59)
    db.insert(make_record(day - timedelta(days=1), "OK"))
    db.insert(make_record(day, "NG"))
    db.insert(make_record(day.replace(hour=0, minute=0, second=0), "OK"))
    db.insert(make_record(day + timedelta(seconds=2), "OK"))       # next day

    on_day = db.query(start=date(2026, 6, 10), end=date(2026, 6, 10))
    assert len(on_day) == 2                                            # end date is inclusive
    assert on_day[0].timestamp > on_day[1].timestamp                   # newest first
    assert [r.overall for r in db.query(overall="NG")] == ["NG"]
    assert len(db.query(start=date(2026, 6, 11))) == 1
    assert len(db.query()) == 4


def test_csv_generation(db, tmp_path):
    db.insert(make_record(datetime(2026, 7, 1, 8, 0), "OK", m1=80.1, m2=59.95))
    db.insert(make_record(datetime(2026, 7, 1, 9, 0), "NG", m1=81.0, m2=60.0, m1_status="NG"))
    out = tmp_path / "reports" / "r.csv"
    n = export_csv(db.query(), out)
    assert n == 2
    with open(out, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == [h for _, h in CSV_COLUMNS]
    header = rows[0]
    first = dict(zip(header, rows[1]))
    assert first["Overall Result"] == "NG"
    assert first["M1 Measured (mm)"] == "81.0000"
    assert first["M1 Status"] == "NG"
    assert first["Date/Time"] == "2026-07-01 09:00:00"
    assert '"width": 1920' in first["Camera Configuration"]


def test_csv_empty(tmp_path):
    out = tmp_path / "empty.csv"
    assert export_csv([], out) == 0
    assert out.read_text(encoding="utf-8-sig").strip() == ",".join(h for _, h in CSV_COLUMNS)


def test_service_records_inspection(tmp_path, measurement_config):
    """Full path: frame -> engine -> image files -> database row."""
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    settings["storage"]["captures_dir"] = str(tmp_path / "captures")
    save_json_atomic(tmp_path / "settings.json", settings)
    save_json_atomic(tmp_path / "measurement.json", measurement_config)
    config = ConfigManager(tmp_path / "settings.json", tmp_path / "measurement.json")
    cal_mgr = CalibrationManager(tmp_path / "cal.json", tmp_path / "hist", CalibrationLimits())
    cal_mgr.save(calibrate_two_point((0, 0), (1000, 0), 100.0, (1920, 1080)))
    service = InspectionService(config, cal_mgr, DatabaseManager(tmp_path / "db.sqlite"))

    img, _ = render(seed=61)
    result = service.inspect(Frame(img, 7, datetime.now().timestamp(), "test", True))
    assert result.overall.value == "OK"
    rec_id = service.record(result, DECISION_ACCEPTED, test_mode=True)
    rec = service.database.get(rec_id)
    assert rec.source_mode == "IMAGE_TEST" and rec.operator_decision == "ACCEPTED"
    assert rec.calibration_version == 1
    assert rec.m1_mm == pytest.approx(80.0, abs=0.05)
    assert rec.image_path and paths.resolve(rec.image_path).exists()
    assert len(list((tmp_path / "captures").rglob("*_overlay.jpg"))) == 1
