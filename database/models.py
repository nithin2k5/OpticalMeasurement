"""Inspection record model and SQLite schema."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from typing import Any

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_info (
    version     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS inspections (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_uuid     TEXT    NOT NULL UNIQUE,
    timestamp           TEXT    NOT NULL,           -- ISO-8601 local time
    m1_mm               REAL,
    m2_mm               REAL,
    m1_status           TEXT    NOT NULL,
    m2_status           TEXT    NOT NULL,
    overall             TEXT    NOT NULL,
    m1_nominal_mm       REAL    NOT NULL,
    m1_upper_tol_mm     REAL    NOT NULL,
    m1_lower_tol_mm     REAL    NOT NULL,
    m2_nominal_mm       REAL    NOT NULL,
    m2_upper_tol_mm     REAL    NOT NULL,
    m2_lower_tol_mm     REAL    NOT NULL,
    m1_deviation_mm     REAL,
    m2_deviation_mm     REAL,
    m1_confidence       REAL,
    m2_confidence       REAL,
    calibration_version INTEGER,
    camera_config       TEXT,                       -- JSON snapshot of the camera settings
    image_path          TEXT,
    source_mode         TEXT    NOT NULL,           -- CAMERA | IMAGE_TEST
    operator_decision   TEXT    NOT NULL,           -- ACCEPTED | REJECTED | AUTO
    error_message       TEXT
);

CREATE INDEX IF NOT EXISTS idx_inspections_timestamp ON inspections(timestamp);
CREATE INDEX IF NOT EXISTS idx_inspections_overall   ON inspections(overall);
"""


@dataclass
class InspectionRecord:
    """One row of the ``inspections`` table."""

    inspection_uuid: str
    timestamp: datetime
    m1_status: str
    m2_status: str
    overall: str
    m1_nominal_mm: float
    m1_upper_tol_mm: float
    m1_lower_tol_mm: float
    m2_nominal_mm: float
    m2_upper_tol_mm: float
    m2_lower_tol_mm: float
    source_mode: str
    operator_decision: str
    m1_mm: float | None = None
    m2_mm: float | None = None
    m1_deviation_mm: float | None = None
    m2_deviation_mm: float | None = None
    m1_confidence: float | None = None
    m2_confidence: float | None = None
    calibration_version: int | None = None
    camera_config: dict[str, Any] = field(default_factory=dict)
    image_path: str | None = None
    error_message: str | None = None
    id: int | None = None

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["timestamp"] = self.timestamp.isoformat(timespec="milliseconds")
        row["camera_config"] = json.dumps(self.camera_config, sort_keys=True)
        row.pop("id")
        return row

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "InspectionRecord":
        data = {f.name: row[f.name] for f in fields(cls) if f.name in row.keys()}
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        raw_cfg = data.get("camera_config")
        data["camera_config"] = json.loads(raw_cfg) if raw_cfg else {}
        return cls(**data)


#: Column order used for CSV export (header names are user-facing).
CSV_COLUMNS: list[tuple[str, str]] = [
    ("id", "Inspection ID"),
    ("inspection_uuid", "Inspection UUID"),
    ("timestamp", "Date/Time"),
    ("m1_mm", "M1 Measured (mm)"),
    ("m1_nominal_mm", "M1 Nominal (mm)"),
    ("m1_upper_tol_mm", "M1 Upper Tol (mm)"),
    ("m1_lower_tol_mm", "M1 Lower Tol (mm)"),
    ("m1_deviation_mm", "M1 Deviation (mm)"),
    ("m1_status", "M1 Status"),
    ("m2_mm", "M2 Measured (mm)"),
    ("m2_nominal_mm", "M2 Nominal (mm)"),
    ("m2_upper_tol_mm", "M2 Upper Tol (mm)"),
    ("m2_lower_tol_mm", "M2 Lower Tol (mm)"),
    ("m2_deviation_mm", "M2 Deviation (mm)"),
    ("m2_status", "M2 Status"),
    ("overall", "Overall Result"),
    ("calibration_version", "Calibration Version"),
    ("source_mode", "Source Mode"),
    ("operator_decision", "Operator Decision"),
    ("camera_config", "Camera Configuration"),
    ("image_path", "Image Path"),
    ("error_message", "Error"),
]
