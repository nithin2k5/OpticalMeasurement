"""Inspection record and SQLite schema."""
from __future__ import annotations

from dataclasses import dataclass, fields

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         TEXT    NOT NULL,
    source            TEXT,
    image_filename    TEXT,
    annotated_filename TEXT,
    cap_length_mm     REAL,
    foam_length_mm    REAL,
    cap_length_px     REAL,
    foam_length_px    REAL,
    cap_status        TEXT    NOT NULL CHECK (cap_status  IN ('PASS', 'FAIL', 'INVALID')),
    foam_status       TEXT    NOT NULL CHECK (foam_status IN ('PASS', 'FAIL', 'INVALID')),
    overall_result    TEXT    NOT NULL CHECK (overall_result IN ('PASS', 'FAIL', 'INVALID')),
    confidence        REAL,
    calibration_id    TEXT,
    mm_per_pixel      REAL,
    cap_min_mm        REAL,
    cap_max_mm        REAL,
    foam_min_mm       REAL,
    foam_max_mm       REAL,
    p1_x REAL, p1_y REAL, p2_x REAL, p2_y REAL, p3_x REAL, p3_y REAL,
    manual_correction INTEGER NOT NULL DEFAULT 0,
    message           TEXT,
    -- A PASS must be backed by two measured lengths that both passed.
    CHECK (overall_result <> 'PASS' OR (cap_status = 'PASS' AND foam_status = 'PASS'
           AND cap_length_mm IS NOT NULL AND foam_length_mm IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS idx_inspections_timestamp ON inspections (timestamp);
CREATE INDEX IF NOT EXISTS idx_inspections_result ON inspections (overall_result);
"""


@dataclass
class InspectionRecord:
    timestamp: str
    cap_status: str
    foam_status: str
    overall_result: str
    source: str | None = None
    image_filename: str | None = None
    annotated_filename: str | None = None
    cap_length_mm: float | None = None
    foam_length_mm: float | None = None
    cap_length_px: float | None = None
    foam_length_px: float | None = None
    confidence: float | None = None
    calibration_id: str | None = None
    mm_per_pixel: float | None = None
    cap_min_mm: float | None = None
    cap_max_mm: float | None = None
    foam_min_mm: float | None = None
    foam_max_mm: float | None = None
    p1_x: float | None = None
    p1_y: float | None = None
    p2_x: float | None = None
    p2_y: float | None = None
    p3_x: float | None = None
    p3_y: float | None = None
    manual_correction: int = 0
    message: str | None = None
    id: int | None = None

    @classmethod
    def columns(cls) -> list[str]:
        return [f.name for f in fields(cls) if f.name != "id"]

    def validate(self) -> None:
        """Refuse a PASS that is not backed by two passing measurements."""
        if self.overall_result == "PASS" and not (
                self.cap_status == "PASS" and self.foam_status == "PASS"
                and self.cap_length_mm is not None and self.foam_length_mm is not None):
            raise ValueError("Refusing to store PASS without two measured, passing lengths.")

    @classmethod
    def from_result(cls, result, image_path: str | None = None, annotated_path: str | None = None) -> "InspectionRecord":
        """Build from a ``core.measurement_engine.InspectionResult``."""
        pts = result.points if (result.points and result.accepted) else {}

        def xy(k, i):
            return float(pts[k][i]) if k in pts else None

        lim = result.limits
        return cls(
            timestamp=result.timestamp.isoformat(timespec="seconds"),
            source=result.source,
            image_filename=image_path,
            annotated_filename=annotated_path,
            cap_length_mm=result.cap_mm,
            foam_length_mm=result.foam_mm,
            cap_length_px=result.cap_px,
            foam_length_px=result.foam_px,
            cap_status=result.cap_status.value,
            foam_status=result.foam_status.value,
            overall_result=result.overall.value,
            confidence=round(float(result.confidence), 4),
            calibration_id=result.calibration_id,
            mm_per_pixel=result.mm_per_pixel,
            cap_min_mm=lim.cap_min_mm, cap_max_mm=lim.cap_max_mm,
            foam_min_mm=lim.foam_min_mm, foam_max_mm=lim.foam_max_mm,
            p1_x=xy("P1", 0), p1_y=xy("P1", 1), p2_x=xy("P2", 0), p2_y=xy("P2", 1),
            p3_x=xy("P3", 0), p3_y=xy("P3", 1),
            manual_correction=int(result.manual),
            message="; ".join(result.errors + result.warnings) or None,
        )
