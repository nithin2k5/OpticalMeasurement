"""CSV export of inspection records."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable

from core import paths
from database.models import CSV_COLUMNS, InspectionRecord

log = logging.getLogger(__name__)


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def export_csv(records: Iterable[InspectionRecord], path: str | Path) -> int:
    """Write records to a UTF-8 CSV (with BOM, so Excel opens it cleanly). Returns the row count."""
    out = paths.resolve(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow([header for _, header in CSV_COLUMNS])
        for rec in records:
            writer.writerow([_fmt(getattr(rec, attr)) for attr, _ in CSV_COLUMNS])
            count += 1
    log.info("Exported %d inspection records to %s", count, out)
    return count


def default_report_path(reports_dir: str | Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return paths.resolve(reports_dir) / f"inspection_report_{stamp}.csv"
