"""SQLite storage of inspection history (thread-safe, one connection per call)."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path

from database.models import SCHEMA, InspectionRecord


class DatabaseManager:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def ping(self) -> bool:
        try:
            with self._connect() as con:
                con.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False

    def insert(self, rec: InspectionRecord) -> int:
        rec.validate()
        cols = InspectionRecord.columns()
        values = [getattr(rec, c) for c in cols]
        sql = f"INSERT INTO inspections ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
        with self._lock, self._connect() as con:
            cur = con.execute(sql, values)
            rec.id = int(cur.lastrowid)
            return rec.id

    def update(self, record_id: int, rec: InspectionRecord) -> None:
        """Replace a record's measured fields (used after manual correction)."""
        rec.validate()
        cols = [c for c in InspectionRecord.columns() if c not in ("timestamp", "source", "image_filename")]
        sql = f"UPDATE inspections SET {', '.join(f'{c} = ?' for c in cols)} WHERE id = ?"
        with self._lock, self._connect() as con:
            con.execute(sql, [getattr(rec, c) for c in cols] + [record_id])

    def get(self, record_id: int) -> InspectionRecord | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM inspections WHERE id = ?", (record_id,)).fetchone()
        return InspectionRecord(**dict(row)) if row else None

    def query(self, date_from: date | None = None, date_to: date | None = None,
              result: str | None = None, limit: int | None = 5000) -> list[InspectionRecord]:
        """Records newest first. ``date_to`` is inclusive."""
        where, args = [], []
        if date_from:
            where.append("timestamp >= ?")
            args.append(datetime.combine(date_from, datetime.min.time()).isoformat())
        if date_to:
            where.append("timestamp < ?")
            args.append(datetime.combine(date_to + timedelta(days=1), datetime.min.time()).isoformat())
        if result and result != "ALL":
            where.append("overall_result = ?")
            args.append(result)
        sql = "SELECT * FROM inspections"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY timestamp DESC, id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._connect() as con:
            rows = con.execute(sql, args).fetchall()
        return [InspectionRecord(**dict(r)) for r in rows]

    def summary(self, records: list[InspectionRecord]) -> dict:
        n = len(records)
        counts = {k: sum(1 for r in records if r.overall_result == k) for k in ("PASS", "FAIL", "INVALID")}
        return {"total": n, **counts, "pass_rate": (counts["PASS"] / n) if n else 0.0}


def records_to_dicts(records: list[InspectionRecord]) -> list[dict]:
    return [asdict(r) for r in records]
