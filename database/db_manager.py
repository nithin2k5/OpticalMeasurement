"""SQLite access layer for inspection records.

A new connection is opened per operation, so the manager can be used safely
from the GUI thread and from worker threads at the same time. SQLite
serialises writers; WAL mode lets the history window read while inspections
are being written.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterator

from core import paths
from database.models import SCHEMA_SQL, SCHEMA_VERSION, InspectionRecord

log = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    pass


class DatabaseManager:
    def __init__(self, db_path: str | Path):
        self.path = paths.resolve(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(str(exc)) from exc
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA_SQL)
            row = conn.execute("SELECT version FROM schema_info").fetchone()
            if row is None:
                conn.execute("INSERT INTO schema_info(version) VALUES (?)", (SCHEMA_VERSION,))
            elif row["version"] > SCHEMA_VERSION:
                raise DatabaseError(f"Database schema v{row['version']} is newer than this software "
                                    f"(v{SCHEMA_VERSION})")
        log.info("Inspection database ready at %s", self.path)

    # ------------------------------------------------------------------ #
    def insert(self, record: InspectionRecord) -> int:
        row = record.to_row()
        cols = ", ".join(row)
        params = ", ".join(f":{c}" for c in row)
        with self._write_lock, self._connect() as conn:
            cur = conn.execute(f"INSERT INTO inspections ({cols}) VALUES ({params})", row)
            record.id = int(cur.lastrowid)
        log.info("Stored inspection #%d (%s, %s)", record.id, record.overall, record.operator_decision)
        return record.id

    def get(self, record_id: int) -> InspectionRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM inspections WHERE id = ?", (record_id,)).fetchone()
        return InspectionRecord.from_row(dict(row)) if row else None

    def query(self, start: date | None = None, end: date | None = None, overall: str | None = None,
              decision: str | None = None, limit: int | None = 5000) -> list[InspectionRecord]:
        """Records filtered by date range (inclusive, local dates) and result, newest first."""
        clauses, args = [], []
        if start is not None:
            clauses.append("timestamp >= ?")
            args.append(datetime.combine(start, time.min).isoformat())
        if end is not None:
            clauses.append("timestamp < ?")
            args.append(datetime.combine(end + timedelta(days=1), time.min).isoformat())
        if overall:
            clauses.append("overall = ?")
            args.append(overall)
        if decision:
            clauses.append("operator_decision = ?")
            args.append(decision)
        sql = "SELECT * FROM inspections"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY timestamp DESC, id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [InspectionRecord.from_row(dict(r)) for r in rows]

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0])
