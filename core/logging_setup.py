"""Application-wide logging configuration.

Writes a rotating inspection/application log to ``storage/logs/optilength.log``
and mirrors INFO-level messages to the console.
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

from core import paths

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(threadName)-14s | %(name)s | %(message)s"


def configure_logging(log_dir: str | Path = "storage/logs", level: int = logging.INFO) -> Path:
    """Configure root logging once and return the log file path."""
    directory = paths.ensure_dir(log_dir)
    log_file = directory / "optilength.log"

    root = logging.getLogger()
    if getattr(root, "_optilength_configured", False):
        return log_file

    root.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT)

    file_handler = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=10, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.setLevel(logging.INFO)
    root.addHandler(console)

    root._optilength_configured = True  # type: ignore[attr-defined]
    logging.getLogger(__name__).info("Logging initialised - %s", log_file)
    return log_file
