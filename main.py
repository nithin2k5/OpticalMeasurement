"""Foam & Cap Measurement System.

    python main.py                       start the desktop application
    python main.py inspect IMG [IMG...]  measure images without the GUI
                                         (uses the saved settings and calibration;
                                         add --save to record them in the history)
"""
from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from core.calibration import CalibrationStore
from core.config import CALIBRATION_PATH, PROJECT_ROOT, SETTINGS_PATH, load_settings


def setup_logging() -> None:
    log_dir = PROJECT_ROOT / "data" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers = [RotatingFileHandler(log_dir / "app.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8"),
                logging.StreamHandler()]
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def run_gui(args) -> int:
    from ui.main_window import MainWindow
    settings = load_settings(Path(args.settings))
    app = MainWindow(settings, Path(args.settings), CalibrationStore(Path(args.calibration)))
    app.mainloop()
    return 0


def run_inspect(args) -> int:
    from core.image_processor import ImageLoadError, load_image
    from core.inspection_service import InspectionService, Job
    from core.measurement_engine import MeasurementEngine
    from database.db_manager import DatabaseManager

    settings = load_settings(Path(args.settings))
    calib = CalibrationStore(Path(args.calibration)).load()
    engine = MeasurementEngine(settings, calib)
    service = InspectionService(engine, DatabaseManager(settings.db_path), settings.images_path) if args.save else None
    worst = 0
    for path in args.images:
        try:
            img = load_image(path)
        except ImageLoadError as e:
            print(f"{path}: ERROR {e}")
            worst = 2
            continue
        r = service.process(Job(img, Path(path).name)) if service else engine.inspect(img, Path(path).name)

        def fmt(mm, px):
            return f"{mm:.3f} mm" if mm is not None else (f"{px:.1f} px" if px is not None else "--")
        print(f"{path}: {r.overall.value}  A={fmt(r.cap_mm, r.cap_px)} [{r.cap_status.value}]  "
              f"B={fmt(r.foam_mm, r.foam_px)} [{r.foam_status.value}]  confidence={r.confidence:.0%}"
              + (f"  record #{r.record_id}" if r.record_id else ""))
        for msg in r.errors + r.warnings:
            print(f"    - {msg}")
        if r.overall.value != "PASS":
            worst = max(worst, 1)
    if service:
        service.shutdown()
    return worst


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Foam & Cap Measurement System")
    parser.add_argument("--settings", default=str(SETTINGS_PATH), help="settings JSON file")
    parser.add_argument("--calibration", default=str(CALIBRATION_PATH), help="calibration JSON file")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("inspect", help="measure image files without the GUI")
    p.add_argument("images", nargs="+")
    p.add_argument("--save", action="store_true", help="store results and images in the history")
    args = parser.parse_args(argv)
    setup_logging()
    if args.command == "inspect":
        return run_inspect(args)
    return run_gui(args)


if __name__ == "__main__":
    sys.exit(main())
