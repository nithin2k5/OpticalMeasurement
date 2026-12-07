"""OptiLength 2D - entry point.

    python main.py                  # use config/settings.json
    python main.py --test-mode      # force IMAGE TEST MODE (sample images)
    python main.py --camera 1       # force live camera #1
"""

from __future__ import annotations

import argparse
import logging
import sys
import tkinter as tk
from tkinter import messagebox

from core.config_manager import ConfigError, ConfigManager
from core.logging_setup import configure_logging

log = logging.getLogger("optilength")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OptiLength 2D - dual-zone optical cable length inspection")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test-mode", action="store_true",
                      help="use IMAGE TEST MODE (still images) instead of the camera for this session")
    mode.add_argument("--camera", type=int, metavar="INDEX", help="use live camera INDEX for this session")
    parser.add_argument("--samples", metavar="PATH", help="image file/folder for IMAGE TEST MODE")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = tk.Tk()
    root.withdraw()
    try:
        config = ConfigManager()
    except (ConfigError, OSError, ValueError) as exc:
        configure_logging()
        log.error("Configuration error: %s", exc)
        messagebox.showerror("OptiLength 2D – configuration error",
                             f"The configuration could not be loaded:\n\n{exc}")
        return 2
    configure_logging(config.settings["storage"]["log_dir"])
    log.info("OptiLength 2D starting (Python %s)", sys.version.split()[0])

    # Session overrides are applied in memory only; settings.json is not changed.
    overrides: dict = {}
    if args.camera is not None:
        overrides = {"source_type": "camera", "device_index": args.camera}
    elif args.test_mode or args.samples:
        overrides = {"source_type": "image"}
        if args.samples:
            overrides["sample_image_path"] = args.samples
    if overrides:
        try:
            config.set_session_overrides({"camera": overrides})
        except ConfigError as exc:
            messagebox.showerror("OptiLength 2D – invalid option", str(exc))
            return 2
        log.info("Session camera override (not persisted): %s", overrides)

    # Imported here so configuration errors are reported before heavy imports.
    from app.dashboard import Dashboard
    from core.inspection_service import InspectionService
    from database.db_manager import DatabaseError

    try:
        service = InspectionService(config)
    except (DatabaseError, OSError) as exc:
        log.exception("Startup failed")
        messagebox.showerror("OptiLength 2D – startup error", str(exc))
        return 3

    root.deiconify()
    Dashboard(root, config, service)
    root.mainloop()
    log.info("OptiLength 2D exited")
    return 0


if __name__ == "__main__":
    sys.exit(main())
