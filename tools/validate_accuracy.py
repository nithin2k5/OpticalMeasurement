"""Compare system measurements with instrument measurements.

Input: a CSV with one row per captured image:

    image,part_id,actual_cap_mm,actual_foam_mm
    captures/p01_a.png,P01,25.42,120.55
    captures/p01_b.png,P01,25.42,120.55     <- repeated capture of the same part
    captures/p02_a.png,P02,25.10,119.80

``actual_*`` are reference values from a calibrated instrument (caliper,
height gauge, measuring microscope). Each image is measured with the current
settings and calibration, exactly as in production, and the tool reports per
image Error_mm = measured - actual and |error|, plus bias, mean/max absolute
error and repeatability (pooled standard deviation of repeated captures of
the same part). Images the system rejects (INVALID) are listed and counted,
never silently dropped.

    python tools/validate_accuracy.py samples.csv --out accuracy.xlsx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from core.calibration import CalibrationStore  # noqa: E402
from core.config import CALIBRATION_PATH, SETTINGS_PATH, load_settings  # noqa: E402
from core.image_processor import ImageLoadError, load_image  # noqa: E402
from core.measurement_engine import MeasurementEngine  # noqa: E402
from reports.report_generator import accuracy_report  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="image,part_id,actual_cap_mm,actual_foam_mm")
    ap.add_argument("--out", help="write details and summary (.xlsx or .csv)")
    ap.add_argument("--settings", default=str(SETTINGS_PATH))
    ap.add_argument("--calibration", default=str(CALIBRATION_PATH))
    args = ap.parse_args(argv)

    table = pd.read_csv(args.csv)
    missing = {"image", "actual_cap_mm", "actual_foam_mm"} - set(table.columns)
    if missing:
        ap.error(f"CSV is missing columns: {', '.join(sorted(missing))}")
    if "part_id" not in table:
        table["part_id"] = table["image"]
    base = Path(args.csv).resolve().parent

    calib = CalibrationStore(Path(args.calibration)).load()
    if not calib.has_scale:
        print("No pixel-to-mm calibration: calibrate before validating accuracy.")
        return 2
    engine = MeasurementEngine(load_settings(Path(args.settings)), calib)

    rows = []
    for _, row in table.iterrows():
        path = Path(row["image"])
        path = path if path.is_absolute() else base / path
        rec = {"image": str(row["image"]), "part_id": row["part_id"],
               "actual_cap_mm": row["actual_cap_mm"], "actual_foam_mm": row["actual_foam_mm"],
               "measured_cap_mm": None, "measured_foam_mm": None, "status": "", "confidence": None, "message": ""}
        try:
            r = engine.inspect(load_image(path), path.name)
            rec.update(measured_cap_mm=r.cap_mm, measured_foam_mm=r.foam_mm, status=r.overall.value,
                       confidence=round(r.confidence, 3), message=r.message)
        except ImageLoadError as e:
            rec.update(status="ERROR", message=str(e))
        rows.append(rec)
        print(f"{rec['image']}: {rec['status']}  A={rec['measured_cap_mm']}  B={rec['measured_foam_mm']}"
              + (f"  ({rec['message']})" if rec["message"] else ""))

    df = pd.DataFrame(rows)
    for c in ("measured_cap_mm", "measured_foam_mm", "actual_cap_mm", "actual_foam_mm"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    detail, summary = accuracy_report(df)
    pd.set_option("display.width", 160)
    print()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nCalibration: {calib.calibration_id} ({calib.summary()})")
    print("These figures describe this sample set only; accuracy claims need a representative study "
          "(several parts, operators, days and lighting conditions).")
    if args.out:
        out = Path(args.out)
        if out.suffix.lower() == ".xlsx":
            with pd.ExcelWriter(out, engine="openpyxl") as xw:
                summary.to_excel(xw, sheet_name="Summary", index=False)
                detail.to_excel(xw, sheet_name="Details", index=False)
        else:
            detail.to_csv(out, index=False)
            summary.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
        print(f"Written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
