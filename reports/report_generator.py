"""CSV/Excel export of inspection history and accuracy-validation statistics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from database.db_manager import records_to_dicts
from database.models import InspectionRecord

EXPORT_COLUMNS = {
    "id": "Inspection ID",
    "timestamp": "Date/Time",
    "source": "Source",
    "image_filename": "Image",
    "cap_length_mm": "Cap A (mm)",
    "foam_length_mm": "Foam B (mm)",
    "cap_status": "Cap status",
    "foam_status": "Foam status",
    "overall_result": "Overall",
    "confidence": "Confidence",
    "calibration_id": "Calibration ID",
    "mm_per_pixel": "mm/px",
    "cap_min_mm": "Cap min (mm)",
    "cap_max_mm": "Cap max (mm)",
    "foam_min_mm": "Foam min (mm)",
    "foam_max_mm": "Foam max (mm)",
    "manual_correction": "Manual correction",
    "message": "Message",
}


def records_dataframe(records: list[InspectionRecord]) -> pd.DataFrame:
    df = pd.DataFrame(records_to_dicts(records), columns=list(InspectionRecord.columns()) + ["id"])
    df = df[list(EXPORT_COLUMNS)].rename(columns=EXPORT_COLUMNS)
    df["Manual correction"] = df["Manual correction"].map({1: "yes", 0: "no"})
    return df


def export_csv(records: list[InspectionRecord], path: str | Path) -> Path:
    path = Path(path)
    records_dataframe(records).to_csv(path, index=False, encoding="utf-8-sig")  # BOM: opens cleanly in Excel
    return path


def export_excel(records: list[InspectionRecord], path: str | Path) -> Path:
    path = Path(path)
    df = records_dataframe(records)
    n = len(df)
    summary = pd.DataFrame({
        "Metric": ["Inspections", "PASS", "FAIL", "INVALID", "Pass rate",
                   "Cap mean (mm)", "Cap std (mm)", "Foam mean (mm)", "Foam std (mm)"],
        "Value": [
            n,
            int((df["Overall"] == "PASS").sum()),
            int((df["Overall"] == "FAIL").sum()),
            int((df["Overall"] == "INVALID").sum()),
            f"{(df['Overall'] == 'PASS').mean():.1%}" if n else "-",
            _fmt(df["Cap A (mm)"].mean()), _fmt(df["Cap A (mm)"].std()),
            _fmt(df["Foam B (mm)"].mean()), _fmt(df["Foam B (mm)"].std()),
        ],
    })
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Inspections", index=False)
        summary.to_excel(xw, sheet_name="Summary", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, width + 2))
            ws.freeze_panes = "A2"
    return path


def _fmt(v) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


# --------------------------------------------------------------- accuracy
def accuracy_report(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare system measurements with reference (instrument) measurements.

    ``df`` columns: part_id, measured_cap_mm, actual_cap_mm, measured_foam_mm,
    actual_foam_mm. Rows with a missing measurement (INVALID) are kept in the
    detail table and counted, but excluded from the error statistics.

    Error_mm = measured - actual. Repeatability is the standard deviation of
    repeated measurements of the same part (pooled over parts with >= 2 shots).
    """
    d = df.copy()
    for name in ("cap", "foam"):
        d[f"{name}_error_mm"] = d[f"measured_{name}_mm"] - d[f"actual_{name}_mm"]
        d[f"{name}_abs_error_mm"] = d[f"{name}_error_mm"].abs()
    rows = []
    for name, label in (("cap", "Cap A"), ("foam", "Foam B")):
        e = d[f"{name}_error_mm"].dropna()
        rep = _pooled_repeatability(d, f"measured_{name}_mm")
        rows.append({
            "Measurement": label,
            "Samples": int(d[f"actual_{name}_mm"].notna().sum()),
            "Measured": int(e.size),
            "Not measured (INVALID)": int(d[f"actual_{name}_mm"].notna().sum() - e.size),
            "Mean error / bias (mm)": e.mean() if e.size else np.nan,
            "Mean abs error (mm)": e.abs().mean() if e.size else np.nan,
            "Max abs error (mm)": e.abs().max() if e.size else np.nan,
            "Error std (mm)": e.std(ddof=1) if e.size > 1 else np.nan,
            "Repeatability std (mm)": rep,
        })
    return d, pd.DataFrame(rows)


def _pooled_repeatability(d: pd.DataFrame, col: str) -> float:
    if "part_id" not in d:
        return float("nan")
    num, dof = 0.0, 0
    for _, g in d.dropna(subset=[col]).groupby("part_id"):
        if len(g) >= 2:
            num += float(((g[col] - g[col].mean()) ** 2).sum())
            dof += len(g) - 1
    return float(np.sqrt(num / dof)) if dof else float("nan")
