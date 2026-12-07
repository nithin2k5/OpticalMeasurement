"""Inspection history: filter by date / result, view images, export to CSV."""

from __future__ import annotations

import logging
import tkinter as tk
from datetime import date, datetime, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from app import styles
from app.camera_view import ImageCanvas
from core import paths
from database.db_manager import DatabaseError, DatabaseManager
from database.models import InspectionRecord
from database.report_exporter import default_report_path, export_csv

log = logging.getLogger(__name__)

COLUMNS = [
    ("id", "ID", 60), ("timestamp", "Date / Time", 150), ("m1_mm", "M1 (mm)", 90), ("m1_status", "M1", 70),
    ("m2_mm", "M2 (mm)", 90), ("m2_status", "M2", 70), ("overall", "Overall", 80),
    ("operator_decision", "Decision", 90), ("calibration_version", "Cal", 50), ("source_mode", "Source", 90),
    ("error_message", "Error", 320),
]
RESULT_FILTERS = ("All", "OK", "NG", "ERROR")
DECISION_FILTERS = ("All", "ACCEPTED", "REJECTED", "AUTO")


def _parse_date(text: str) -> date | None:
    text = text.strip()
    if not text:
        return None
    return datetime.strptime(text, "%Y-%m-%d").date()


class HistoryWindow(tk.Toplevel):
    def __init__(self, master, database: DatabaseManager, reports_dir: str):
        super().__init__(master)
        self.title("OptiLength 2D – Inspection History")
        self.configure(bg=styles.BG)
        self.geometry("1400x760")
        self.minsize(1000, 560)
        self.transient(master)
        self.database = database
        self.reports_dir = reports_dir
        self.records: list[InspectionRecord] = []

        header = ttk.Frame(self, style="Header.TFrame")
        header.pack(fill="x")
        ttk.Label(header, text="Inspection History", style="Title.TLabel").pack(side="left", padx=16, pady=10)

        filters = ttk.Frame(self, style="Panel.TFrame")
        filters.pack(fill="x", padx=10, pady=(8, 4))
        today = date.today()
        self.from_var = tk.StringVar(value=(today - timedelta(days=7)).isoformat())
        self.to_var = tk.StringVar(value=today.isoformat())
        self.result_var = tk.StringVar(value="All")
        self.decision_var = tk.StringVar(value="All")
        for label, widget in (
            ("From (YYYY-MM-DD)", ttk.Entry(filters, textvariable=self.from_var, width=12)),
            ("To", ttk.Entry(filters, textvariable=self.to_var, width=12)),
            ("Result", ttk.Combobox(filters, textvariable=self.result_var, values=RESULT_FILTERS,
                                    state="readonly", width=9)),
            ("Decision", ttk.Combobox(filters, textvariable=self.decision_var, values=DECISION_FILTERS,
                                      state="readonly", width=11)),
        ):
            ttk.Label(filters, text=label, style="Panel.TLabel").pack(side="left", padx=(10, 4), pady=8)
            widget.pack(side="left")
        ttk.Button(filters, text="Today", command=self._today).pack(side="left", padx=(12, 2))
        ttk.Button(filters, text="Search", style="Ok.TButton", command=self.refresh).pack(side="left", padx=4)
        ttk.Button(filters, text="Export CSV…", command=self._export).pack(side="right", padx=10)

        self.summary = ttk.Label(self, text="", style="MutedBg.TLabel")
        self.summary.pack(fill="x", padx=14, pady=(2, 4))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.tree = ttk.Treeview(body, columns=[c[0] for c in COLUMNS], show="headings", selectmode="browse")
        for key, title, width in COLUMNS:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="w" if key in ("timestamp", "error_message") else "center",
                             stretch=key == "error_message")
        for status in ("OK", "NG", "ERROR"):
            self.tree.tag_configure(status, foreground=styles.status_color(status))
        vsb = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(body, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.tree.bind("<Double-1>", lambda _e: self._open_image())
        ttk.Label(self, text="Double-click a row to view its inspection image.", style="MutedBg.TLabel").pack(
            anchor="w", padx=14, pady=(0, 8))
        self.refresh()

    def _today(self) -> None:
        self.from_var.set(date.today().isoformat())
        self.to_var.set(date.today().isoformat())
        self.refresh()

    def _filters(self) -> dict | None:
        try:
            start, end = _parse_date(self.from_var.get()), _parse_date(self.to_var.get())
        except ValueError:
            messagebox.showerror("Invalid date", "Dates must be in the format YYYY-MM-DD.", parent=self)
            return None
        if start and end and start > end:
            messagebox.showerror("Invalid range", "'From' must not be after 'To'.", parent=self)
            return None
        result = self.result_var.get()
        decision = self.decision_var.get()
        return dict(start=start, end=end, overall=None if result == "All" else result,
                    decision=None if decision == "All" else decision)

    def refresh(self) -> None:
        filters = self._filters()
        if filters is None:
            return
        try:
            self.records = self.database.query(**filters)
        except DatabaseError as exc:
            messagebox.showerror("Database error", str(exc), parent=self)
            return
        self.tree.delete(*self.tree.get_children())
        for rec in self.records:
            values = []
            for key, _, _ in COLUMNS:
                v = getattr(rec, key)
                if key == "timestamp":
                    v = v.strftime("%Y-%m-%d %H:%M:%S")
                elif isinstance(v, float):
                    v = f"{v:.3f}"
                values.append("" if v is None else v)
            self.tree.insert("", "end", iid=str(rec.id), values=values, tags=(rec.overall,))
        total = len(self.records)
        counts = {s: sum(1 for r in self.records if r.overall == s) for s in ("OK", "NG", "ERROR")}
        judged = counts["OK"] + counts["NG"]
        yield_txt = f"{100.0 * counts['OK'] / judged:.1f} %" if judged else "–"
        self.summary.configure(text=f"{total} records   |   OK {counts['OK']}   NG {counts['NG']}   "
                                    f"ERROR {counts['ERROR']}   |   First-pass yield (OK / (OK+NG)): {yield_txt}"
                                    + ("   |   showing newest 5000" if total >= 5000 else ""))

    def _export(self) -> None:
        if not self.records:
            messagebox.showinfo("Nothing to export", "No records match the current filter.", parent=self)
            return
        default = default_report_path(self.reports_dir)
        default.parent.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(parent=self, title="Export inspection report",
                                            initialdir=str(default.parent), initialfile=default.name,
                                            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            n = export_csv(self.records, path)
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self)
            return
        messagebox.showinfo("Export complete", f"{n} records written to\n{path}", parent=self)

    def _open_image(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        rec = next((r for r in self.records if str(r.id) == sel[0]), None)
        if rec is None or not rec.image_path:
            messagebox.showinfo("No image", "No image was stored for this inspection.", parent=self)
            return
        raw = paths.resolve(rec.image_path)
        overlay = raw.with_name(raw.stem + "_overlay.jpg")
        path = overlay if overlay.exists() else raw
        image = cv2.imread(str(path)) if Path(path).exists() else None
        if image is None:
            messagebox.showerror("Image missing", f"Cannot open {path}", parent=self)
            return
        win = tk.Toplevel(self)
        win.title(f"Inspection #{rec.id} – {rec.timestamp:%Y-%m-%d %H:%M:%S} – {rec.overall}")
        win.geometry("1280x760")
        win.configure(bg=styles.BG)
        canvas = ImageCanvas(win)
        canvas.pack(fill="both", expand=True)
        canvas.set_image(image)
