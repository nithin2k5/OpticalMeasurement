"""Inspection history: search by date, filter by result, export, open images."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk

from core.image_processor import ImageLoadError, load_image
from database.db_manager import DatabaseManager
from database.models import InspectionRecord
from reports.report_generator import export_csv, export_excel
from ui.camera_view import ImageCanvas
from ui.theme import COLORS, FONT

COLUMNS = [
    ("id", "ID", 60), ("timestamp", "Date / Time", 150), ("cap_length_mm", "Cap A (mm)", 90),
    ("foam_length_mm", "Foam B (mm)", 95), ("cap_status", "Cap", 70), ("foam_status", "Foam", 70),
    ("overall_result", "Overall", 80), ("confidence", "Conf.", 60), ("calibration_id", "Calibration", 150),
    ("manual_correction", "Manual", 60), ("source", "Source", 180), ("message", "Message", 400),
]


def _parse_date(text: str) -> date | None:
    text = text.strip()
    if not text:
        return None
    return datetime.strptime(text, "%Y-%m-%d").date()


class HistoryPage(ctk.CTkFrame):
    def __init__(self, master, db: DatabaseManager):
        super().__init__(master, fg_color="transparent")
        self.db = db
        self.records: list[InspectionRecord] = []

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=10, pady=(10, 4))
        ctk.CTkLabel(bar, text="Inspection History", font=FONT["title"]).pack(side="left")

        filt = ctk.CTkFrame(self, fg_color=COLORS["panel"])
        filt.pack(fill="x", padx=10, pady=4)
        ctk.CTkLabel(filt, text="From").pack(side="left", padx=(12, 4), pady=8)
        self.date_from = ctk.CTkEntry(filt, width=110, placeholder_text="YYYY-MM-DD")
        self.date_from.pack(side="left")
        ctk.CTkLabel(filt, text="To").pack(side="left", padx=(12, 4))
        self.date_to = ctk.CTkEntry(filt, width=110, placeholder_text="YYYY-MM-DD")
        self.date_to.pack(side="left")
        ctk.CTkLabel(filt, text="Result").pack(side="left", padx=(12, 4))
        self.result = ctk.CTkOptionMenu(filt, values=["ALL", "PASS", "FAIL", "INVALID"], width=100,
                                        command=lambda _: self.refresh())
        self.result.pack(side="left")
        ctk.CTkButton(filt, text="Search", width=80, command=self.refresh).pack(side="left", padx=(12, 4))
        ctk.CTkButton(filt, text="Today", width=70, fg_color=COLORS["secondary"], command=self.today).pack(
            side="left", padx=4)
        ctk.CTkButton(filt, text="Reset", width=70, fg_color=COLORS["secondary"], command=self.reset).pack(
            side="left", padx=4)
        ctk.CTkButton(filt, text="Export Excel", width=110, command=lambda: self.export("xlsx")).pack(
            side="right", padx=(4, 12))
        ctk.CTkButton(filt, text="Export CSV", width=100, command=lambda: self.export("csv")).pack(side="right",
                                                                                                    padx=4)

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("History.Treeview", background=COLORS["card"], fieldbackground=COLORS["card"],
                        foreground=COLORS["text"], rowheight=26, borderwidth=0, font=FONT["small"])
        style.configure("History.Treeview.Heading", background=COLORS["secondary"], foreground=COLORS["text"],
                        relief="flat", font=FONT["small_bold"])
        style.map("History.Treeview", background=[("selected", COLORS["accent"])])

        table = ctk.CTkFrame(self, fg_color=COLORS["panel"])
        table.pack(fill="both", expand=True, padx=10, pady=4)
        self.tree = ttk.Treeview(table, columns=[c[0] for c in COLUMNS], show="headings", style="History.Treeview")
        for key, title, width in COLUMNS:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="w" if key in ("message", "source", "calibration_id") else
                             "center", stretch=key == "message")
        for tag, col in (("PASS", COLORS["pass"]), ("FAIL", COLORS["fail"]), ("INVALID", COLORS["invalid"])):
            self.tree.tag_configure(tag, foreground=col)
        ys = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        xs = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        table.grid_rowconfigure(0, weight=1)
        table.grid_columnconfigure(0, weight=1)
        self.tree.bind("<Double-1>", lambda e: self.open_image(annotated=True))

        foot = ctk.CTkFrame(self, fg_color="transparent")
        foot.pack(fill="x", padx=10, pady=(4, 10))
        self.summary = ctk.CTkLabel(foot, text="", font=FONT["body"])
        self.summary.pack(side="left")
        ctk.CTkButton(foot, text="Open Annotated", width=130, command=lambda: self.open_image(True)).pack(
            side="right", padx=4)
        ctk.CTkButton(foot, text="Open Original", width=120, fg_color=COLORS["secondary"],
                      command=lambda: self.open_image(False)).pack(side="right", padx=4)

    def today(self) -> None:
        for e in (self.date_from, self.date_to):
            e.delete(0, "end")
            e.insert(0, date.today().isoformat())
        self.refresh()

    def reset(self) -> None:
        self.date_from.delete(0, "end")
        self.date_to.delete(0, "end")
        self.result.set("ALL")
        self.refresh()

    def refresh(self) -> None:
        try:
            d0, d1 = _parse_date(self.date_from.get()), _parse_date(self.date_to.get())
        except ValueError:
            messagebox.showerror("History", "Dates must be written as YYYY-MM-DD.", parent=self)
            return
        self.records = self.db.query(d0, d1, self.result.get())
        self.tree.delete(*self.tree.get_children())
        for r in self.records:
            vals = []
            for key, _, _ in COLUMNS:
                v = getattr(r, key)
                if key in ("cap_length_mm", "foam_length_mm"):
                    v = "--" if v is None else f"{v:.2f}"
                elif key == "confidence":
                    v = "--" if v is None else f"{v:.0%}"
                elif key == "manual_correction":
                    v = "yes" if v else ""
                elif key == "timestamp":
                    v = v.replace("T", " ")
                vals.append("" if v is None else v)
            self.tree.insert("", "end", iid=str(r.id), values=vals, tags=(r.overall_result,))
        s = self.db.summary(self.records)
        self.summary.configure(text=f"{s['total']} inspections   PASS {s['PASS']}   FAIL {s['FAIL']}   "
                                    f"INVALID {s['INVALID']}   Pass rate {s['pass_rate']:.1%}")

    def _selected(self) -> InspectionRecord | None:
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("History", "Select an inspection first.", parent=self)
            return None
        rid = int(sel[0])
        return next((r for r in self.records if r.id == rid), None)

    def open_image(self, annotated: bool) -> None:
        rec = self._selected()
        if rec is None:
            return
        path = rec.annotated_filename if annotated else rec.image_filename
        if not path:
            messagebox.showinfo("History", "No image was saved for this inspection.", parent=self)
            return
        try:
            img = load_image(path)
        except ImageLoadError as e:
            messagebox.showerror("History", str(e), parent=self)
            return
        win = ctk.CTkToplevel(self)
        win.title(f"Inspection #{rec.id} - {Path(path).name}")
        win.geometry("1100x750")
        canvas = ImageCanvas(win)
        canvas.pack(fill="both", expand=True, padx=6, pady=6)
        info = ctk.CTkLabel(win, text="Wheel: zoom   Right-drag: pan   Double-click: fit", font=FONT["small"],
                            text_color=COLORS["muted"])
        info.pack(pady=(0, 6))
        win.after(50, lambda: canvas.set_image(img))
        win.after(100, win.lift)

    def export(self, kind: str) -> None:
        if not self.records:
            messagebox.showinfo("Export", "Nothing to export: the current list is empty.", parent=self)
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension=f".{kind}", initialfile=f"inspections_{stamp}.{kind}",
            filetypes=[("Excel workbook", "*.xlsx")] if kind == "xlsx" else [("CSV", "*.csv")])
        if not path:
            return
        try:
            (export_excel if kind == "xlsx" else export_csv)(self.records, path)
        except OSError as e:
            messagebox.showerror("Export", f"Could not write the file:\n{e}", parent=self)
            return
        messagebox.showinfo("Export", f"Exported {len(self.records)} inspections to\n{path}", parent=self)
