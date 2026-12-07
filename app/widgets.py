"""Reusable dashboard widgets: status chips, measurement panels, overall result."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from app import styles
from vision.measurement_engine import MeasurementResult, ToleranceSpec


class StatusChip(tk.Frame):
    """Small 'LABEL: VALUE' indicator with a coloured status lamp."""

    def __init__(self, master, label: str, **kwargs):
        super().__init__(master, bg=styles.PANEL, **kwargs)
        self._lamp = tk.Canvas(self, width=14, height=14, bg=styles.PANEL, highlightthickness=0)
        self._lamp.pack(side="left", padx=(8, 6))
        self._oval = self._lamp.create_oval(2, 2, 12, 12, fill=styles.GREY, outline="")
        tk.Label(self, text=label.upper(), bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL).pack(side="left")
        self._value = tk.Label(self, text="-", bg=styles.PANEL, fg=styles.TEXT, font=styles.FONT_BOLD)
        self._value.pack(side="left", padx=(6, 10))
        self._detail = ""

    def set(self, value: str, status: str | None = None, detail: str = "") -> None:
        color = styles.status_color(status or value)
        self._lamp.itemconfigure(self._oval, fill=color)
        self._value.configure(text=value, fg=color)
        self._detail = detail

    @property
    def detail(self) -> str:
        return self._detail


class StatusBadge(tk.Label):
    """Coloured OK / NG / ERROR / NOT MEASURED badge."""

    def __init__(self, master, width: int = 14, font=styles.FONT_BOLD, **kwargs):
        super().__init__(master, text="NOT MEASURED", width=width, font=font, fg="white", bg=styles.GREY,
                         padx=6, pady=4, **kwargs)

    def set(self, status: str) -> None:
        self.configure(text=status, bg=styles.status_color(status))


class MeasurementPanel(tk.Frame):
    """Target, actual, tolerances, deviation and status for one measurement."""

    ROWS = (("target", "Target length"), ("upper", "Upper tolerance"), ("lower", "Lower tolerance"),
            ("deviation", "Deviation"), ("confidence", "Detection confidence"))

    def __init__(self, master, key: str, title: str, accent: str):
        super().__init__(master, bg=styles.PANEL, highlightthickness=1, highlightbackground=styles.BORDER)
        header = tk.Frame(self, bg=styles.PANEL)
        header.pack(fill="x", padx=12, pady=(10, 2))
        tk.Frame(header, bg=accent, width=5, height=22).pack(side="left", padx=(0, 8))
        self._title = tk.Label(header, text=f"{key}  ·  {title}", bg=styles.PANEL, fg=styles.TEXT,
                               font=styles.FONT_SECTION)
        self._title.pack(side="left")
        self.badge = StatusBadge(header, width=13)
        self.badge.pack(side="right")
        self._refs = tk.Label(self, text="", bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL, anchor="w")
        self._refs.pack(fill="x", padx=12)

        actual = tk.Frame(self, bg=styles.PANEL)
        actual.pack(fill="x", padx=12, pady=(4, 2))
        tk.Label(actual, text="ACTUAL", bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL).pack(anchor="w")
        self._actual = tk.Label(actual, text="---.--- mm", bg=styles.PANEL, fg=styles.GREY, font=styles.FONT_VALUE,
                                anchor="w")
        self._actual.pack(fill="x")

        grid = tk.Frame(self, bg=styles.PANEL)
        grid.pack(fill="x", padx=12, pady=(2, 10))
        grid.columnconfigure(1, weight=1)
        self._values: dict[str, tk.Label] = {}
        for row, (name, label) in enumerate(self.ROWS):
            tk.Label(grid, text=label, bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL,
                     anchor="w").grid(row=row, column=0, sticky="w", pady=1)
            value = tk.Label(grid, text="-", bg=styles.PANEL, fg=styles.TEXT, font=styles.FONT_VALUE_SMALL, anchor="e")
            value.grid(row=row, column=1, sticky="e", pady=1)
            self._values[name] = value
        self._error = tk.Label(self, text="", bg=styles.PANEL, fg=styles.WARN, font=styles.FONT_SMALL,
                               wraplength=320, justify="left", anchor="w")
        self._error.pack(fill="x", padx=12, pady=(0, 8))

    def set_spec(self, spec: ToleranceSpec, start_ref: str, end_ref: str) -> None:
        self._values["target"].configure(text=f"{spec.nominal_mm:.3f} mm")
        self._values["upper"].configure(text=f"+{spec.upper_tol_mm:.3f} mm  ({spec.upper_limit:.3f})")
        self._values["lower"].configure(text=f"-{spec.lower_tol_mm:.3f} mm  ({spec.lower_limit:.3f})")
        self._refs.configure(text=f"{start_ref} → {end_ref}")

    def show_not_measured(self) -> None:
        self.badge.set("NOT MEASURED")
        self._actual.configure(text="---.--- mm", fg=styles.GREY)
        self._values["deviation"].configure(text="-", fg=styles.TEXT)
        self._values["confidence"].configure(text="-")
        self._error.configure(text="")

    def show_processing(self) -> None:
        self.badge.set("PROCESSING")
        self._actual.configure(text="measuring…", fg=styles.WARN)
        self._values["deviation"].configure(text="-", fg=styles.TEXT)
        self._values["confidence"].configure(text="-")
        self._error.configure(text="")

    def show_result(self, m: MeasurementResult) -> None:
        self.set_spec(m.spec, m.start_ref, m.end_ref)
        status = m.status.value
        self.badge.set(status)
        color = styles.status_color(status)
        if m.value_mm is None:
            self._actual.configure(text="ERROR", fg=color)
            self._values["deviation"].configure(text="-", fg=styles.TEXT)
            self._values["confidence"].configure(text="-")
        else:
            self._actual.configure(text=f"{m.value_mm:8.3f} mm", fg=color)
            self._values["deviation"].configure(text=f"{m.deviation_mm:+.3f} mm", fg=color)
            self._values["confidence"].configure(text=f"{m.confidence:.2f}")
        self._error.configure(text=m.error)


class OverallResultPanel(tk.Frame):
    """Large overall OK / NG tile."""

    def __init__(self, master):
        super().__init__(master, bg=styles.GREY, height=120)
        self.pack_propagate(False)
        self._caption = tk.Label(self, text="OVERALL INSPECTION RESULT", bg=styles.GREY, fg="white",
                                 font=styles.FONT_SMALL)
        self._caption.pack(pady=(10, 0))
        self._label = tk.Label(self, text="NOT MEASURED", bg=styles.GREY, fg="white", font=styles.FONT_RESULT)
        self._label.pack(expand=True)
        self._info = tk.Label(self, text="", bg=styles.GREY, fg="white", font=styles.FONT_SMALL)
        self._info.pack(pady=(0, 8))

    def set(self, status: str, info: str = "") -> None:
        color = styles.status_color(status)
        for w in (self, self._caption, self._label, self._info):
            w.configure(bg=color)
        self._label.configure(text=status)
        self._info.configure(text=info)


class LabeledEntry(ttk.Frame):
    """Label + entry used by the configuration dialogs (with invalid-state styling)."""

    def __init__(self, master, label: str, value="", width: int = 12, unit: str = "", style="Panel.TFrame"):
        super().__init__(master, style=style)
        ttk.Label(self, text=label, style="Panel.TLabel", width=26, anchor="w").pack(side="left")
        self.var = tk.StringVar(value=str(value))
        self.entry = ttk.Entry(self, textvariable=self.var, width=width)
        self.entry.pack(side="left")
        if unit:
            ttk.Label(self, text=unit, style="Muted.TLabel").pack(side="left", padx=(6, 0))

    def get(self) -> str:
        return self.var.get().strip()

    def set(self, value) -> None:
        self.var.set(str(value))

    def mark(self, invalid: bool) -> None:
        self.entry.configure(style="Invalid.TEntry" if invalid else "TEntry")
