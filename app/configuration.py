"""Measurement configuration window (PIN-protected).

Tabs: Tolerances · Reference Regions · Image Processing · Camera · Calibration ·
Inspection & Security. Every value is parsed and then validated by
``core.config_manager`` before anything is written. Invalid fields are
highlighted and nothing is saved until all errors are fixed.
"""

from __future__ import annotations

import copy
import logging
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Callable

import numpy as np

from app import styles
from app.camera_view import ImageCanvas
from app.widgets import LabeledEntry
from core.config_manager import (AXIS_MODES, CABLE_POLARITIES, DETECTION_METHODS, EDGE_POLARITIES,
                                 EDGE_SELECTIONS, REFERENCE_KEYS, SOURCE_TYPES, THRESHOLD_MODES, ConfigError,
                                 ConfigManager, validate_measurement_config, validate_settings)
from core.security import hash_pin, pin_is_set, verify_pin

log = logging.getLogger(__name__)

REF_COLORS = {"R1": "#ff8c00", "R2": "#3fb950", "R3": "#00b4ff"}
RESOLUTIONS = ["640x480", "1280x720", "1280x1024", "1600x1200", "1920x1080", "2048x1536", "2592x1944", "3840x2160"]
BACKEND_CHOICES = ("auto", "dshow", "msmf", "v4l2", "gstreamer")


def require_authorization(parent: tk.Misc, config: ConfigManager) -> bool:
    """Ask for the configuration PIN when one is set. Returns True if access is granted."""
    security = config.settings.get("security", {})
    if not pin_is_set(security):
        return True
    pin = simpledialog.askstring("Authorisation required", "Enter configuration PIN:", show="*", parent=parent)
    if pin is None:
        return False
    if verify_pin(pin, security):
        log.info("Configuration access granted")
        return True
    log.warning("Configuration access denied (wrong PIN)")
    messagebox.showerror("Access denied", "Incorrect PIN.", parent=parent)
    return False


# --------------------------------------------------------------------------- #
# Field helpers
# --------------------------------------------------------------------------- #
class _Field:
    """One editable value bound to a path inside a configuration dict."""

    def __init__(self, parent, path: tuple[str, ...], label: str, kind: str, value: Any,
                 choices: tuple[str, ...] = (), unit: str = ""):
        self.path, self.kind, self.label = path, kind, label
        self.frame = ttk.Frame(parent, style="Panel.TFrame")
        ttk.Label(self.frame, text=label, style="Panel.TLabel", width=30, anchor="w").pack(side="left")
        if kind == "bool":
            self.var = tk.BooleanVar(value=bool(value))
            self.widget = ttk.Checkbutton(self.frame, variable=self.var)
        elif kind == "choice":
            self.var = tk.StringVar(value=str(value))
            self.widget = ttk.Combobox(self.frame, textvariable=self.var, values=list(choices), state="readonly",
                                       width=14)
        else:
            self.var = tk.StringVar(value="" if value is None else str(value))
            self.widget = ttk.Entry(self.frame, textvariable=self.var, width=16)
        self.widget.pack(side="left")
        if unit:
            ttk.Label(self.frame, text=unit, style="Muted.TLabel").pack(side="left", padx=(6, 0))

    def grid(self, row: int) -> None:
        self.frame.grid(row=row, column=0, sticky="w", padx=14, pady=3)

    def parse(self) -> Any:
        if self.kind == "bool":
            return bool(self.var.get())
        raw = str(self.var.get()).strip()
        if self.kind == "choice" or self.kind == "str":
            return raw
        if self.kind == "optfloat" and raw == "":
            return None
        try:
            if self.kind == "int":
                return int(raw)
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"{self.label}: '{raw}' is not a valid number") from exc

    def mark(self, invalid: bool) -> None:
        if isinstance(self.widget, ttk.Entry) and not isinstance(self.widget, ttk.Combobox):
            self.widget.configure(style="Invalid.TEntry" if invalid else "TEntry")


def _set_path(d: dict, path: tuple[str, ...], value: Any) -> None:
    for key in path[:-1]:
        d = d.setdefault(key, {})
    d[path[-1]] = value


def _get_path(d: dict, path: tuple[str, ...]) -> Any:
    for key in path:
        d = d[key]
    return d


# --------------------------------------------------------------------------- #
# Window
# --------------------------------------------------------------------------- #
class ConfigurationWindow(tk.Toplevel):
    def __init__(self, master, config: ConfigManager, *, get_snapshot: Callable[[], np.ndarray | None],
                 on_saved: Callable[[bool], None], initial_tab: str = "Tolerances"):
        super().__init__(master)
        self.title("OptiLength 2D – Measurement Configuration")
        self.configure(bg=styles.BG)
        self.geometry("1280x800")
        self.minsize(1100, 700)
        self.transient(master)
        self.config_manager = config
        self.get_snapshot = get_snapshot
        self.on_saved = on_saved
        self.settings = config.settings
        self.measurement = config.measurement
        self.fields: list[_Field] = []
        self.roi_entries: dict[str, dict[str, LabeledEntry]] = {}
        self._snapshot: np.ndarray | None = None

        header = ttk.Frame(self, style="Header.TFrame")
        header.pack(fill="x")
        ttk.Label(header, text="Measurement Configuration", style="Title.TLabel").pack(side="left", padx=16, pady=10)
        if not pin_is_set(self.settings.get("security", {})):
            ttk.Label(header, text="⚠ No configuration PIN set – set one under 'Inspection & Security'",
                      style="Subtitle.TLabel", foreground=styles.WARN).pack(side="left", padx=10)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=8)
        self._tabs: dict[str, ttk.Frame] = {}
        self._build_tolerances()
        self._build_references()
        self._build_processing()
        self._build_camera()
        self._build_calibration()
        self._build_inspection_security()
        if initial_tab in self._tabs:
            self.notebook.select(self._tabs[initial_tab])

        footer = ttk.Frame(self)
        footer.pack(fill="x", padx=10, pady=(0, 10))
        self.error_label = ttk.Label(footer, text="", style="Error.TLabel", wraplength=900, justify="left")
        self.error_label.pack(side="left", fill="x", expand=True)
        ttk.Button(footer, text="Cancel", command=self.destroy).pack(side="right", padx=4)
        ttk.Button(footer, text="Save Configuration", style="Ok.TButton", command=self._save).pack(side="right",
                                                                                                    padx=4)
        self.grab_set()
        self.focus_set()

    # -- tab builders --------------------------------------------------------- #
    def _tab(self, name: str) -> ttk.Frame:
        frame = ttk.Frame(self.notebook, style="Panel.TFrame")
        self.notebook.add(frame, text=name)
        self._tabs[name] = frame
        return frame

    def _add_fields(self, parent, source: dict, specs: list[tuple], start_row: int = 0) -> int:
        row = start_row
        for spec in specs:
            path, label, kind = spec[0], spec[1], spec[2]
            extra = spec[3] if len(spec) > 3 else {}
            f = _Field(parent, path, label, kind, _get_path(source, path[1:]), **extra)
            f.grid(row)
            f.target = path[0]           # "settings" | "measurement"
            self.fields.append(f)
            row += 1
        return row

    def _build_tolerances(self) -> None:
        tab = self._tab("Tolerances")
        ttk.Label(tab, text="Nominal lengths and tolerances. M1 = R1 → R2, M2 = R2 → R3. Each measurement is "
                            "judged on its own; the overall result is OK only when both are OK.",
                  style="Muted.TLabel", wraplength=900).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 8))
        row = 1
        for key in ("M1", "M2"):
            ttk.Label(tab, text=f"{key} – {self.measurement['measurements'][key]['name']}",
                      style="Section.TLabel").grid(row=row, column=0, sticky="w", padx=14, pady=(12, 4))
            row += 1
            row = self._add_fields(tab, self.measurement, [
                (("measurement", "measurements", key, "name"), "Display name", "str"),
                (("measurement", "measurements", key, "nominal_mm"), "Nominal length", "float", {"unit": "mm"}),
                (("measurement", "measurements", key, "upper_tol_mm"), "Upper tolerance (+)", "float",
                 {"unit": "mm"}),
                (("measurement", "measurements", key, "lower_tol_mm"), "Lower tolerance (−)", "float",
                 {"unit": "mm  (enter as positive value)"}),
            ], row)

    def _build_references(self) -> None:
        tab = self._tab("Reference Regions")
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)
        left = ttk.Frame(tab, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="nsw", padx=(10, 6), pady=10)
        right = ttk.Frame(tab, style="Panel.TFrame")
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 10), pady=10)

        self.draw_target = tk.StringVar(value="R1")
        for key in REFERENCE_KEYS:
            ref = self.measurement["references"][key]
            box = ttk.LabelFrame(left, text=f"  {key}  ")
            box.pack(fill="x", pady=4)
            ttk.Radiobutton(box, text="Draw this ROI on image", value=key, variable=self.draw_target).pack(
                anchor="w", padx=8, pady=(4, 2))
            entries = {}
            entries["label"] = LabeledEntry(box, "Label", ref["label"], width=26)
            entries["label"].pack(anchor="w", padx=8, pady=1)
            roi_row = ttk.Frame(box, style="Panel.TFrame")
            roi_row.pack(anchor="w", padx=8, pady=1)
            ttk.Label(roi_row, text="ROI x / y / w / h (px)", style="Panel.TLabel", width=26, anchor="w").pack(
                side="left")
            for i, name in enumerate(("x", "y", "w", "h")):
                var = tk.StringVar(value=str(ref["roi"][i]))
                e = ttk.Entry(roi_row, textvariable=var, width=6)
                e.pack(side="left", padx=1)
                var.trace_add("write", lambda *_a: self._refresh_roi_preview())
                entries[name] = (var, e)
            for name, label, choices in (("method", "Detection method", DETECTION_METHODS),
                                         ("polarity", "Edge polarity (along cable)", EDGE_POLARITIES),
                                         ("edge_select", "Edge selection", EDGE_SELECTIONS)):
                row_f = ttk.Frame(box, style="Panel.TFrame")
                row_f.pack(anchor="w", padx=8, pady=1)
                ttk.Label(row_f, text=label, style="Panel.TLabel", width=26, anchor="w").pack(side="left")
                var = tk.StringVar(value=ref[name])
                ttk.Combobox(row_f, textvariable=var, values=list(choices), state="readonly", width=12).pack(
                    side="left")
                entries[name] = var
            self.roi_entries[key] = entries
        ttk.Label(left, text="rising = dark→bright, falling = bright→dark, read left→right "
                             "(top→bottom for vertical cables).\nblob: 'first'/'last' = leading/trailing "
                             "marker edge, 'strongest' = marker centre.",
                  style="Muted.TLabel", wraplength=420, justify="left").pack(anchor="w", pady=6)

        bar = ttk.Frame(right, style="Panel.TFrame")
        bar.pack(fill="x")
        ttk.Button(bar, text="Grab current camera image", command=self._grab_snapshot).pack(side="left")
        ttk.Label(bar, text="Drag on the image to set the ROI of the selected reference.",
                  style="Muted.TLabel").pack(side="left", padx=10)
        self.roi_canvas = ImageCanvas(right, placeholder="Press 'Grab current camera image'")
        self.roi_canvas.pack(fill="both", expand=True, pady=(6, 0))
        self.roi_canvas.set_mode("rect")
        self.roi_canvas.on_rect = self._on_roi_drawn
        self.after(100, self._grab_snapshot)

    def _build_processing(self) -> None:
        tab = self._tab("Image Processing")
        m = ("measurement", "processing")
        ttk.Label(tab, text="Change these only together with a validation run (docs/VALIDATION.md).",
                  style="Muted.TLabel").grid(row=0, column=0, sticky="w", padx=14, pady=(12, 6))
        self._add_fields(tab, self.measurement, [
            (m + ("blur_kernel",), "Gaussian blur kernel (odd)", "int", {"unit": "px"}),
            (m + ("threshold_mode",), "Threshold mode", "choice", {"choices": THRESHOLD_MODES}),
            (m + ("fixed_threshold",), "Fixed threshold", "int", {"unit": "0–255"}),
            (m + ("adaptive_block_size",), "Adaptive block size (odd)", "int", {"unit": "px"}),
            (m + ("adaptive_c",), "Adaptive constant C", "float"),
            (m + ("morph_kernel",), "Morphology kernel", "int", {"unit": "px"}),
            (m + ("canny_low",), "Canny low threshold", "float"),
            (m + ("canny_high",), "Canny high threshold", "float"),
            (m + ("cable_polarity",), "Cable vs background", "choice", {"choices": CABLE_POLARITIES}),
            (m + ("cable_min_area_px",), "Cable minimum area", "float", {"unit": "px²"}),
            (m + ("cable_min_aspect",), "Cable minimum aspect ratio", "float"),
            (m + ("axis_mode",), "Cable axis", "choice", {"choices": AXIS_MODES}),
            (m + ("fixed_axis_angle_deg",), "Fixed axis angle", "float", {"unit": "deg"}),
            (m + ("band_fraction",), "Caliper band (× cable width)", "float"),
            (m + ("min_edge_strength",), "Minimum edge strength", "float", {"unit": "grey/px"}),
            (m + ("min_uniqueness",), "Minimum edge uniqueness", "float", {"unit": "0–1"}),
            (m + ("min_confidence",), "Minimum detection confidence", "float", {"unit": "0–1"}),
            (m + ("blob_min_area_px",), "Blob minimum area", "float", {"unit": "px²"}),
            (m + ("blob_min_contrast",), "Blob minimum contrast", "float", {"unit": "grey levels"}),
        ], 1)

    def _build_camera(self) -> None:
        tab = self._tab("Camera")
        c = ("settings", "camera")
        row = self._add_fields(tab, self.settings, [
            (c + ("source_type",), "Image source", "choice", {"choices": SOURCE_TYPES}),
            (c + ("device_index",), "Camera device index", "int"),
            (c + ("backend",), "Capture backend", "choice", {"choices": BACKEND_CHOICES}),
            (c + ("fps",), "Frame rate", "float", {"unit": "fps"}),
            (c + ("exposure",), "Exposure (blank = auto)", "optfloat", {"unit": "driver units"}),
            (c + ("autofocus",), "Autofocus (off recommended)", "bool"),
            (c + ("reconnect_interval_s",), "Reconnect interval", "float", {"unit": "s"}),
            (c + ("max_read_failures",), "Read failures before disconnect", "int"),
        ], 0)
        res_frame = ttk.Frame(tab, style="Panel.TFrame")
        res_frame.grid(row=row, column=0, sticky="w", padx=14, pady=3)
        ttk.Label(res_frame, text="Camera resolution", style="Panel.TLabel", width=30, anchor="w").pack(side="left")
        self.resolution_var = tk.StringVar(value=f"{self.settings['camera']['width']}x"
                                                 f"{self.settings['camera']['height']}")
        ttk.Combobox(res_frame, textvariable=self.resolution_var, values=RESOLUTIONS, width=14).pack(side="left")
        ttk.Label(res_frame, text="changing it invalidates the calibration", style="Muted.TLabel").pack(
            side="left", padx=6)
        row += 1
        path_frame = ttk.Frame(tab, style="Panel.TFrame")
        path_frame.grid(row=row, column=0, sticky="w", padx=14, pady=3)
        ttk.Label(path_frame, text="Test-mode image file/folder", style="Panel.TLabel", width=30, anchor="w").pack(
            side="left")
        self.sample_path_var = tk.StringVar(value=self.settings["camera"]["sample_image_path"])
        ttk.Entry(path_frame, textvariable=self.sample_path_var, width=48).pack(side="left")
        ttk.Button(path_frame, text="Browse…", command=self._browse_samples).pack(side="left", padx=4)
        ttk.Label(tab, text="IMAGE TEST MODE replays still images for development and training. Results are "
                            "stored as source 'IMAGE_TEST' and must not be used as production records.",
                  style="Muted.TLabel", wraplength=800).grid(row=row + 1, column=0, sticky="w", padx=14, pady=10)

    def _build_calibration(self) -> None:
        tab = self._tab("Calibration")
        c = ("settings", "calibration")
        self._add_fields(tab, self.settings, [
            (c + ("checkerboard_cols",), "Checkerboard inner corners (cols)", "int"),
            (c + ("checkerboard_rows",), "Checkerboard inner corners (rows)", "int"),
            (c + ("checkerboard_square_mm",), "Checkerboard square size", "float", {"unit": "mm (certified)"}),
            (c + ("max_age_days",), "Calibration validity (0 = no expiry)", "float", {"unit": "days"}),
            (c + ("max_rms_error_mm",), "Maximum calibration RMS error", "float", {"unit": "mm"}),
            (c + ("min_mm_per_px",), "Plausible scale – minimum", "float", {"unit": "mm/px"}),
            (c + ("max_mm_per_px",), "Plausible scale – maximum", "float", {"unit": "mm/px"}),
        ], 0)

    def _build_inspection_security(self) -> None:
        tab = self._tab("Inspection & Security")
        row = self._add_fields(tab, self.settings, [
            (("settings", "inspection", "require_operator_accept"), "Operator must accept each result", "bool"),
            (("settings", "inspection", "fresh_frame_timeout_s"), "Fresh frame timeout", "float", {"unit": "s"}),
            (("settings", "storage", "save_inspection_images"), "Save inspection images", "bool"),
            (("settings", "ui", "preview_interval_ms"), "Live preview interval", "int", {"unit": "ms"}),
        ], 0)
        ttk.Separator(tab).grid(row=row, column=0, sticky="ew", padx=14, pady=12)
        ttk.Label(tab, text="Configuration PIN", style="Section.TLabel").grid(row=row + 1, column=0, sticky="w",
                                                                              padx=14)
        self.pin1 = LabeledEntry(tab, "New PIN (leave blank = unchanged)", "")
        self.pin1.entry.configure(show="*")
        self.pin1.grid(row=row + 2, column=0, sticky="w", padx=14, pady=3)
        self.pin2 = LabeledEntry(tab, "Confirm new PIN", "")
        self.pin2.entry.configure(show="*")
        self.pin2.grid(row=row + 3, column=0, sticky="w", padx=14, pady=3)
        self.clear_pin = tk.BooleanVar(value=False)
        ttk.Checkbutton(tab, text="Remove PIN protection", variable=self.clear_pin).grid(
            row=row + 4, column=0, sticky="w", padx=14, pady=3)

    # -- ROI helpers ------------------------------------------------------------ #
    def _grab_snapshot(self) -> None:
        image = self.get_snapshot()
        if image is None:
            self.roi_canvas.clear("No camera image available")
            return
        self._snapshot = image
        self.roi_canvas.set_image(image)
        self._refresh_roi_preview()

    def _refresh_roi_preview(self) -> None:
        if not hasattr(self, "roi_canvas"):
            return
        for key, entries in self.roi_entries.items():
            try:
                roi = tuple(int(entries[n][0].get()) for n in ("x", "y", "w", "h"))
            except ValueError:
                roi = None
            self.roi_canvas.set_rect(key, roi, REF_COLORS[key])

    def _on_roi_drawn(self, roi: tuple[int, int, int, int]) -> None:
        entries = self.roi_entries[self.draw_target.get()]
        for name, value in zip(("x", "y", "w", "h"), roi):
            entries[name][0].set(str(value))

    def _browse_samples(self) -> None:
        path = filedialog.askdirectory(parent=self, title="Folder with test images")
        if path:
            self.sample_path_var.set(path)

    # -- save ------------------------------------------------------------------- #
    def _collect(self) -> tuple[dict, dict, list[str]]:
        settings = copy.deepcopy(self.settings)
        measurement = copy.deepcopy(self.measurement)
        errors: list[str] = []
        for f in self.fields:
            try:
                value = f.parse()
                f.mark(False)
            except ValueError as exc:
                errors.append(str(exc))
                f.mark(True)
                continue
            _set_path(settings if f.target == "settings" else measurement, f.path[1:], value)

        for key, entries in self.roi_entries.items():
            ref = measurement["references"][key]
            ref["label"] = entries["label"].get() or key
            roi = []
            for n in ("x", "y", "w", "h"):
                var, widget = entries[n]
                try:
                    roi.append(int(var.get()))
                    widget.configure(style="TEntry")
                except ValueError:
                    errors.append(f"{key} ROI {n}: '{var.get()}' is not an integer")
                    widget.configure(style="Invalid.TEntry")
            if len(roi) == 4:
                ref["roi"] = roi
            for n in ("method", "polarity", "edge_select"):
                ref[n] = entries[n].get()

        try:
            w, h = (int(v) for v in self.resolution_var.get().lower().split("x"))
            settings["camera"]["width"], settings["camera"]["height"] = w, h
        except ValueError:
            errors.append(f"Camera resolution '{self.resolution_var.get()}' must look like 1920x1080")
        settings["camera"]["sample_image_path"] = self.sample_path_var.get().strip()

        if self.clear_pin.get():
            settings["security"] = {"config_pin_salt": "", "config_pin_hash": ""}
        elif self.pin1.get() or self.pin2.get():
            if self.pin1.get() != self.pin2.get():
                errors.append("PIN and confirmation do not match")
            elif len(self.pin1.get()) < 4:
                errors.append("PIN must have at least 4 characters")
            else:
                salt, digest = hash_pin(self.pin1.get())
                settings["security"] = {"config_pin_salt": salt, "config_pin_hash": digest}
        return settings, measurement, errors

    def _save(self) -> None:
        settings, measurement, errors = self._collect()
        image_size = (settings["camera"]["width"], settings["camera"]["height"])
        if self._snapshot is not None:
            image_size = (self._snapshot.shape[1], self._snapshot.shape[0])
        if not errors:
            errors = validate_settings(settings) + validate_measurement_config(measurement, image_size)
        if errors:
            self.error_label.configure(text="Not saved:  " + "  •  ".join(errors[:6]) +
                                            (f"  (+{len(errors) - 6} more)" if len(errors) > 6 else ""))
            return
        old = self.config_manager.settings
        try:
            self.config_manager.save_settings(settings)
            self.config_manager.save_measurement(measurement, image_size)
        except (ConfigError, OSError) as exc:
            messagebox.showerror("Save failed", str(exc), parent=self)
            return
        camera_changed = old["camera"] != settings["camera"]
        log.info("Configuration saved by operator (camera changed: %s)", camera_changed)
        self.on_saved(camera_changed)
        self.destroy()
