"""Calibration window: calibration plate (checkerboard) or known reference length.

Workflow:
1. Put the calibration plate or gauge **in the cable plane**, in place of the cable.
2. Grab a fresh frame (or load an image file).
3. Compute the calibration. Checkerboard detection runs on a worker thread
   so the GUI stays responsive.
4. Check the result (mm/px, RMS error, overlay), then save. Saving creates a
   new calibration version. Production measurements use the new version
   straight away.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import cv2
import numpy as np

from app import styles
from app.camera_view import ImageCanvas
from app.widgets import LabeledEntry, StatusChip
from calibration.calibration_manager import CalibrationManager, evaluate_calibration
from calibration.calibrator import (Calibration, CalibrationError, calibrate_checkerboard, calibrate_two_point,
                                    find_checkerboard)
from core import paths
from core.config_manager import ConfigManager

log = logging.getLogger(__name__)


class CalibrationWindow(tk.Toplevel):
    def __init__(self, master, config: ConfigManager, manager: CalibrationManager, *,
                 grab_frame: Callable[[], np.ndarray | None], on_saved: Callable[[Calibration], None],
                 test_mode: bool = False):
        super().__init__(master)
        self.title("OptiLength 2D – Camera Calibration")
        self.configure(bg=styles.BG)
        self.geometry("1360x820")
        self.minsize(1100, 700)
        self.transient(master)
        self.config_manager = config
        self.manager = manager
        self.grab_frame = grab_frame
        self.on_saved = on_saved
        self.image: np.ndarray | None = None
        self.points: list[tuple[float, float]] = []
        self.pending: Calibration | None = None
        self._results: queue.Queue = queue.Queue()
        self._busy = False

        cal_settings = config.settings["calibration"]

        header = ttk.Frame(self, style="Header.TFrame")
        header.pack(fill="x")
        ttk.Label(header, text="Camera Calibration", style="Title.TLabel").pack(side="left", padx=16, pady=10)
        self.status_chip = StatusChip(header, "Current calibration")
        self.status_chip.pack(side="right", padx=16)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        # Image area
        left = ttk.Frame(body, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        bar = ttk.Frame(left, style="Panel.TFrame")
        bar.pack(fill="x", padx=8, pady=8)
        ttk.Button(bar, text="Grab fresh camera frame", command=self._grab).pack(side="left")
        ttk.Button(bar, text="Load image file…", command=self._load_file).pack(side="left", padx=6)
        self.coord_label = ttk.Label(bar, text="", style="Muted.TLabel")
        self.coord_label.pack(side="right")
        self.test_mode = test_mode
        if test_mode:
            ttk.Label(left, text="IMAGE TEST MODE: use 'Load image file…' and select the SYNTHETIC plate "
                                 "storage/samples/calibration/checkerboard_9x6_10mm.png (9x6 corners, 10 mm). "
                                 "A calibration made this way is only valid for the synthetic samples.",
                      style="Muted.TLabel", foreground=styles.WARN, wraplength=800).pack(anchor="w", padx=8)
        self.canvas = ImageCanvas(left, placeholder="Grab a frame showing the calibration plate or gauge")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.canvas.on_point = self._on_point
        self.canvas.on_motion = self._on_motion

        # Control area
        right = ttk.Frame(body, style="Panel.TFrame", width=420)
        right.grid(row=0, column=1, sticky="ns")
        right.grid_propagate(False)
        self.current_info = tk.Text(right, height=9, width=50, bg=styles.PANEL_ALT, fg=styles.TEXT, relief="flat",
                                    font=(styles.MONO, 9), wrap="word")
        self.current_info.pack(fill="x", padx=10, pady=(10, 6))

        self.methods = ttk.Notebook(right)
        self.methods.pack(fill="x", padx=10, pady=6)
        plate = ttk.Frame(self.methods, style="Panel.TFrame")
        self.methods.add(plate, text="Calibration plate")
        ttk.Label(plate, text="Checkerboard lying in the cable plane. Count INNER corners.",
                  style="Muted.TLabel", wraplength=380).pack(anchor="w", padx=8, pady=(8, 4))
        self.cols = LabeledEntry(plate, "Inner corners – columns", cal_settings["checkerboard_cols"], width=8)
        self.cols.pack(anchor="w", padx=8, pady=2)
        self.rows = LabeledEntry(plate, "Inner corners – rows", cal_settings["checkerboard_rows"], width=8)
        self.rows.pack(anchor="w", padx=8, pady=2)
        self.square = LabeledEntry(plate, "Square size", cal_settings["checkerboard_square_mm"], width=8, unit="mm")
        self.square.pack(anchor="w", padx=8, pady=2)
        self.perspective = tk.BooleanVar(value=True)
        ttk.Checkbutton(plate, text="Perspective correction (homography)", variable=self.perspective).pack(
            anchor="w", padx=8, pady=4)
        self.plate_btn = ttk.Button(plate, text="Detect plate & compute", command=self._compute_plate)
        self.plate_btn.pack(anchor="w", padx=8, pady=(4, 10))

        two = ttk.Frame(self.methods, style="Panel.TFrame")
        self.methods.add(two, text="Known reference length")
        ttk.Label(two, text="Click both ends of a certified gauge on the image (uniform scale only, no "
                            "perspective correction: the camera must be square to the plane).",
                  style="Muted.TLabel", wraplength=380, justify="left").pack(anchor="w", padx=8, pady=(8, 4))
        self.known = LabeledEntry(two, "Certified length", "100.0", width=10, unit="mm")
        self.known.pack(anchor="w", padx=8, pady=2)
        self.points_label = ttk.Label(two, text="Points: none", style="Panel.TLabel")
        self.points_label.pack(anchor="w", padx=8, pady=4)
        row = ttk.Frame(two, style="Panel.TFrame")
        row.pack(anchor="w", padx=8, pady=(2, 10))
        ttk.Button(row, text="Reset points", command=self._reset_points).pack(side="left")
        ttk.Button(row, text="Compute", command=self._compute_two_point).pack(side="left", padx=6)
        self.methods.bind("<<NotebookTabChanged>>", lambda _e: self._on_method_changed())

        ttk.Label(right, text="Result", style="Section.TLabel").pack(anchor="w", padx=10, pady=(8, 2))
        self.result_text = tk.Text(right, height=9, width=50, bg=styles.PANEL_ALT, fg=styles.TEXT, relief="flat",
                                   font=(styles.MONO, 9), wrap="word")
        self.result_text.pack(fill="x", padx=10)
        btns = ttk.Frame(right, style="Panel.TFrame")
        btns.pack(fill="x", padx=10, pady=10)
        self.save_btn = ttk.Button(btns, text="Save as new calibration", style="Ok.TButton", command=self._save,
                                   state="disabled")
        self.save_btn.pack(side="left")
        ttk.Button(btns, text="Close", command=self.destroy).pack(side="right")

        self._refresh_current()
        self._on_method_changed()
        self.after(100, self._poll)
        self.after(150, self._grab)
        self.grab_set()

    # -- helpers ----------------------------------------------------------------- #
    def _write(self, widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _refresh_current(self) -> None:
        size = (self.image.shape[1], self.image.shape[0]) if self.image is not None else None
        status = self.manager.status(size)
        self.status_chip.set(status.state.value)
        cal = status.calibration
        if cal is None:
            self._write(self.current_info, f"State: {status.state.value}\n{status.message}")
            return
        self._write(self.current_info,
                    f"State:       {status.state.value}\n"
                    f"Version:     v{cal.version}\n"
                    f"Method:      {cal.method}\n"
                    f"Scale:       {cal.mm_per_px:.6f} mm/px\n"
                    f"RMS error:   {cal.rms_error_mm:.4f} mm"
                    f"{' (estimate)' if cal.details.get('rms_is_estimate') else ''}\n"
                    f"Perspective: {'corrected' if cal.perspective_corrected else 'not corrected'}\n"
                    f"Resolution:  {cal.image_size[0]}x{cal.image_size[1]}\n"
                    f"Created:     {cal.created_at}\n{status.message}")

    def _set_image(self, image: np.ndarray | None) -> None:
        if image is None:
            messagebox.showwarning("No image", "No camera frame available. Check the camera connection.",
                                   parent=self)
            return
        self.image = image
        self.canvas.set_image(image)
        self._reset_points()
        self._clear_pending()
        self._refresh_current()

    def _grab(self) -> None:
        self._set_image(self.grab_frame())

    def _load_file(self) -> None:
        initial = paths.STORAGE_DIR / "samples" / "calibration"
        path = filedialog.askopenfilename(parent=self, title="Calibration image",
                                          initialdir=str(initial) if initial.exists() else None,
                                          filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if path:
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                messagebox.showerror("Load failed", f"Cannot read {path}", parent=self)
                return
            self._set_image(image)

    def _on_method_changed(self) -> None:
        two_point = self.methods.index(self.methods.select()) == 1
        self.canvas.set_mode("points" if two_point else "view")

    def _on_motion(self, pos) -> None:
        self.coord_label.configure(text="" if pos is None else f"x={pos[0]:.1f}  y={pos[1]:.1f} px")

    def _clear_pending(self) -> None:
        self.pending = None
        self.save_btn.configure(state="disabled")
        self._write(self.result_text, "")

    # -- two-point -------------------------------------------------------------- #
    def _on_point(self, x: float, y: float) -> None:
        if len(self.points) >= 2:
            self.points = []
        self.points.append((x, y))
        self.canvas.set_points(self.points)
        self.points_label.configure(text="Points: " + "  ".join(f"P{i + 1}=({p[0]:.1f}, {p[1]:.1f})"
                                                                 for i, p in enumerate(self.points)))
        self._clear_pending()

    def _reset_points(self) -> None:
        self.points = []
        self.canvas.set_points([])
        self.points_label.configure(text="Points: none")

    def _compute_two_point(self) -> None:
        if self.image is None or len(self.points) != 2:
            messagebox.showinfo("Two points needed", "Click both ends of the reference gauge first.", parent=self)
            return
        try:
            length = float(self.known.get())
            cal = calibrate_two_point(self.points[0], self.points[1], length,
                                      (self.image.shape[1], self.image.shape[0]))
        except (ValueError, CalibrationError) as exc:
            messagebox.showerror("Calibration failed", str(exc), parent=self)
            return
        self._show_result(cal, None)

    # -- checkerboard (worker thread) --------------------------------------------- #
    def _compute_plate(self) -> None:
        if self.image is None or self._busy:
            return
        try:
            pattern = (int(self.cols.get()), int(self.rows.get()))
            square = float(self.square.get())
            if min(pattern) < 2 or square <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "Corners must be integers >= 2 and square size > 0.", parent=self)
            return
        image, perspective = self.image.copy(), self.perspective.get()
        self._busy = True
        self.plate_btn.configure(state="disabled", text="Detecting…")
        self._write(self.result_text, "Detecting checkerboard corners…")

        def work():
            try:
                corners = find_checkerboard(image, pattern)
                cal = calibrate_checkerboard(image, pattern, square, perspective_correction=perspective,
                                             corners=corners)
                self._results.put(("ok", cal, (corners, pattern)))
            except CalibrationError as exc:
                self._results.put(("error", str(exc), None))
            except Exception as exc:  # unexpected - log and report
                log.exception("Checkerboard calibration crashed")
                self._results.put(("error", f"Unexpected error: {exc}", None))

        threading.Thread(target=work, name="CalibrationWorker", daemon=True).start()

    def _poll(self) -> None:
        try:
            while True:
                kind, payload, extra = self._results.get_nowait()
                self._busy = False
                self.plate_btn.configure(state="normal", text="Detect plate & compute")
                if kind == "ok":
                    self._show_result(payload, extra)
                else:
                    self._write(self.result_text, f"FAILED: {payload}")
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._poll)

    def _show_result(self, cal: Calibration, corners_info) -> None:
        status = evaluate_calibration(cal, self.manager.limits, cal.image_size)
        if corners_info is not None and self.image is not None:
            corners, pattern = corners_info
            vis = self.image.copy()
            cv2.drawChessboardCorners(vis, pattern, corners.reshape(-1, 1, 2), True)
            self.canvas.set_image(vis)
        lines = [f"Method:      {cal.method}",
                 f"Scale:       {cal.mm_per_px:.6f} mm/px  ({1 / cal.mm_per_px:.2f} px/mm)",
                 f"RMS error:   {cal.rms_error_mm:.4f} mm" + (" (estimate)" if cal.details.get("rms_is_estimate")
                                                              else ""),
                 f"Perspective: {'corrected' if cal.perspective_corrected else 'not corrected'}",
                 f"Resolution:  {cal.image_size[0]}x{cal.image_size[1]}"]
        if "spacing_cv" in cal.details:
            lines.append(f"Square size spread: {100 * cal.details['spacing_cv']:.2f} %")
        lines.append("")
        lines.append(f"Check: {status.state.value} – {status.message}")
        self._write(self.result_text, "\n".join(lines))
        if status.is_valid:
            self.pending = cal
            self.save_btn.configure(state="normal")
        else:
            self.pending = None
            self.save_btn.configure(state="disabled")

    def _save(self) -> None:
        if self.pending is None:
            return
        if not messagebox.askyesno("Save calibration",
                                   "Save this as the new active calibration?\n\nAll following inspections "
                                   "will use it. Run the validation procedure after recalibrating.", parent=self):
            return
        saved = self.manager.save(self.pending)
        self._clear_pending()
        self._refresh_current()
        self.on_saved(saved)
        messagebox.showinfo("Calibration saved", f"Calibration v{saved.version} is now active.", parent=self)
