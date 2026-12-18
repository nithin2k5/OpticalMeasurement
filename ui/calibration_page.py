"""Calibration screen: two-point, ruler, chessboard plane and lens calibration."""
from __future__ import annotations

import math
import threading
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable

import customtkinter as ctk
import numpy as np

from core.calibration import (CalibrationData, CalibrationError, CalibrationStore, Undistorter,
                              calibrate_lens, calibrate_plane_chessboard, detect_ruler_ticks, scale_from_points,
                              with_lens, with_scale)
from core.cap_reference import CONTEXT_PX, CapReference, cut_reference, library_entry
from core.config import AppSettings
from core.image_processor import ImageLoadError, load_image, to_bgr
from ui.camera_view import ImageCanvas
from ui.theme import COLORS, FONT

FILETYPES = [("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]

PLANE_NOTE = ("The scale is only valid on the plane where it was measured. Place the reference "
              "(ruler, gauge block, chessboard) at the height of the part's axis, in the same position "
              "and focus as during inspection. A reference nearer to or farther from the camera gives a "
              "different mm/px. Recalibrate whenever the camera, lens, focus or resolution changes.")


class CalibrationPage(ctk.CTkFrame):
    def __init__(self, master, store: CalibrationStore, get_calibration: Callable[[], CalibrationData],
                 on_saved: Callable[[CalibrationData], None], get_camera_frame: Callable[[], np.ndarray | None],
                 get_settings: Callable[[], AppSettings] | None = None,
                 on_settings_saved: Callable[[AppSettings], None] | None = None):
        super().__init__(master, fg_color="transparent")
        self.get_settings = get_settings
        self.on_settings_saved = on_settings_saved
        self.cap_crop: np.ndarray | None = None
        self.store = store
        self.get_calibration = get_calibration
        self.on_saved = on_saved
        self.get_camera_frame = get_camera_frame
        self.raw: np.ndarray | None = None  # as loaded
        self.image: np.ndarray | None = None  # lens-corrected, what points refer to
        self.pending: CalibrationData | None = None
        self.lens_files: list[str] = []

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(10, 4))
        ctk.CTkLabel(top, text="Calibration", font=FONT["title"]).pack(side="left")
        ctk.CTkButton(top, text="Use camera frame", width=140, command=self.use_camera).pack(side="right", padx=4)
        ctk.CTkButton(top, text="Load image...", width=120, command=self.load).pack(side="right", padx=4)

        self.canvas = ImageCanvas(self)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=(10, 6), pady=6)
        self.canvas.set_image(None, "Load a calibration image or use a camera frame")

        side = ctk.CTkScrollableFrame(self, width=360, fg_color=COLORS["panel"])
        side.grid(row=1, column=1, sticky="ns", padx=(0, 10), pady=6)
        self.current = ctk.CTkLabel(side, text="", font=FONT["small"], justify="left", wraplength=330, anchor="w")
        self.current.pack(fill="x", padx=10, pady=(10, 6))

        tabs = ctk.CTkTabview(side, width=340, height=430, command=self._tab_changed)
        tabs.pack(fill="x", padx=6)
        self.tabs = tabs
        for name in ("Two points", "Ruler", "Chessboard", "Lens", "Cap"):
            tabs.add(name)
        self._build_two_point(tabs.tab("Two points"))
        self._build_ruler(tabs.tab("Ruler"))
        self._build_chessboard(tabs.tab("Chessboard"))
        self._build_lens(tabs.tab("Lens"))
        self._build_cap(tabs.tab("Cap"))

        self.result = ctk.CTkLabel(side, text="", font=FONT["mono"], justify="left", wraplength=330, anchor="w")
        self.result.pack(fill="x", padx=10, pady=8)
        self.btn_save = ctk.CTkButton(side, text="Save Calibration", state="disabled", command=self.save,
                                      fg_color=COLORS["pass"])
        self.btn_save.pack(fill="x", padx=10, pady=(0, 8))
        ctk.CTkLabel(side, text=PLANE_NOTE, font=FONT["small"], text_color=COLORS["muted"], wraplength=330,
                     justify="left").pack(fill="x", padx=10, pady=(4, 12))
        self.refresh()

    # ------------------------------------------------------------ layout
    def _entry(self, parent, label: str, default: str) -> ctk.CTkEntry:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=3)
        ctk.CTkLabel(row, text=label, font=FONT["body"]).pack(side="left")
        e = ctk.CTkEntry(row, width=100)
        e.insert(0, default)
        e.pack(side="right")
        return e

    def _help(self, parent, text: str) -> None:
        ctk.CTkLabel(parent, text=text, font=FONT["small"], text_color=COLORS["muted"], wraplength=300,
                     justify="left").pack(fill="x", pady=(2, 8))

    def _build_two_point(self, t) -> None:
        self._help(t, "Click two points a known distance apart on a reference lying in the measurement plane "
                      "(gauge block, ruler marks, part drawing feature). Drag to adjust; zoom with the wheel.")
        ctk.CTkButton(t, text="Pick / reset points", command=lambda: self.pick(["A", "B"])).pack(fill="x", pady=3)
        self.known_mm = self._entry(t, "Known distance (mm)", "")
        ctk.CTkButton(t, text="Compute", command=self.compute_two_point).pack(fill="x", pady=6)

    def _build_ruler(self, t) -> None:
        self._help(t, "Click the start and end of a span along the ruler's graduation line (the line through the "
                      "tick marks). Ticks between the points are detected; adjust the points and detect again if "
                      "needed.")
        ctk.CTkButton(t, text="Pick / reset points", command=lambda: self.pick(["A", "B"])).pack(fill="x", pady=3)
        self.tick_mm = self._entry(t, "Tick spacing (mm)", "1.0")
        self.band_px = self._entry(t, "Sampling band (px)", "3")
        ctk.CTkButton(t, text="Detect ticks", command=self.compute_ruler).pack(fill="x", pady=6)

    def _build_chessboard(self, t) -> None:
        self._help(t, "Lay a printed chessboard flat in the measurement plane. Counts are inner corners. "
                      "This also corrects perspective (camera not exactly square to the part).")
        self.cb_cols = self._entry(t, "Inner corners across", "9")
        self.cb_rows = self._entry(t, "Inner corners down", "6")
        self.cb_square = self._entry(t, "Square size (mm)", "5.0")
        ctk.CTkButton(t, text="Detect & compute", command=self.compute_chessboard).pack(fill="x", pady=6)

    def _build_lens(self, t) -> None:
        self._help(t, "Lens distortion: select 10-20 photos of a chessboard in different positions and tilts, "
                      "taken with the inspection camera at the inspection resolution. After saving, the "
                      "pixel-to-mm scale must be calibrated again.")
        ctk.CTkButton(t, text="Select images...", command=self.pick_lens_files).pack(fill="x", pady=3)
        self.lens_label = ctk.CTkLabel(t, text="No images selected", font=FONT["small"], text_color=COLORS["muted"])
        self.lens_label.pack(fill="x")
        self.lens_cols = self._entry(t, "Inner corners across", "9")
        self.lens_rows = self._entry(t, "Inner corners down", "6")
        self.lens_square = self._entry(t, "Square size (mm)", "5.0")
        self.btn_lens = ctk.CTkButton(t, text="Calibrate lens", command=self.compute_lens)
        self.btn_lens.pack(fill="x", pady=6)

    def _build_cap(self, t) -> None:
        self._help(t, "Teach each cap design once per camera setup: load an inspection image, then drag a box "
                      "tightly around the cap, starting exactly at its tip and ending where the cap ends, and add "
                      "it. Each inspection searches the image for all taught caps, which works even among fixture "
                      "blocks. Caps are recognised by their shape, so one taught cap also finds the same design in "
                      "other colours; teach every other design (and teach again after a zoom change). Use an image "
                      "at the inspection resolution.")
        ctk.CTkButton(t, text="Draw box around the cap", command=self.draw_cap).pack(fill="x", pady=3)
        self.btn_cap_save = ctk.CTkButton(t, text="Add taught cap", state="disabled", command=self.save_cap,
                                          fg_color=COLORS["pass"])
        self.btn_cap_save.pack(fill="x", pady=3)
        ctk.CTkButton(t, text="Remove last taught cap", command=self.remove_last_cap).pack(fill="x", pady=3)
        ctk.CTkButton(t, text="Forget all taught caps", command=self.clear_cap).pack(fill="x", pady=3)
        self.cap_status = ctk.CTkLabel(t, text="", font=FONT["small"], wraplength=300, justify="left", anchor="w")
        self.cap_status.pack(fill="x", pady=(6, 0))

    def _cap_state_text(self) -> str:
        if self.get_settings is None:
            return ""
        d = self.get_settings().detection
        try:
            refs = CapReference.all_from_settings(d)
        except Exception:  # noqa: BLE001 - shown to the operator
            return "A taught cap is unreadable: forget the taught caps and teach them again."
        if not refs:
            return "No cap taught: the cap is located from the cable's thickness profile."
        sizes = ", ".join(f"{w}x{h}" for w, h in (r.size for r in refs))
        n = len(refs)
        return (f"{n} taught cap{'s' if n > 1 else ''} ({sizes} px). "
                f"Minimum match {d.cap_match_min:.0%}.")

    def draw_cap(self) -> None:
        if self.image is None:
            messagebox.showinfo("Cap", "Load an inspection image first.", parent=self)
            return
        self.canvas.marks, self.canvas.lines, self.canvas.rect = [], [], None
        self.canvas.render()
        self.cap_status.configure(text="Drag from the cap tip to the cap's other end, just enclosing its outline.")

        def done(rect):
            try:
                self.cap_crop = cut_reference(self.image, rect)
            except ValueError as e:
                self.cap_crop = None
                self.cap_status.configure(text=str(e))
                self.btn_cap_save.configure(state="disabled")
                return
            h, w = (n - 2 * CONTEXT_PX for n in self.cap_crop.shape[:2])
            self.cap_status.configure(text=f"Cap box {w}x{h} px. Check that it starts exactly at the tip, "
                                           "then press Add taught cap.")
            self.btn_cap_save.configure(state="normal")
        self.canvas.draw_roi(done)

    def save_cap(self) -> None:
        if self.cap_crop is None or self.get_settings is None or self.on_settings_saved is None:
            return
        import copy
        new = copy.deepcopy(self.get_settings())
        new.detection.cap_library = list(new.detection.cap_library) + [
            library_entry(self.cap_crop, int(self.image.shape[1]))]
        self.on_settings_saved(new)
        self.cap_crop = None
        self.btn_cap_save.configure(state="disabled")
        self.cap_status.configure(text="✔ Added. " + self._cap_state_text())

    def remove_last_cap(self) -> None:
        if self.get_settings is None or self.on_settings_saved is None:
            return
        import copy
        new = copy.deepcopy(self.get_settings())
        d = new.detection
        if d.cap_library:
            d.cap_library = list(d.cap_library)[:-1]
        elif d.cap_reference:
            d.cap_reference, d.cap_reference_width, d.cap_reference_pad = "", 0, 0
        else:
            return
        self.on_settings_saved(new)
        self.cap_status.configure(text="Removed. " + self._cap_state_text())

    def clear_cap(self) -> None:
        if self.get_settings is None or self.on_settings_saved is None:
            return
        d = self.get_settings().detection
        if not d.cap_reference and not d.cap_library:
            return
        if not messagebox.askyesno("Cap", "Forget all taught caps? The cap will then be located from the "
                                          "thickness profile only.", parent=self):
            return
        import copy
        new = copy.deepcopy(self.get_settings())
        new.detection.cap_reference = ""
        new.detection.cap_reference_width = 0
        new.detection.cap_reference_pad = 0
        new.detection.cap_library = []
        self.on_settings_saved(new)
        self.cap_status.configure(text=self._cap_state_text())

    # ------------------------------------------------------------ state
    def refresh(self) -> None:
        c = self.get_calibration()
        lines = [f"Current: {c.summary()}"]
        if c.calibration_id:
            lines.append(f"ID {c.calibration_id}, {c.created_at or '-'}")
        if c.image_size:
            lines.append(f"Made at {c.image_size[0]}x{c.image_size[1]} px")
        if c.has_lens:
            lines.append(f"Lens RMS {c.lens_rms_px:.3f} px ({c.lens_calibrated_at})")
        self.current.configure(text="\n".join(lines))
        if hasattr(self, "cap_status"):
            self.cap_status.configure(text=self._cap_state_text())

    def _tab_changed(self) -> None:
        self.pending = None
        self.btn_save.configure(state="disabled")
        self.result.configure(text="")
        self.canvas.marks = []

    def set_image(self, raw: np.ndarray) -> None:
        self.raw = to_bgr(raw)
        try:
            self.image = Undistorter(self.get_calibration())(self.raw)
        except CalibrationError as e:
            messagebox.showwarning("Lens correction", f"{e}\nShowing the uncorrected image.", parent=self)
            self.image = self.raw
        self.canvas.clear_overlays()
        self.canvas.set_image(self.image)
        self.pending = None
        self.btn_save.configure(state="disabled")
        self.result.configure(text="")

    def load(self) -> None:
        path = filedialog.askopenfilename(parent=self, filetypes=FILETYPES, title="Calibration image")
        if not path:
            return
        try:
            self.set_image(load_image(path))
        except ImageLoadError as e:
            messagebox.showerror("Image", str(e), parent=self)

    def use_camera(self) -> None:
        frame = self.get_camera_frame()
        if frame is None:
            messagebox.showwarning("Camera", "No camera frame available. Connect the camera on the Inspection "
                                             "screen first.", parent=self)
            return
        self.set_image(frame)

    def pick(self, names: list[str]) -> None:
        if self.image is None:
            messagebox.showinfo("Calibration", "Load an image first.", parent=self)
            return
        self.canvas.marks = []
        self.canvas.lines = []
        self.canvas.edit_points(names, {}, self._points_changed)
        self.result.configure(text="Click point A, then point B.")

    def _points_changed(self, pts: dict) -> None:
        self.canvas.lines = []
        if "A" in pts and "B" in pts:
            self.canvas.lines = [(pts["A"], pts["B"], COLORS["roi"], 1)]
            self.result.configure(text=f"Distance: {math.dist(pts['A'], pts['B']):.2f} px")
        self.canvas.render()
        self.pending = None
        self.btn_save.configure(state="disabled")

    def _two_points(self):
        p = self.canvas.points
        if "A" not in p or "B" not in p:
            raise CalibrationError("Place both points A and B on the image first.")
        return p["A"], p["B"]

    def _float(self, entry: ctk.CTkEntry, name: str) -> float:
        try:
            return float(entry.get().replace(",", "."))
        except ValueError:
            raise CalibrationError(f"{name} must be a number.")

    def _int(self, entry: ctk.CTkEntry, name: str) -> int:
        try:
            return int(entry.get())
        except ValueError:
            raise CalibrationError(f"{name} must be a whole number.")

    def _size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h

    def _run(self, fn) -> None:
        try:
            fn()
        except CalibrationError as e:
            self.pending = None
            self.btn_save.configure(state="disabled")
            self.result.configure(text=f"✖ {e}")

    # ------------------------------------------------------------ methods
    def compute_two_point(self) -> None:
        def work():
            a, b = self._two_points()
            known = self._float(self.known_mm, "Known distance")
            mmpp, px = scale_from_points(a, b, known)
            self.pending = with_scale(self.get_calibration(), method="two_point", mm_per_pixel=mmpp,
                                      image_size=self._size(), reference_mm=known, reference_px=px, points=[a, b])
            self.result.configure(text=f"Pixel distance: {px:.2f} px\nScale: {mmpp:.6f} mm/px\n"
                                       f"        ({1 / mmpp:.3f} px/mm)")
            self.btn_save.configure(state="normal")
        self._run(work)

    def compute_ruler(self) -> None:
        def work():
            a, b = self._two_points()
            spacing = self._float(self.tick_mm, "Tick spacing")
            band = self._int(self.band_px, "Sampling band")
            r = detect_ruler_ticks(self.image, a, b, spacing, band_px=band)
            self.canvas.marks = [(x, y, COLORS["marker"]) for x, y in r.tick_points]
            self.canvas.render()
            n = len(r.tick_positions)
            self.pending = with_scale(self.get_calibration(), method="ruler", mm_per_pixel=r.mm_per_pixel,
                                      image_size=self._size(), reference_mm=spacing * (n - 1),
                                      reference_px=r.period_px * (n - 1), points=[a, b],
                                      notes=f"{n} ticks, spacing {spacing} mm, residual {r.residual_px:.3f} px")
            warn = "\n⚠ Irregular ticks: check the points." if r.residual_px > 0.15 * r.period_px else ""
            self.result.configure(text=f"Ticks found: {n}\nTick period: {r.period_px:.3f} px\n"
                                       f"Regularity (RMS): {r.residual_px:.3f} px\n"
                                       f"Scale: {r.mm_per_pixel:.6f} mm/px{warn}\n"
                                       "Green marks show the detected ticks.")
            self.btn_save.configure(state="normal")
        self._run(work)

    def compute_chessboard(self) -> None:
        def work():
            if self.image is None:
                raise CalibrationError("Load an image first.")
            pattern = (self._int(self.cb_cols, "Corners across"), self._int(self.cb_rows, "Corners down"))
            square = self._float(self.cb_square, "Square size")
            r = calibrate_plane_chessboard(self.image, pattern, square)
            self.canvas.stop_editing()
            self.canvas.points = {}
            self.canvas.lines = []
            self.canvas.marks = [(float(x), float(y), COLORS["marker"]) for x, y in r.corners.reshape(-1, 2)]
            self.canvas.render()
            self.pending = with_scale(self.get_calibration(), method="chessboard_plane", mm_per_pixel=r.mm_per_pixel,
                                      image_size=self._size(), homography=r.homography,
                                      notes=f"{pattern[0]}x{pattern[1]} corners, {square} mm squares, "
                                            f"RMS {r.rms_mm:.4f} mm")
            self.result.configure(text=f"Corners: {pattern[0] * pattern[1]}\nAverage scale: {r.mm_per_pixel:.6f} "
                                       f"mm/px\nFit RMS: {r.rms_mm:.4f} mm\nPerspective corrected.")
            self.btn_save.configure(state="normal")
        self._run(work)

    def pick_lens_files(self) -> None:
        files = filedialog.askopenfilenames(parent=self, filetypes=FILETYPES, title="Chessboard images")
        if files:
            self.lens_files = list(files)
            self.lens_label.configure(text=f"{len(files)} image(s) selected")

    def compute_lens(self) -> None:
        try:
            if len(self.lens_files) < 5:
                raise CalibrationError("Select at least 5 chessboard images.")
            pattern = (self._int(self.lens_cols, "Corners across"), self._int(self.lens_rows, "Corners down"))
            square = self._float(self.lens_square, "Square size")
        except CalibrationError as e:
            self.result.configure(text=f"✖ {e}")
            return
        self.btn_lens.configure(state="disabled", text="Calibrating...")
        files = list(self.lens_files)

        def work():
            try:
                images = [load_image(f) for f in files]
                res = calibrate_lens(images, pattern, square)
                self.after(0, lambda: done(res, None))
            except (CalibrationError, ImageLoadError) as e:
                self.after(0, lambda e=e: done(None, str(e)))

        def done(res, err):
            self.btn_lens.configure(state="normal", text="Calibrate lens")
            if err:
                self.result.configure(text=f"✖ {err}")
                return
            self.pending = with_lens(self.get_calibration(), res)
            q = "good" if res.rms_px < 0.5 else "acceptable" if res.rms_px < 1.0 else "poor: retake images"
            self.result.configure(text=f"Views used: {res.used_images}/{len(files)}\nRMS reprojection: "
                                       f"{res.rms_px:.3f} px ({q})\nImage size: {res.image_size[0]}x"
                                       f"{res.image_size[1]}\n⚠ Saving resets the mm/px scale.")
            self.btn_save.configure(state="normal")
        threading.Thread(target=work, daemon=True).start()

    def save(self) -> None:
        if self.pending is None:
            return
        if self.pending.has_lens and not self.pending.has_scale and self.get_calibration().has_scale:
            if not messagebox.askyesno("Lens calibration", "Saving the lens calibration clears the current "
                                                           "pixel-to-mm scale. Measurements stay INVALID until you "
                                                           "calibrate the scale again. Continue?", parent=self):
                return
        self.store.save(self.pending)
        saved = self.pending
        self.pending = None
        self.btn_save.configure(state="disabled")
        self.on_saved(saved)
        self.refresh()
        if self.raw is not None and saved.has_lens:
            self.set_image(self.raw)  # show with the new lens correction
        self.result.configure(text=f"✔ Saved as {saved.calibration_id}.")
