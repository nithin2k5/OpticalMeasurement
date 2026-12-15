"""Settings screen: tolerances, camera, detection, inspection trigger."""
from __future__ import annotations

import copy
import threading
from tkinter import messagebox
from typing import Callable

import customtkinter as ctk

from camera.camera_manager import BACKENDS, list_cameras
from core.config import TRIGGER_MODES, AppSettings
from ui.theme import COLORS, FONT

# (section, attribute, label, kind, hint); kinds: float, ofloat (blank allowed), int, bool,
# choice:<a|b|c>, slider:<lo>:<hi>
FIELDS = {
    "Tolerances (mm)": [
        ("tolerances", "cap_min_mm", "Cap A minimum", "ofloat", "blank = not configured"),
        ("tolerances", "cap_max_mm", "Cap A maximum", "ofloat", ""),
        ("tolerances", "foam_min_mm", "Foam B minimum", "ofloat", ""),
        ("tolerances", "foam_max_mm", "Foam B maximum", "ofloat", ""),
    ],
    "Camera": [
        ("camera", "index", "Camera index", "int", "0 = first camera"),
        ("camera", "backend", "Capture backend", "choice:auto|" + "|".join(BACKENDS), ""),
        ("camera", "width", "Resolution width", "int", "px"),
        ("camera", "height", "Resolution height", "int", "px"),
        ("camera", "fps", "Frame rate", "int", "fps"),
        ("camera", "auto_exposure", "Auto exposure", "bool", ""),
        ("camera", "exposure", "Exposure", "ofloat", "driver units, manual mode; blank = default"),
        ("camera", "brightness", "Brightness", "ofloat", "blank = driver default"),
        ("camera", "contrast", "Contrast", "ofloat", "blank = driver default"),
    ],
    "Detection": [
        ("detection", "roi", "ROI x0, y0, x1, y1", "roi", "fractions of the image, or use Set ROI"),
        ("detection", "expected_angle_deg", "Cap → foam direction", "float",
         "deg; 0 = cap left, 180 = cap right, 90 = cap top"),
        ("detection", "max_tilt_deg", "Maximum tilt", "float", "deg from the expected direction"),
        ("detection", "sensitivity", "Detection sensitivity", "slider:0:1", "higher finds weaker edges"),
        ("detection", "min_confidence", "Minimum confidence", "slider:0:1", "below this a result is INVALID"),
        ("detection", "min_half_width_px", "Min component radius", "int", "px, above the bare wire"),
        ("detection", "max_half_width_px", "Max component radius", "int", "px, above the foam"),
        ("detection", "max_center_offset_px", "Max cable sag", "int", "px around the fitted axis"),
        ("detection", "cap_match_min", "Cap match minimum", "float", "0-1, similarity to the taught cap (Calibration > Cap)"),
        ("detection", "cap_scale_range", "Cap size range", "float", "+- fraction of the taught size searched"),
        ("detection", "max_bend_px", "Max cable bend", "int", "px the centre line may curve away from a straight line; 0 = straight"),
        ("detection", "foam_width_ratio", "Foam / conduit width", "float", "minimum thickness ratio"),
        ("detection", "foam_texture_ratio", "Foam texture ratio", "float", "texture vs smooth parts"),
        ("detection", "cap_width_ratio", "Cap / conduit width", "float", "minimum thickness ratio"),
        ("detection", "body_width_ratio", "Body / conduit width", "float", ""),
        ("detection", "max_gap_px", "Max hidden stretch", "int", "px bridged where the part has no contrast"),
        ("detection", "min_segment_px", "Min section length", "int", "px"),
        ("detection", "edge_margin_px", "ROI edge margin", "int", "px"),
        ("detection", "max_occlusion_fraction", "Max hidden fraction", "float", "0..1"),
        ("detection", "max_edge_width_px", "Blur limit", "float", "max silhouette edge width, px"),
        ("detection", "max_saturated_fraction", "Max saturated fraction", "float", "0..1"),
        ("detection", "denoise", "Noise reduction", "bool", ""),
        ("detection", "clahe", "Contrast enhancement (CLAHE)", "bool", ""),
        ("detection", "normalize_lighting", "Lighting normalisation", "bool", "for uneven illumination"),
    ],
    "Inspection": [
        ("inspection", "trigger", "Live trigger", "choice:" + "|".join(TRIGGER_MODES),
         "manual = Capture button; interval; motion = once per new part"),
        ("inspection", "interval_s", "Trigger interval", "float", "s"),
        ("inspection", "motion_threshold", "Motion threshold", "float", "mean grey-level change"),
        ("inspection", "stable_frames", "Still frames before trigger", "int", ""),
        ("inspection", "save_images", "Save inspection images", "bool", ""),
        ("inspection", "auto_process_upload", "Process uploads immediately", "bool", ""),
    ],
}


class SettingsPage(ctk.CTkFrame):
    def __init__(self, master, settings: AppSettings, on_save: Callable[[AppSettings], None],
                 calibration_info: Callable[[], str], go_calibrate: Callable[[], None]):
        super().__init__(master, fg_color="transparent")
        self.settings = settings
        self.on_save = on_save
        self.calibration_info = calibration_info
        self.widgets: dict[tuple[str, str], tuple[str, object]] = {}

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=10, pady=(10, 0))
        ctk.CTkLabel(bar, text="Settings", font=FONT["title"]).pack(side="left")
        ctk.CTkButton(bar, text="Save", width=110, command=self.save).pack(side="right", padx=4)
        ctk.CTkButton(bar, text="Revert", width=90, fg_color=COLORS["secondary"],
                      command=lambda: self.load(self.settings)).pack(side="right", padx=4)
        ctk.CTkButton(bar, text="Defaults", width=90, fg_color=COLORS["secondary"],
                      command=self.defaults).pack(side="right", padx=4)

        body = ctk.CTkScrollableFrame(self, fg_color=COLORS["panel"])
        body.pack(fill="both", expand=True, padx=10, pady=10)
        body.grid_columnconfigure(2, weight=1)
        row = 0
        for section, fields in FIELDS.items():
            ctk.CTkLabel(body, text=section, font=FONT["h2"]).grid(row=row, column=0, sticky="w", padx=12,
                                                                    pady=(14, 4))
            if section == "Camera":
                self.cam_btn = ctk.CTkButton(body, text="Detect cameras", width=130, fg_color=COLORS["secondary"],
                                             command=self.detect_cameras)
                self.cam_btn.grid(row=row, column=1, sticky="w", pady=(14, 4))
            row += 1
            for sec, attr, label, kind, hint in fields:
                ctk.CTkLabel(body, text=label, font=FONT["body"]).grid(row=row, column=0, sticky="w", padx=24,
                                                                        pady=3)
                w = self._make(body, kind)
                w.grid(row=row, column=1, sticky="w", padx=8, pady=3)
                ctk.CTkLabel(body, text=hint, font=FONT["small"], text_color=COLORS["muted"]).grid(
                    row=row, column=2, sticky="w", padx=8)
                self.widgets[(sec, attr)] = (kind, w)
                row += 1
        ctk.CTkLabel(body, text="Calibration", font=FONT["h2"]).grid(row=row, column=0, sticky="w", padx=12,
                                                                      pady=(14, 4))
        row += 1
        self.cal_label = ctk.CTkLabel(body, text="", font=FONT["body"], justify="left")
        self.cal_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=24)
        ctk.CTkButton(body, text="Recalibrate...", width=130, command=go_calibrate).grid(row=row, column=2,
                                                                                         sticky="w", padx=8)
        self.load(settings)

    def _make(self, parent, kind: str):
        if kind == "bool":
            return ctk.CTkSwitch(parent, text="")
        if kind.startswith("choice:"):
            return ctk.CTkOptionMenu(parent, values=kind.split(":", 1)[1].split("|"), width=160)
        if kind.startswith("slider:"):
            _, lo, hi = kind.split(":")
            frame = ctk.CTkFrame(parent, fg_color="transparent")
            val = ctk.CTkLabel(frame, text="", width=40)
            s = ctk.CTkSlider(frame, from_=float(lo), to=float(hi), number_of_steps=20, width=160,
                              command=lambda v, l=val: l.configure(text=f"{v:.2f}"))
            s.pack(side="left")
            val.pack(side="left", padx=6)
            frame.slider, frame.value_label = s, val
            return frame
        return ctk.CTkEntry(parent, width=220 if kind == "roi" else 120)

    def refresh_calibration(self) -> None:
        self.cal_label.configure(text=self.calibration_info())

    def load(self, settings: AppSettings) -> None:
        # Start from the current settings: values changed elsewhere (ROI, taught
        # cap) must survive a later Save here.
        self.settings = settings
        self._fill(settings)

    def _fill(self, settings: AppSettings) -> None:
        for (sec, attr), (kind, w) in self.widgets.items():
            v = getattr(getattr(settings, sec), attr)
            if kind == "bool":
                w.select() if v else w.deselect()
            elif kind.startswith("choice:"):
                w.set(str(v))
            elif kind.startswith("slider:"):
                w.slider.set(float(v))
                w.value_label.configure(text=f"{float(v):.2f}")
            else:
                w.delete(0, "end")
                if kind == "roi":
                    w.insert(0, ", ".join(f"{x:.3f}" for x in v))
                elif v is not None:
                    w.insert(0, str(v))
        self.refresh_calibration()

    def collect(self) -> AppSettings:
        new = copy.deepcopy(self.settings)
        errors = []
        for (sec, attr), (kind, w) in self.widgets.items():
            target = getattr(new, sec)
            try:
                if kind == "bool":
                    v = bool(w.get())
                elif kind.startswith("choice:"):
                    v = w.get()
                elif kind.startswith("slider:"):
                    v = round(float(w.slider.get()), 3)
                else:
                    text = w.get().strip()
                    if kind == "ofloat":
                        v = float(text) if text else None
                    elif kind == "float":
                        v = float(text)
                    elif kind == "int":
                        v = int(text)
                    elif kind == "roi":
                        v = [float(x) for x in text.replace(";", ",").split(",")]
                        if len(v) != 4:
                            raise ValueError
                    else:
                        v = text
            except ValueError:
                errors.append(f"'{attr}' has an invalid value.")
                continue
            setattr(target, attr, v)
        errors += new.validate()
        if errors:
            raise ValueError("\n".join(errors))
        return new

    def save(self) -> None:
        try:
            new = self.collect()
        except ValueError as e:
            messagebox.showerror("Invalid settings", str(e), parent=self)
            return
        self.settings = new
        self.on_save(new)
        messagebox.showinfo("Settings", "Settings saved.", parent=self)

    def defaults(self) -> None:
        if messagebox.askyesno("Defaults", "Load default settings into the form? (Nothing is saved until you "
                                           "press Save. Tolerances are cleared.)", parent=self):
            d = AppSettings()
            d.images_dir, d.database_path = self.settings.images_dir, self.settings.database_path
            self._fill(d)  # form only: the taught cap and other non-form values are kept

    def detect_cameras(self) -> None:
        self.cam_btn.configure(state="disabled", text="Searching...")
        backend = self.widgets[("camera", "backend")][1].get()

        def work():
            found = list_cameras(backend=backend)
            self.after(0, lambda: done(found))

        def done(found):
            self.cam_btn.configure(state="normal", text="Detect cameras")
            messagebox.showinfo("Cameras", f"Cameras found at index: {', '.join(map(str, found))}" if found
                                else "No camera found. (A camera already open in this program is not listed.)",
                                parent=self)
        threading.Thread(target=work, daemon=True).start()
