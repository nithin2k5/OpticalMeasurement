"""Main application window: header, navigation and the inspection screen.

Threading model: the camera and the inspection worker run in background
threads and never touch Tk. They hand data over through thread-safe queues
and a latest-frame slot, which ``_tick`` polls from the Tk main loop.
"""
from __future__ import annotations

import copy
import logging
import queue
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np

from camera.camera_manager import CameraManager, CameraState
from camera.image_capture import InspectionTrigger
from core.annotator import annotate
from core.calibration import CalibrationData, CalibrationStore
from core.config import AppSettings, save_settings
from core.image_processor import ImageLoadError, load_image
from core.inspection_service import InspectionService
from core.measurement_engine import InspectionResult, MeasurementEngine
from database.db_manager import DatabaseManager
from ui.calibration_page import CalibrationPage
from ui.camera_view import AcquisitionPanel, ImageCanvas
from ui.history_page import HistoryPage
from ui.measurement_panel import MeasurementPanel
from ui.settings_page import SettingsPage
from ui.theme import COLORS, FONT, STATUS_COLORS

log = logging.getLogger(__name__)
APP_NAME = "Foam & Cap Measurement System"
FILETYPES = [("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]


class StatusChip(ctk.CTkFrame):
    def __init__(self, master, title: str):
        super().__init__(master, fg_color=COLORS["card"], corner_radius=6)
        ctk.CTkLabel(self, text=title, font=FONT["small"], text_color=COLORS["muted"]).pack(side="left",
                                                                                           padx=(10, 6), pady=6)
        self.value = ctk.CTkLabel(self, text="--", font=FONT["small_bold"], corner_radius=4, fg_color=COLORS["idle"],
                                  text_color="white", width=90)
        self.value.pack(side="left", padx=(0, 8), pady=6)

    def set(self, text: str, colour: str) -> None:
        self.value.configure(text=text, fg_color=colour)


class MainWindow(ctk.CTk):
    def __init__(self, settings: AppSettings, settings_path: Path, calib_store: CalibrationStore):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title(APP_NAME)
        self.geometry("1500x900")
        self.minsize(1200, 760)
        self.configure(fg_color=COLORS["bg"])

        self.settings = settings
        self.settings_path = settings_path
        self.calib_store = calib_store
        self.calibration: CalibrationData = calib_store.load()
        self.db = DatabaseManager(settings.db_path)
        self.engine = MeasurementEngine(settings, self.calibration)
        self.service = InspectionService(self.engine, self.db, settings.images_path, settings.inspection.save_images)
        self._camera_events: "queue.Queue[tuple[CameraState, str]]" = queue.Queue()
        self.camera = CameraManager(settings.camera, on_state=lambda s, m: self._camera_events.put((s, m)))
        self.trigger = self._make_trigger()

        self.mode = "Image Upload"
        self.view = "Original"
        self.inspecting = False
        self.upload_image: np.ndarray | None = None
        self.upload_name = ""
        self.result: InspectionResult | None = None
        self.correction: InspectionResult | None = None  # pending manual correction
        self._last_frame_id = -1
        self._live_frame: np.ndarray | None = None
        self._busy_since: float | None = None

        self._build()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.bind("<space>", lambda e: self.capture() if self.mode == "Live Camera" and self._page == "inspection"
                  else None)
        self._update_header()
        self._tick()
        self._clock()

    # ================================================================ layout
    def _build(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color=COLORS["panel"], corner_radius=0, height=64)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(header, text=APP_NAME, font=FONT["title"]).pack(side="left", padx=18, pady=12)
        self.clock = ctk.CTkLabel(header, text="", font=FONT["h2"], text_color=COLORS["muted"])
        self.clock.pack(side="right", padx=18)
        self.chip_insp = StatusChip(header, "Inspection")
        self.chip_cal = StatusChip(header, "Calibration")
        self.chip_cam = StatusChip(header, "Camera")
        self.chip_sys = StatusChip(header, "System")
        for chip in (self.chip_insp, self.chip_cal, self.chip_cam, self.chip_sys):
            chip.pack(side="right", padx=5)

        nav = ctk.CTkFrame(self, fg_color=COLORS["panel"], corner_radius=0, width=150)
        nav.grid(row=1, column=0, sticky="ns")
        self.nav_buttons = {}
        for key, label in (("inspection", "Inspection"), ("calibration", "Calibration"),
                           ("history", "History"), ("settings", "Settings")):
            b = ctk.CTkButton(nav, text=label, width=130, height=40, anchor="w", corner_radius=6,
                              fg_color="transparent", hover_color=COLORS["secondary"],
                              command=lambda k=key: self.show_page(k))
            b.pack(padx=10, pady=(12 if key == "inspection" else 4, 4))
            self.nav_buttons[key] = b

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=1, column=1, sticky="nsew")
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=1)
        self.pages = {
            "inspection": self._build_inspection(content),
            "calibration": CalibrationPage(content, self.calib_store, lambda: self.calibration,
                                           self.on_calibration_saved, self.camera_frame,
                                           lambda: self.settings, self.on_settings_saved),
            "history": HistoryPage(content, self.db),
            "settings": SettingsPage(content, self.settings, self.on_settings_saved,
                                     lambda: self.calibration.summary() + (
                                         f"\nCalibrated {self.calibration.created_at}" if
                                         self.calibration.created_at else ""),
                                     lambda: self.show_page("calibration")),
        }
        for p in self.pages.values():
            p.grid(row=0, column=0, sticky="nsew")
        self.status = ctk.CTkLabel(self, text="Ready.", font=FONT["small"], text_color=COLORS["muted"], anchor="w")
        self.status.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 4))
        self.show_page("inspection")

    def _build_inspection(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkFrame(parent, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(0, weight=1)
        self.canvas = ImageCanvas(page)
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(10, 6), pady=(10, 6))
        self.canvas.set_image(None, "Select Image Upload → Browse, or Live Camera → Connect")
        self.acq = AcquisitionPanel(page, {
            "mode": self.set_mode, "connect": self.toggle_camera, "toggle_inspection": self.toggle_inspection,
            "capture": self.capture, "browse": self.browse, "process": self.process_upload,
            "view": self.set_view, "fit": self.canvas.fit, "zoom": self.canvas.zoom, "roi": self.start_roi,
        })
        self.acq.grid(row=1, column=0, sticky="ew", padx=(10, 6), pady=(0, 10))
        self.panel = MeasurementPanel(page, {"correct": self.start_correction, "accept": self.accept_correction,
                                             "reject": self.reject_correction}, width=380)
        self.panel.grid(row=0, column=1, rowspan=2, sticky="ns", padx=(0, 10), pady=10)
        self.panel.show_limits(self.settings.tolerances)
        self.panel.set_messages(self._readiness_text())
        return page

    def show_page(self, key: str) -> None:
        if self.correction is not None and key != "inspection":
            self.reject_correction()
        self._page = key
        self.pages[key].tkraise()
        for k, b in self.nav_buttons.items():
            b.configure(fg_color=COLORS["accent"] if k == key else "transparent")
        if key == "history":
            self.pages["history"].refresh()
        elif key == "settings":
            self.pages["settings"].load(self.settings)
        elif key == "calibration":
            self.pages["calibration"].refresh()

    # ================================================================ header
    def _readiness_text(self) -> str:
        notes = []
        if not self.calibration.has_scale:
            notes.append("⚠ No pixel-to-mm calibration: results will be INVALID until you calibrate "
                         "(Calibration screen).")
        if not self.settings.tolerances.is_configured():
            notes.append("⚠ Tolerance limits are not set: results will be INVALID until you set them "
                         "(Settings screen).")
        return "\n".join(notes) or "Ready. Acquire an image to inspect."

    def _update_header(self) -> None:
        ok = self.db.ping()
        self.chip_sys.set("READY" if ok else "DB ERROR", COLORS["pass"] if ok else COLORS["fail"])
        st = self.camera.state
        colour = {CameraState.CONNECTED: COLORS["pass"], CameraState.CONNECTING: COLORS["invalid"],
                  CameraState.ERROR: COLORS["fail"]}.get(st, COLORS["idle"])
        self.chip_cam.set(st.value.title() if st != CameraState.DISCONNECTED else "Off", colour)
        self.chip_cal.set("OK" if self.calibration.has_scale else "MISSING",
                          COLORS["pass"] if self.calibration.has_scale else COLORS["fail"])
        if self.correction is not None:
            self.chip_insp.set("CORRECTING", COLORS["invalid"])
        elif self.service.busy:
            self.chip_insp.set("PROCESSING", COLORS["accent"])
        elif self.inspecting:
            self.chip_insp.set("RUNNING", COLORS["pass"])
        else:
            self.chip_insp.set("IDLE", COLORS["idle"])

    def _clock(self) -> None:
        self.clock.configure(text=datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))
        self.after(1000, self._clock)

    def set_status(self, text: str) -> None:
        self.status.configure(text=text)

    # ================================================================ loop
    def _tick(self) -> None:
        try:
            while True:
                state, msg = self._camera_events.get_nowait()
                self._on_camera_state(state, msg)
        except queue.Empty:
            pass
        try:
            while True:
                jr = self.service.results.get_nowait()
                if jr.result is None:
                    messagebox.showerror("Inspection", f"Inspection failed: {jr.error}", parent=self)
                else:
                    self._show_result(jr.result)
        except queue.Empty:
            pass
        if self.mode == "Live Camera" and self.camera.is_running:
            frame, fid, _ = self.camera.latest()
            if frame is not None and fid != self._last_frame_id:
                self._last_frame_id = fid
                self._live_frame = frame
                if self.view == "Live" and self.correction is None:
                    self.canvas.set_image(frame)
                if self.inspecting and self.trigger.update(frame) and not self.service.busy:
                    self._submit(frame, f"camera {self.settings.camera.index}", show=False)
        self._update_header()
        self.after(30, self._tick)

    def _on_camera_state(self, state: CameraState, msg: str) -> None:
        self.set_status(msg)
        connected = state == CameraState.CONNECTED
        running = self.camera.is_running
        self.acq.btn_connect.configure(text="Disconnect" if running else "Connect")
        self.acq.btn_inspect.configure(state="normal" if connected else "disabled")
        self.acq.btn_capture.configure(state="normal" if connected else "disabled")
        if state == CameraState.ERROR and self.mode == "Live Camera":
            self.canvas.set_image(None, msg)
            if self.inspecting:
                self.panel.set_messages(f"✖ {msg}\nInspection paused until the camera reconnects.")

    # ================================================================ acquisition
    def set_mode(self, mode: str) -> None:
        if self.correction is not None:
            self.reject_correction()
        self.mode = mode
        self.acq.show_mode(mode)
        self.view = self.acq.view.get()
        if mode == "Image Upload":
            if self.inspecting:
                self.toggle_inspection()
            self.canvas.set_image(self.upload_image, "Browse for an image to inspect")
        else:
            self.canvas.set_image(self._live_frame, "Press Connect to start the camera")
        self._render_view()

    def set_view(self, view: str) -> None:
        self.view = view
        self._render_view()

    def _render_view(self) -> None:
        if self.correction is not None:
            return
        self.canvas.clear_overlays()
        if self.view == "Annotated":
            self.canvas.set_image(annotate(self.result) if self.result else None, "No inspection result yet")
        elif self.mode == "Live Camera":
            self.canvas.set_image(self._live_frame, "Press Connect to start the camera")
        else:
            self.canvas.set_image(self.upload_image, "Browse for an image to inspect")

    def _set_view(self, view: str) -> None:
        self.acq.view.set(view)
        self.set_view(view)

    def toggle_camera(self) -> None:
        if self.camera.is_running:
            if self.inspecting:
                self.toggle_inspection()
            self.camera.stop()
            self._live_frame = None
            self.canvas.set_image(None, "Camera disconnected")
        else:
            self.camera.settings = self.settings.camera
            self.camera.start()
        self.acq.btn_connect.configure(text="Disconnect" if self.camera.is_running else "Connect")

    def toggle_inspection(self) -> None:
        self.inspecting = not self.inspecting
        self.trigger = self._make_trigger()
        self.acq.btn_inspect.configure(text="Stop Inspection" if self.inspecting else "Start Inspection",
                                       fg_color=COLORS["fail"] if self.inspecting else COLORS["accent"])
        mode = self.settings.inspection.trigger
        self.set_status(f"Inspection {'started' if self.inspecting else 'stopped'} (trigger: {mode}).")

    def _make_trigger(self) -> InspectionTrigger:
        i = self.settings.inspection
        if hasattr(self, "acq"):
            hint = {"manual": "Trigger: Capture / Space", "interval": f"Trigger: every {i.interval_s:g} s",
                    "motion": "Trigger: new part (motion)"}[i.trigger]
            self.acq.trigger_label.configure(text=hint)
        return InspectionTrigger(i.trigger, i.interval_s, i.motion_threshold, i.stable_frames)

    def capture(self) -> None:
        if self._live_frame is None:
            self.set_status("No camera frame to capture.")
            return
        self._submit(self._live_frame.copy(), f"camera {self.settings.camera.index}", show=True)

    def camera_frame(self) -> np.ndarray | None:
        return None if self._live_frame is None else self._live_frame.copy()

    def browse(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Select image", filetypes=FILETYPES)
        if not path:
            return
        try:
            img = load_image(path)
        except ImageLoadError as e:
            messagebox.showerror("Image", str(e), parent=self)
            return
        if self.correction is not None:
            self.reject_correction()
        self.upload_image, self.upload_name = img, Path(path).name
        h, w = img.shape[:2]
        self.acq.file_label.configure(text=f"{self.upload_name}  ({w}x{h})")
        self.acq.btn_process.configure(state="normal")
        self._set_view("Original")
        self.set_status(f"Loaded {path}")
        if self.settings.inspection.auto_process_upload:
            self.process_upload()

    def process_upload(self) -> None:
        if self.upload_image is not None:
            self._submit(self.upload_image, self.upload_name, show=True)

    def _submit(self, image: np.ndarray, source: str, show: bool) -> None:
        if self.correction is not None:
            self.set_status("Finish the manual correction (Accept or Reject) first.")
            return
        if not self.service.submit(image, source):
            self.set_status("Still processing the previous image...")
            return
        self._show_on_result = show
        self.set_status(f"Processing {source}...")

    def _show_result(self, r: InspectionResult) -> None:
        self.result = r
        self.panel.show_result(r)
        self.panel.set_correction_state(r.image is not None, False)
        if getattr(self, "_show_on_result", True) or self.view == "Annotated":
            self._set_view("Annotated")
        verdict = r.overall.value
        extra = f": {r.message}" if r.overall.value == "INVALID" and r.message else ""
        self.set_status(f"Inspection #{r.record_id} {verdict}{extra}")

    # ================================================================ ROI
    def start_roi(self) -> None:
        img = self.canvas.image
        if img is None or self.correction is not None:
            self.set_status("Show an image first (it must be at the inspection resolution).")
            return
        h, w = img.shape[:2]
        x0, y0, x1, y1 = self.settings.detection.roi
        self.canvas.rect = (x0 * w, y0 * h, x1 * w, y1 * h)
        self.canvas.render()
        self.set_status("Drag a rectangle around the cap and foam, including some conduit after the foam.")

        def done(rect):
            new = copy.deepcopy(self.settings)
            new.detection.roi = [round(rect[0] / w, 4), round(rect[1] / h, 4), round(rect[2] / w, 4),
                                 round(rect[3] / h, 4)]
            self.on_settings_saved(new)
            self.set_status(f"ROI saved: {new.detection.roi}")
        self.canvas.draw_roi(done)

    # ================================================================ correction
    def start_correction(self) -> None:
        r = self.result
        if r is None or r.image is None:
            return
        self.correction = r
        self.canvas.set_image(r.image)
        self.canvas.clear_overlays()
        self.canvas.point_colors = {k: COLORS["marker"] for k in ("P1", "P2", "P3")}
        self.canvas.edit_points(["P1", "P2", "P3"], r.points or {}, self._correction_changed)
        self.panel.set_correction_state(True, True)
        msg = ("Drag P1 (cap start), P2 (cap/foam junction) and P3 (foam end) onto the boundaries."
               if r.points else "Click P1 (cap start), then P2 (cap/foam junction), then P3 (foam end).")
        self.panel.set_messages(msg + "\nZoom with the wheel, pan with the right button. Then Accept or Reject.")
        self.set_status("Manual correction: " + msg)
        if r.points:
            self._correction_changed(dict(r.points))

    def _correction_changed(self, pts: dict) -> None:
        if self.correction is None:
            return
        missing = [k for k in ("P1", "P2", "P3") if k not in pts]
        self.canvas.lines = []
        if missing:
            self.set_status(f"Click {missing[0]}.")
            self.canvas.render()
            return
        try:
            corrected = self.engine.recompute_manual(self.correction, pts)
        except ValueError as e:
            self.panel.set_messages(f"✖ {e}")
            return
        self._pending = corrected
        P = corrected.points
        self.canvas.lines = [(P["P1"], P["P2"], COLORS["cap"], 3), (P["P2"], P["P3"], COLORS["foam"], 3)]
        self.canvas.render()
        self.panel.show_result(corrected, pending=True)
        self.panel.set_correction_state(True, True)

    def accept_correction(self) -> None:
        pending = getattr(self, "_pending", None)
        if self.correction is None:
            return
        if pending is None or pending.points is None:
            self.set_status("Place all three points first.")
            return
        try:
            self.service.store_correction(pending)
        except (OSError, ValueError) as e:
            messagebox.showerror("Manual correction", f"Could not save the correction:\n{e}", parent=self)
            return
        self._end_correction()
        self.result = pending
        self.panel.show_result(pending)
        self._set_view("Annotated")
        self.set_status(f"Manual correction saved to record #{pending.record_id}: {pending.overall.value}.")

    def reject_correction(self) -> None:
        if self.correction is None:
            return
        self._end_correction()
        if self.result:
            self.panel.show_result(self.result)
        self._render_view()
        self.set_status("Manual correction discarded.")

    def _end_correction(self) -> None:
        self.correction = None
        self._pending = None
        self.canvas.stop_editing()
        self.canvas.clear_overlays()
        self.panel.set_correction_state(self.result is not None and self.result.image is not None, False)

    # ================================================================ config changes
    def _rebuild_engine(self) -> None:
        self.engine = MeasurementEngine(self.settings, self.calibration)
        self.service.set_engine(self.engine)
        self.service.save_images = self.settings.inspection.save_images
        if self.result is None:
            self.panel.show_limits(self.settings.tolerances)
            self.panel.set_messages(self._readiness_text())

    def on_settings_saved(self, new: AppSettings) -> None:
        camera_changed = new.camera != self.settings.camera
        self.settings = new
        save_settings(new, self.settings_path)
        self.trigger = self._make_trigger()
        self._rebuild_engine()
        if camera_changed and self.camera.is_running:
            self.camera.stop()
            self.camera.settings = new.camera
            self.camera.start()
        self.set_status("Settings saved.")

    def on_calibration_saved(self, calib: CalibrationData) -> None:
        self.calibration = calib
        self._rebuild_engine()
        self.set_status(f"Calibration {calib.calibration_id} saved: {calib.summary()}")

    def on_close(self) -> None:
        try:
            self.camera.stop()
            self.service.shutdown()
        finally:
            self.destroy()
