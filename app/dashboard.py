"""OptiLength 2D main dashboard.

Threading model
---------------
* ``CameraAcquire`` thread (vision.camera.CameraManager) grabs frames.
* A single-worker ``ThreadPoolExecutor`` runs inspections, image saving and
  database writes.
* Background threads never touch Tk widgets. They post messages to
  ``self._ui_queue``, which the Tk main loop drains every 50 ms
  (``_drain_ui_queue``). The live preview is pulled by the main loop
  (``_update_preview``).

Garbage collection
------------------
Tk objects (PhotoImage, Variables, closed dialogs) must only be finalised on
the Tk thread. If Python's cyclic GC happens to run on the camera or worker
thread, Tcl aborts the process ("deleted by the wrong thread"). Automatic
cyclic GC is therefore turned off while the dashboard runs and
``gc.collect()`` is called from the Tk main loop instead (``_gc_tick``).
Reference counting still frees non-cyclic garbage immediately.

Stale-result protection
-----------------------
Each inspection carries a sequence number. Results that arrive after the
configuration or calibration changed (or after a newer inspection started)
are thrown away. The panels are reset to *processing* the moment an
inspection starts, so an earlier result is never shown as the new one.
"""

from __future__ import annotations

import gc
import logging
import queue
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from tkinter import messagebox, ttk

from app import styles
from app.calibration_view import CalibrationWindow
from app.camera_view import ImageCanvas
from app.configuration import ConfigurationWindow, REF_COLORS, require_authorization
from app.history_view import HistoryWindow
from app.widgets import MeasurementPanel, OverallResultPanel, StatusChip
from core.config_manager import MEASUREMENT_REFERENCES, ConfigManager
from core.inspection_service import DECISION_ACCEPTED, DECISION_AUTO, DECISION_REJECTED, InspectionService
from vision.camera import CameraManager, CameraStatus, ImageFileSource, create_source
from vision.measurement_engine import InspectionResult, Status, ToleranceSpec
from vision.visualization import M1_COLOR, M2_COLOR, render_inspection

log = logging.getLogger(__name__)

#: Interval of main-thread garbage collection (see module docstring).
GC_INTERVAL_MS = 2000


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


class Dashboard:
    def __init__(self, root: tk.Tk, config: ConfigManager, service: InspectionService):
        self.root = root
        self.config = config
        self.service = service
        self._ui_queue: queue.Queue = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="InspectWorker")
        self._seq = 0
        self._busy = False
        self._pending: tuple[InspectionResult, bool] | None = None
        self._last_frame_id: int | None = None
        self._closing = False

        settings = config.settings
        self.camera = CameraManager(create_source(settings["camera"]),
                                    reconnect_interval_s=settings["camera"]["reconnect_interval_s"],
                                    max_read_failures=settings["camera"]["max_read_failures"],
                                    on_status=lambda s, m: self._ui_queue.put(("camera_status", s, m)))

        root.title("OptiLength 2D – Dual-Zone Optical Cable Length Inspection")
        self._fit_to_screen()
        styles.apply_theme(root)
        root.report_callback_exception = self._on_tk_exception
        root.protocol("WM_DELETE_WINDOW", self.close)

        self._build_header()
        self._build_body()
        self._build_statusbar()
        self._bind_keys()
        self._apply_specs()
        self._reset_results()

        self._gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        self.root.after(GC_INTERVAL_MS, self._gc_tick)

        self.camera.start()
        self.root.after(50, self._drain_ui_queue)
        self.root.after(100, self._update_preview)
        self.root.after(200, self._tick)
        self.set_message("System ready. Press START INSPECTION (F5) to measure.")

    # ======================================================================= #
    # Layout
    # ======================================================================= #
    def _fit_to_screen(self) -> None:
        """Use the whole screen on small displays; a 1600x940 window on large ones."""
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.minsize(min(1200, sw - 20), min(700, sh - 60))
        if sw < 1680 or sh < 1020:
            try:
                self.root.state("zoomed")              # Windows / some X11 window managers
            except tk.TclError:
                self.root.geometry(f"{sw - 20}x{sh - 80}+0+0")
        else:
            self.root.geometry(f"1600x940+{(sw - 1600) // 2}+{(sh - 940) // 3}")

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=styles.PANEL, height=70)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Frame(header, bg=styles.ACCENT, width=6).pack(side="left", fill="y")
        title_box = tk.Frame(header, bg=styles.PANEL)
        title_box.pack(side="left", padx=16)
        tk.Label(title_box, text="OptiLength 2D", bg=styles.PANEL, fg=styles.TEXT, font=styles.FONT_TITLE).pack(
            anchor="w", pady=(8, 0))
        tk.Label(title_box, text="Dual-Zone Optical Cable Length Measurement & Inspection", bg=styles.PANEL,
                 fg=styles.MUTED, font=styles.FONT_SUBTITLE).pack(anchor="w")

        self.clock = tk.Label(header, text="", bg=styles.PANEL, fg=styles.MUTED, font=(styles.MONO, 11))
        self.clock.pack(side="right", padx=16)
        self.cal_chip = StatusChip(header, "Calibration")
        self.cal_chip.pack(side="right", padx=6)
        self.cam_chip = StatusChip(header, "Camera")
        self.cam_chip.pack(side="right", padx=6)
        self.cam_chip.set("CONNECTING")

    def _build_body(self) -> None:
        body = tk.Frame(self.root, bg=styles.BG)
        body.pack(fill="both", expand=True, padx=10, pady=10)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # -- action sidebar ----------------------------------------------------- #
        side = tk.Frame(body, bg=styles.PANEL, width=250, highlightthickness=1, highlightbackground=styles.BORDER)
        side.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        side.grid_propagate(False)
        side.columnconfigure(0, weight=1)
        tk.Label(side, text="OPERATION", bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL).grid(
            row=0, column=0, sticky="w", padx=12, pady=(12, 4))
        self.start_btn = ttk.Button(side, text="▶  START INSPECTION", style="Accent.TButton",
                                    command=self.start_inspection)
        self.start_btn.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 6))
        self.capture_btn = ttk.Button(side, text="◉  Capture Image", style="Tool.TButton",
                                      command=self.capture_image)
        self.capture_btn.grid(row=2, column=0, sticky="ew", padx=10, pady=3)

        # Operator review (shown only while a result awaits accept / reject).
        self.review = tk.Frame(side, bg=styles.PANEL, highlightthickness=1, highlightbackground=styles.WARN)
        self.review_label = tk.Label(self.review, text="REVIEW RESULT\nCheck the detected positions in the "
                                                       "Inspection View, then accept or reject.",
                                     bg=styles.PANEL, fg=styles.WARN, font=styles.FONT_SMALL, wraplength=215,
                                     justify="left")
        self.review_label.pack(fill="x", padx=8, pady=(6, 4))
        self.accept_btn = ttk.Button(self.review, text="✔  ACCEPT  (Enter)", style="Ok.TButton",
                                     command=lambda: self.decide(DECISION_ACCEPTED))
        self.accept_btn.pack(fill="x", padx=8, pady=(0, 4))
        self.reject_btn = ttk.Button(self.review, text="✖  REJECT  (Esc)", style="Ng.TButton",
                                     command=lambda: self.decide(DECISION_REJECTED))
        self.reject_btn.pack(fill="x", padx=8, pady=(0, 8))
        self._review_grid = dict(row=3, column=0, sticky="ew", padx=10, pady=(6, 0))

        tk.Label(side, text="SETUP", bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL).grid(
            row=4, column=0, sticky="w", padx=12, pady=(16, 4))
        for row, (text, cmd) in enumerate((
                ("⌖  Recalibrate", self.open_calibration),
                ("⚙  Camera Settings", lambda: self.open_configuration("Camera")),
                ("☰  Measurement Configuration", lambda: self.open_configuration("Tolerances")),
        ), start=5):
            ttk.Button(side, text=text, style="Tool.TButton", command=cmd).grid(row=row, column=0, sticky="ew",
                                                                                padx=10, pady=3)
        tk.Label(side, text="RECORDS", bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL).grid(
            row=8, column=0, sticky="w", padx=12, pady=(16, 4))
        ttk.Button(side, text="▤  Inspection History", style="Tool.TButton", command=self.open_history).grid(
            row=9, column=0, sticky="ew", padx=10, pady=3)

        self.test_box = tk.Frame(side, bg=styles.PANEL)
        self.test_box.grid(row=10, column=0, sticky="ew", padx=10, pady=(18, 4))
        tk.Label(self.test_box, text="IMAGE TEST MODE", bg=styles.PANEL, fg=styles.WARN, font=styles.FONT_BOLD).pack(
            anchor="w")
        tk.Label(self.test_box, text="Still images, not a live camera.\nNot for production records.",
                 bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL, justify="left").pack(anchor="w")
        nav = tk.Frame(self.test_box, bg=styles.PANEL)
        nav.pack(fill="x", pady=4)
        ttk.Button(nav, text="◀ Prev", command=lambda: self._step_test_image(-1)).pack(side="left", expand=True,
                                                                                      fill="x")
        ttk.Button(nav, text="Next ▶", command=lambda: self._step_test_image(1)).pack(side="left", expand=True,
                                                                                     fill="x", padx=(4, 0))
        self.test_file_label = tk.Label(self.test_box, text="", bg=styles.PANEL, fg=styles.TEXT,
                                        font=styles.FONT_SMALL, wraplength=200, justify="left")
        self.test_file_label.pack(anchor="w")

        side.rowconfigure(11, weight=1)
        self.info_label = tk.Label(side, text="", bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL,
                                   justify="left", anchor="sw", wraplength=225)
        self.info_label.grid(row=12, column=0, sticky="sew", padx=12, pady=10)

        # -- image area --------------------------------------------------------- #
        self.views = ttk.Notebook(body)
        self.views.grid(row=0, column=1, sticky="nsew")
        self.live_view = ImageCanvas(self.views, placeholder="CONNECTING TO CAMERA…")
        self.inspect_view = ImageCanvas(self.views, placeholder="No inspection yet – press START INSPECTION")
        self.views.add(self.live_view, text="  Live Camera  ")
        self.views.add(self.inspect_view, text="  Inspection View  ")

        # -- results column ------------------------------------------------------- #
        results = tk.Frame(body, bg=styles.BG, width=370)
        results.grid(row=0, column=2, sticky="ns", padx=(10, 0))
        results.pack_propagate(False)
        self.overall = OverallResultPanel(results)
        self.overall.pack(fill="x")
        self.m_panels = {
            "M1": MeasurementPanel(results, "M1", "Measurement 1", _bgr_to_hex(M1_COLOR)),
            "M2": MeasurementPanel(results, "M2", "Measurement 2", _bgr_to_hex(M2_COLOR)),
        }
        for panel in self.m_panels.values():
            panel.pack(fill="x", pady=(10, 0))


    def _build_statusbar(self) -> None:
        bar = tk.Frame(self.root, bg=styles.PANEL, height=28)
        bar.pack(fill="x", side="bottom")
        self.status_msg = tk.Label(bar, text="", bg=styles.PANEL, fg=styles.TEXT, font=styles.FONT_SMALL, anchor="w")
        self.status_msg.pack(side="left", fill="x", expand=True, padx=10)
        self.stats_label = tk.Label(bar, text="", bg=styles.PANEL, fg=styles.MUTED, font=styles.FONT_SMALL)
        self.stats_label.pack(side="right", padx=10)

    def _bind_keys(self) -> None:
        self.root.bind("<F5>", lambda _e: self.start_inspection())
        self.root.bind("<F8>", lambda _e: self.capture_image())
        self.root.bind("<Return>", lambda _e: self._pending and self.decide(DECISION_ACCEPTED))
        self.root.bind("<Escape>", lambda _e: self._pending and self.decide(DECISION_REJECTED))

    # ======================================================================= #
    # State helpers
    # ======================================================================= #
    def set_message(self, text: str, level: int = logging.INFO) -> None:
        color = {logging.WARNING: styles.WARN, logging.ERROR: styles.NG}.get(level, styles.TEXT)
        self.status_msg.configure(text=f"{datetime.now():%H:%M:%S}  {text}", fg=color)
        log.log(level, "UI: %s", text)

    def _apply_specs(self) -> None:
        measurement = self.config.measurement
        for key, panel in self.m_panels.items():
            spec = ToleranceSpec.from_dict(measurement["measurements"][key])
            panel.set_spec(spec, *MEASUREMENT_REFERENCES[key])
        for key, ref in measurement["references"].items():
            self.live_view.set_rect(key, tuple(ref["roi"]), REF_COLORS.get(key, styles.ACCENT))

    def _reset_results(self, info: str = "") -> None:
        for panel in self.m_panels.values():
            panel.show_not_measured()
        self.overall.set("NOT MEASURED", info)
        self._set_pending(None)

    def _invalidate(self, reason: str) -> None:
        """Discard in-flight and displayed results (configuration/calibration changed)."""
        self._seq += 1
        self._busy = False
        self._reset_results(reason)
        self.inspect_view.clear("Results cleared – " + reason)
        self._update_buttons()

    def _set_pending(self, pending: tuple[InspectionResult, bool] | None) -> None:
        self._pending = pending
        if pending is None:
            self.review.grid_remove()
        else:
            self.review.grid(**self._review_grid)
        self._update_buttons()

    def _update_buttons(self) -> None:
        can_start = not self._busy and self._pending is None and self.camera.is_streaming
        self.start_btn.configure(state="normal" if can_start else "disabled")
        self.capture_btn.configure(state="normal" if self.camera.is_streaming else "disabled")

    def _frame_size(self) -> tuple[int, int] | None:
        frame = self.camera.latest()
        return frame.size if frame else None

    # ======================================================================= #
    # Periodic tasks (main thread)
    # ======================================================================= #
    def _tick(self) -> None:
        if self._closing:
            return
        self.clock.configure(text=datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))
        status = self.service.calibration_status(self._frame_size())
        self.cal_chip.set(status.state.value if not status.is_valid
                          else f"VALID v{status.calibration.version}", status.state.value, status.message)
        is_test = isinstance(self.camera.source, ImageFileSource)
        if is_test:
            self.test_box.grid()
            current = self.camera.source.current_file
            self.test_file_label.configure(text=current.name if current else "no images found")
        else:
            self.test_box.grid_remove()
        cal = status.calibration
        self.info_label.configure(
            text=f"Source: {self.camera.source.label}\n"
                 f"Calibration: {status.state.value}"
                 + (f" v{cal.version}, {cal.mm_per_px:.5f} mm/px" if cal else "") + "\n"
                 f"{status.message if not status.is_valid else ''}")
        self.root.after(1000, self._tick)

    def _update_preview(self) -> None:
        if self._closing:
            return
        frame = self.camera.latest()
        if frame is None:
            if self._last_frame_id is not None or self.live_view.image is None:
                status = self.camera.status
                text = "NO SIGNAL – " + (self.camera.status_message or status.value)
                self.live_view.clear(text)
                self.live_view.set_banner(None)
                self._last_frame_id = None
        elif frame.frame_id != self._last_frame_id:
            self._last_frame_id = frame.frame_id
            self.live_view.set_image(frame.image)
            self.live_view.set_banner("IMAGE TEST MODE – " + frame.source_label.split(": ", 1)[-1]
                                      if frame.test_mode else None)
        interval = int(self.config.settings["ui"]["preview_interval_ms"])
        self.root.after(interval, self._update_preview)

    def _gc_tick(self) -> None:
        if self._closing:
            return
        gc.collect()
        self.root.after(GC_INTERVAL_MS, self._gc_tick)

    def _drain_ui_queue(self) -> None:
        try:
            while True:
                msg = self._ui_queue.get_nowait()
                handler = getattr(self, f"_on_{msg[0]}")
                handler(*msg[1:])
        except queue.Empty:
            pass
        if not self._closing:
            self.root.after(50, self._drain_ui_queue)

    # ======================================================================= #
    # Camera events
    # ======================================================================= #
    def _on_camera_status(self, status: CameraStatus, message: str) -> None:
        self.cam_chip.set(status.value, detail=message)
        level = logging.WARNING if status in (CameraStatus.DISCONNECTED, CameraStatus.ERROR) else logging.INFO
        if status is not CameraStatus.CONNECTING:
            self.set_message(f"Camera {status.value.lower()}: {message}", level)
        self._update_buttons()

    def _step_test_image(self, step: int) -> None:
        src = self.camera.source
        if isinstance(src, ImageFileSource):
            ok = src.next_image() if step > 0 else src.previous_image()
            if not ok:
                self.set_message("Could not load test image", logging.ERROR)

    # ======================================================================= #
    # Inspection workflow
    # ======================================================================= #
    def start_inspection(self) -> None:
        if self._busy or self._pending is not None:
            return
        if not self.camera.is_streaming:
            messagebox.showwarning("Camera not ready", "No camera image is available. Check the camera connection "
                                                       "or the test-image path.", parent=self.root)
            return
        status = self.service.calibration_status(self._frame_size())
        if not status.is_valid:
            self.overall.set("NOT MEASURED", f"Calibration {status.state.value}")
            if messagebox.askyesno("Calibration required",
                                   f"Measurement blocked – calibration {status.state.value}.\n\n{status.message}"
                                   "\n\nOpen the calibration window now?", parent=self.root):
                self.open_calibration()
            return

        self._seq += 1
        seq = self._seq
        self._busy = True
        for panel in self.m_panels.values():
            panel.show_processing()
        self.overall.set("PROCESSING", "Acquiring fresh frame…")
        self._update_buttons()
        self.set_message(f"Inspection #{seq} started")
        timeout = float(self.config.settings["inspection"]["fresh_frame_timeout_s"])

        def work():
            frame = self.camera.capture_fresh(timeout)
            if frame is None:
                raise RuntimeError("No fresh camera frame within %.1f s" % timeout)
            return self.service.inspect(frame), frame.test_mode

        future = self._executor.submit(work)
        future.add_done_callback(lambda f: self._ui_queue.put(("inspection_done", seq, f)))

    def _on_inspection_done(self, seq: int, future) -> None:
        if seq != self._seq:
            log.info("Discarding stale inspection result #%d (current #%d)", seq, self._seq)
            return
        self._busy = False
        try:
            result, test_mode = future.result()
        except Exception as exc:
            log.exception("Inspection failed")
            for panel in self.m_panels.values():
                panel.show_not_measured()
            self.overall.set("ERROR", str(exc))
            self.set_message(f"Inspection failed: {exc}", logging.ERROR)
            self._update_buttons()
            return

        for key, panel in self.m_panels.items():
            panel.show_result(result.measurements[key])
        frame_time = datetime.fromtimestamp(result.frame_timestamp).strftime("%H:%M:%S") \
            if result.frame_timestamp else "-"
        info = f"Frame #{result.frame_id} @ {frame_time} · {result.processing_ms:.0f} ms"
        self.overall.set(result.overall.value, info + (" · TEST MODE" if test_mode else ""))
        if result.image is not None:
            overlay = render_inspection(result, self.config.measurement["references"], test_mode=test_mode)
            self.inspect_view.set_image(overlay)
            self.views.select(self.inspect_view)

        level = logging.INFO if result.overall is Status.OK else logging.WARNING
        msg = f"Inspection result {result.overall.value}"
        if result.errors:
            msg += " – " + result.errors[0]
        self.set_message(msg, level)

        if self.config.settings["inspection"]["require_operator_accept"]:
            self._set_pending((result, test_mode))
        else:
            self._store(result, test_mode, DECISION_AUTO)
        self._update_buttons()

    def decide(self, decision: str) -> None:
        if self._pending is None:
            return
        result, test_mode = self._pending
        self._set_pending(None)
        self._store(result, test_mode, decision)
        if decision == DECISION_REJECTED:
            self.overall.set(result.overall.value, "REJECTED by operator – recorded, not accepted")

    def _store(self, result: InspectionResult, test_mode: bool, decision: str) -> None:
        seq = self._seq

        def work():
            return self.service.record(result, decision, test_mode=test_mode)

        future = self._executor.submit(work)
        future.add_done_callback(lambda f: self._ui_queue.put(("stored", seq, decision, f)))

    def _on_stored(self, seq: int, decision: str, future) -> None:
        try:
            record_id = future.result()
        except Exception as exc:
            log.exception("Storing inspection failed")
            messagebox.showerror("Database error", f"The inspection could not be stored:\n{exc}", parent=self.root)
            self.set_message(f"Storing inspection failed: {exc}", logging.ERROR)
            return
        self.set_message(f"Inspection stored as record #{record_id} ({decision})")
        try:
            self.stats_label.configure(text=f"Records in database: {self.service.database.count()}")
        except Exception:
            pass

    def capture_image(self) -> None:
        frame = self.camera.latest()
        if frame is None:
            self.set_message("No camera frame to capture", logging.WARNING)
            return
        future = self._executor.submit(self.service.save_capture, frame)
        future.add_done_callback(lambda f: self._ui_queue.put(("captured", f)))

    def _on_captured(self, future) -> None:
        try:
            path = future.result()
            self.set_message(f"Image captured: {path}")
        except Exception as exc:
            self.set_message(f"Capture failed: {exc}", logging.ERROR)

    # ======================================================================= #
    # Dialogs
    # ======================================================================= #
    def _snapshot(self):
        frame = self.camera.latest()
        return None if frame is None else frame.image.copy()

    def _fresh_snapshot(self):
        frame = self.camera.capture_fresh(float(self.config.settings["inspection"]["fresh_frame_timeout_s"]))
        return None if frame is None else frame.image

    def open_configuration(self, tab: str) -> None:
        if not require_authorization(self.root, self.config):
            return
        ConfigurationWindow(self.root, self.config, get_snapshot=self._snapshot, on_saved=self._on_config_saved,
                            initial_tab=tab)

    def _on_config_saved(self, camera_changed: bool) -> None:
        self.service.reload_config()
        self._apply_specs()
        self._invalidate("configuration changed")
        if camera_changed:
            settings = self.config.settings["camera"]
            self.camera.reconnect_interval_s = settings["reconnect_interval_s"]
            self.camera.max_read_failures = settings["max_read_failures"]
            self._last_frame_id = None
            self.camera.restart(create_source(settings))
            self.set_message("Camera settings applied – camera restarted. Check calibration validity.",
                             logging.WARNING)
        else:
            self.set_message("Configuration saved and applied")

    def open_calibration(self) -> None:
        if not require_authorization(self.root, self.config):
            return
        CalibrationWindow(self.root, self.config, self.service.calibration, grab_frame=self._fresh_snapshot,
                          test_mode=isinstance(self.camera.source, ImageFileSource),
                          on_saved=lambda cal: (self._invalidate(f"new calibration v{cal.version}"),
                                                self.set_message(f"Calibration v{cal.version} activated")))

    def open_history(self) -> None:
        HistoryWindow(self.root, self.service.database, self.config.settings["storage"]["reports_dir"])

    # ======================================================================= #
    # Shutdown / errors
    # ======================================================================= #
    def _on_tk_exception(self, exc_type, exc, tb) -> None:
        log.error("Unhandled GUI exception", exc_info=(exc_type, exc, tb))
        messagebox.showerror("Unexpected error", f"{exc_type.__name__}: {exc}\n\nDetails are in the log file.",
                             parent=self.root)

    def close(self) -> None:
        if self._pending is not None and not messagebox.askyesno(
                "Unreviewed result", "The current result has not been accepted or rejected and will not be "
                                     "stored. Exit anyway?", parent=self.root):
            return
        self._closing = True
        log.info("Shutting down")
        self._executor.shutdown(wait=True, cancel_futures=True)   # finish pending DB writes
        self.camera.stop()
        self.root.destroy()
        gc.collect()                                   # finalise Tk objects on this (the Tk) thread
        if self._gc_was_enabled:
            gc.enable()
        log.info("Shutdown complete - camera released")
