"""Zoomable image canvas with overlays, and the image-acquisition controls."""
from __future__ import annotations

import math
import platform
import tkinter as tk
from typing import Callable

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from ui.theme import COLORS, FONT


class ImageCanvas(ctk.CTkFrame):
    """Displays a BGR image with zoom (wheel), pan (right/middle drag) and fit
    (double-click). Overlays are given in image coordinates. Interaction modes:

    * point editing - ``edit_points(names)``: click places the next missing
      point, drag moves an existing one; ``on_points_changed(points)`` fires.
    * ROI drawing   - ``draw_roi(callback)``: drag a rectangle.
    """

    MIN_SCALE, MAX_SCALE = 0.02, 40.0

    def __init__(self, master, **kw):
        super().__init__(master, fg_color=COLORS["canvas"], corner_radius=6, **kw)
        self.canvas = tk.Canvas(self, bg=COLORS["canvas"], highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=2, pady=2)
        self._img: np.ndarray | None = None
        self._photo = None
        self._scale = 1.0
        self._ox = self._oy = 0.0
        self._fit = True
        self._placeholder = "No image"
        self.points: dict[str, tuple[float, float]] = {}
        self.point_colors: dict[str, str] = {}
        self.lines: list[tuple[tuple[float, float], tuple[float, float], str, int]] = []
        self.marks: list[tuple[float, float, str]] = []
        self.rect: tuple[float, float, float, float] | None = None
        self._edit_names: list[str] = []
        self.on_points_changed: Callable[[dict], None] | None = None
        self._roi_cb: Callable | None = None
        self._drag_point: str | None = None
        self._roi_start = None
        self._pan_start = None
        self.cursor_cb: Callable[[float, float], None] | None = None

        c = self.canvas
        c.bind("<Configure>", lambda e: self.render())
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._drag)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Double-Button-1>", lambda e: self.fit() if not self._edit_names and not self._roi_cb else None)
        for b in ("2", "3"):
            c.bind(f"<ButtonPress-{b}>", self._pan_press)
            c.bind(f"<B{b}-Motion>", self._pan_move)
        if platform.system() == "Linux":
            c.bind("<Button-4>", lambda e: self.zoom(1.2, e.x, e.y))
            c.bind("<Button-5>", lambda e: self.zoom(1 / 1.2, e.x, e.y))
        else:
            c.bind("<MouseWheel>", self._wheel)
        c.bind("<Motion>", self._motion)

    # ------------------------------------------------------------ image
    @property
    def image(self) -> np.ndarray | None:
        return self._img

    def set_image(self, img: np.ndarray | None, placeholder: str = "No image") -> None:
        same_size = (self._img is not None and img is not None and self._img.shape[:2] == img.shape[:2])
        self._img = img
        self._placeholder = placeholder
        if not same_size:
            self._fit = True
        self.render()

    def clear_overlays(self) -> None:
        self.points, self.point_colors, self.lines, self.marks, self.rect = {}, {}, [], [], None
        self.render()

    def fit(self) -> None:
        self._fit = True
        self.render()

    def zoom(self, factor: float, cx: float | None = None, cy: float | None = None) -> None:
        if self._img is None:
            return
        if cx is None:
            cx, cy = self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2
        new = float(np.clip(self._scale * factor, self.MIN_SCALE, self.MAX_SCALE))
        f = new / self._scale
        self._ox = cx - (cx - self._ox) * f
        self._oy = cy - (cy - self._oy) * f
        self._scale = new
        self._fit = False
        self.render()

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        return (x - self._ox) / self._scale, (y - self._oy) / self._scale

    def to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return x * self._scale + self._ox, y * self._scale + self._oy

    def render(self) -> None:
        c = self.canvas
        c.delete("all")
        cw, ch = max(1, c.winfo_width()), max(1, c.winfo_height())
        if self._img is None:
            c.create_text(cw / 2, ch / 2, text=self._placeholder, fill=COLORS["muted"], font=FONT["body"])
            return
        h, w = self._img.shape[:2]
        if self._fit:
            self._scale = min(cw / w, ch / h)
            self._ox = (cw - w * self._scale) / 2
            self._oy = (ch - h * self._scale) / 2
        s = self._scale
        x0 = max(0, int(math.floor(-self._ox / s)))
        y0 = max(0, int(math.floor(-self._oy / s)))
        x1 = min(w, int(math.ceil((cw - self._ox) / s)) + 1)
        y1 = min(h, int(math.ceil((ch - self._oy) / s)) + 1)
        if x1 > x0 and y1 > y0:
            crop = self._img[y0:y1, x0:x1]
            dw, dh = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
            interp = cv2.INTER_AREA if s < 1 else (cv2.INTER_NEAREST if s >= 4 else cv2.INTER_LINEAR)
            view = cv2.resize(crop, (dw, dh), interpolation=interp)
            if view.ndim == 2:
                view = cv2.cvtColor(view, cv2.COLOR_GRAY2RGB)
            else:
                view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            self._photo = ImageTk.PhotoImage(Image.fromarray(view))
            c.create_image(self._ox + x0 * s, self._oy + y0 * s, anchor="nw", image=self._photo)
        self._draw_overlays()

    def _draw_overlays(self) -> None:
        c = self.canvas
        if self.rect:
            ax, ay = self.to_canvas(self.rect[0], self.rect[1])
            bx, by = self.to_canvas(self.rect[2], self.rect[3])
            c.create_rectangle(ax, ay, bx, by, outline=COLORS["roi"], width=2, dash=(6, 4))
        for p, q, col, width in self.lines:
            a, b = self.to_canvas(*p), self.to_canvas(*q)
            c.create_line(*a, *b, fill=col, width=width)
        for x, y, col in self.marks:
            cx, cy = self.to_canvas(x, y)
            c.create_line(cx, cy - 6, cx, cy + 6, fill=col, width=2)
        for name, (x, y) in self.points.items():
            cx, cy = self.to_canvas(x, y)
            col = self.point_colors.get(name, COLORS["marker"])
            c.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, outline=col, width=2)
            c.create_line(cx - 10, cy, cx + 10, cy, fill=col)
            c.create_line(cx, cy - 10, cx, cy + 10, fill=col)
            c.create_text(cx + 9, cy - 12, text=name, fill=col, anchor="w", font=FONT["small_bold"])

    # ------------------------------------------------------------ modes
    def edit_points(self, names: list[str], initial: dict | None = None,
                    on_change: Callable[[dict], None] | None = None) -> None:
        self._roi_cb = None
        self._edit_names = list(names)
        self.points = {k: tuple(v) for k, v in (initial or {}).items() if k in names}
        self.on_points_changed = on_change
        self.render()

    def stop_editing(self) -> None:
        self._edit_names = []
        self.on_points_changed = None
        self._drag_point = None

    @property
    def missing_points(self) -> list[str]:
        return [n for n in self._edit_names if n not in self.points]

    def draw_roi(self, callback: Callable[[tuple[float, float, float, float]], None]) -> None:
        self.stop_editing()
        self._roi_cb = callback
        self.canvas.configure(cursor="tcross")

    def cancel_roi(self) -> None:
        self._roi_cb = None
        self._roi_start = None
        self.canvas.configure(cursor="crosshair")

    # ------------------------------------------------------------ events
    def _wheel(self, e) -> None:
        delta = e.delta if platform.system() == "Darwin" else e.delta / 120
        if delta:
            self.zoom(1.2 ** float(np.sign(delta)), e.x, e.y)

    def _pan_press(self, e) -> None:
        self._pan_start = (e.x, e.y, self._ox, self._oy)

    def _pan_move(self, e) -> None:
        if self._pan_start and self._img is not None:
            sx, sy, ox, oy = self._pan_start
            self._ox, self._oy = ox + e.x - sx, oy + e.y - sy
            self._fit = False
            self.render()

    def _motion(self, e) -> None:
        if self.cursor_cb and self._img is not None:
            self.cursor_cb(*self.to_image(e.x, e.y))

    def _inside(self, x: float, y: float) -> bool:
        h, w = self._img.shape[:2]
        return 0 <= x < w and 0 <= y < h

    def _press(self, e) -> None:
        if self._img is None:
            return
        ix, iy = self.to_image(e.x, e.y)
        if self._roi_cb:
            self._roi_start = (ix, iy)
            return
        if not self._edit_names:
            return
        best, best_d = None, 12.0
        for name, (x, y) in self.points.items():
            cx, cy = self.to_canvas(x, y)
            d = math.hypot(cx - e.x, cy - e.y)
            if d < best_d:
                best, best_d = name, d
        if best:
            self._drag_point = best
        elif self.missing_points and self._inside(ix, iy):
            name = self.missing_points[0]
            self.points[name] = (ix, iy)
            self._drag_point = name
            self.render()
            self._changed()

    def _drag(self, e) -> None:
        if self._img is None:
            return
        ix, iy = self.to_image(e.x, e.y)
        h, w = self._img.shape[:2]
        if self._roi_cb and self._roi_start:
            x0, y0 = self._roi_start
            self.rect = (min(x0, ix), min(y0, iy), max(x0, ix), max(y0, iy))
            self.render()
        elif self._drag_point:
            self.points[self._drag_point] = (float(np.clip(ix, 0, w - 1)), float(np.clip(iy, 0, h - 1)))
            self.render()

    def _release(self, e) -> None:
        if self._roi_cb and self._roi_start and self.rect:
            h, w = self._img.shape[:2]
            x0, y0, x1, y1 = self.rect
            rect = (max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1))
            cb = self._roi_cb
            self.cancel_roi()
            if rect[2] - rect[0] > 10 and rect[3] - rect[1] > 5:
                cb(rect)
            return
        if self._drag_point:
            self._drag_point = None
            self._changed()

    def _changed(self) -> None:
        if self.on_points_changed:
            self.on_points_changed(dict(self.points))


class AcquisitionPanel(ctk.CTkFrame):
    """Mode switch and buttons for live camera / image upload."""

    def __init__(self, master, callbacks: dict[str, Callable], **kw):
        super().__init__(master, fg_color=COLORS["panel"], corner_radius=8, **kw)
        cb = callbacks
        self.mode = ctk.CTkSegmentedButton(self, values=["Live Camera", "Image Upload"], command=cb["mode"])
        self.mode.set("Image Upload")
        self.mode.grid(row=0, column=0, padx=10, pady=8, sticky="w")

        self.live = ctk.CTkFrame(self, fg_color="transparent")
        self.btn_connect = ctk.CTkButton(self.live, text="Connect", width=110, command=cb["connect"])
        self.btn_inspect = ctk.CTkButton(self.live, text="Start Inspection", width=140, command=cb["toggle_inspection"],
                                         state="disabled")
        self.btn_capture = ctk.CTkButton(self.live, text="Capture & Inspect", width=150, command=cb["capture"],
                                         state="disabled")
        self.trigger_label = ctk.CTkLabel(self.live, text="", text_color=COLORS["muted"], font=FONT["small"])
        for i, w in enumerate((self.btn_connect, self.btn_inspect, self.btn_capture, self.trigger_label)):
            w.grid(row=0, column=i, padx=4)

        self.upload = ctk.CTkFrame(self, fg_color="transparent")
        self.btn_browse = ctk.CTkButton(self.upload, text="Browse Image...", width=140, command=cb["browse"])
        self.btn_process = ctk.CTkButton(self.upload, text="Process Image", width=130, command=cb["process"],
                                         state="disabled")
        self.file_label = ctk.CTkLabel(self.upload, text="No image selected", text_color=COLORS["muted"],
                                       font=FONT["small"])
        for i, w in enumerate((self.btn_browse, self.btn_process, self.file_label)):
            w.grid(row=0, column=i, padx=4)

        self.view = ctk.CTkSegmentedButton(self, values=["Original", "Annotated"], command=cb["view"])
        self.view.set("Original")
        tools = ctk.CTkFrame(self, fg_color="transparent")
        self.btn_fit = ctk.CTkButton(tools, text="Fit", width=50, command=cb["fit"])
        self.btn_zoom_in = ctk.CTkButton(tools, text="+", width=34, command=lambda: cb["zoom"](1.25))
        self.btn_zoom_out = ctk.CTkButton(tools, text="-", width=34, command=lambda: cb["zoom"](0.8))
        self.btn_roi = ctk.CTkButton(tools, text="Set ROI", width=80, command=cb["roi"],
                                     fg_color=COLORS["secondary"])
        for i, w in enumerate((self.btn_zoom_out, self.btn_fit, self.btn_zoom_in, self.btn_roi)):
            w.grid(row=0, column=i, padx=3)
        self.view.grid(row=0, column=2, padx=10, sticky="e")
        tools.grid(row=0, column=3, padx=(0, 10), sticky="e")
        self.grid_columnconfigure(1, weight=1)
        self.show_mode("Image Upload")

    def show_mode(self, mode: str) -> None:
        self.live.grid_forget()
        self.upload.grid_forget()
        (self.live if mode == "Live Camera" else self.upload).grid(row=0, column=1, sticky="w")
        self.view.configure(values=["Live", "Annotated"] if mode == "Live Camera" else ["Original", "Annotated"])
        self.view.set("Live" if mode == "Live Camera" else "Original")
