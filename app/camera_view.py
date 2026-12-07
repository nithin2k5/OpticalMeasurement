"""Image display widget used for the live preview, inspection view and teaching.

:class:`ImageCanvas` shows a BGR NumPy image scaled to fit (keeping the aspect
ratio). It maps mouse events back to *image* pixel coordinates, and supports:

* ``mode="view"``   - display only
* ``mode="points"`` - click to pick points (calibration two-point method)
* ``mode="rect"``   - drag to draw a rectangle (ROI teaching)

Must only be used from the Tk main thread.
"""

from __future__ import annotations

import tkinter as tk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

from app import styles


class ImageCanvas(tk.Canvas):
    def __init__(self, master, placeholder: str = "NO SIGNAL", **kwargs):
        kwargs.setdefault("bg", styles.CANVAS_BG)
        kwargs.setdefault("highlightthickness", 1)
        kwargs.setdefault("highlightbackground", styles.BORDER)
        super().__init__(master, **kwargs)
        self.placeholder = placeholder
        self._image: np.ndarray | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._scale = 1.0
        self._offset = (0, 0)
        self._banner: tuple[str, str] | None = None
        self.mode = "view"
        self._points: list[tuple[float, float]] = []
        self._rects: dict[str, tuple[tuple[int, int, int, int], str]] = {}
        self._drag_start: tuple[float, float] | None = None
        self.on_point: Callable[[float, float], None] | None = None
        self.on_rect: Callable[[tuple[int, int, int, int]], None] | None = None
        self.on_motion: Callable[[float, float] | None, None] | None = None
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Motion>", self._on_move)
        self._redraw()

    # -- public API -------------------------------------------------------- #
    @property
    def image(self) -> np.ndarray | None:
        return self._image

    def set_image(self, image: np.ndarray | None) -> None:
        self._image = image
        self._redraw()

    def clear(self, placeholder: str | None = None) -> None:
        if placeholder is not None:
            self.placeholder = placeholder
        self._image = None
        self._redraw()

    def set_banner(self, text: str | None, color: str = styles.WARN) -> None:
        """Persistent text banner across the top (e.g. IMAGE TEST MODE)."""
        self._banner = (text, color) if text else None
        self._redraw()

    def set_mode(self, mode: str) -> None:
        if mode not in ("view", "points", "rect"):
            raise ValueError(mode)
        self.mode = mode
        self.configure(cursor="crosshair" if mode != "view" else "")

    def set_points(self, points: list[tuple[float, float]]) -> None:
        self._points = list(points)
        self._redraw()

    def set_rect(self, key: str, roi: tuple[int, int, int, int] | None, color: str = styles.ACCENT) -> None:
        if roi is None:
            self._rects.pop(key, None)
        else:
            self._rects[key] = (tuple(int(v) for v in roi), color)
        self._redraw()

    def clear_overlays(self) -> None:
        self._points.clear()
        self._rects.clear()
        self._redraw()

    # -- coordinate mapping ------------------------------------------------- #
    def to_image(self, cx: float, cy: float) -> tuple[float, float] | None:
        if self._image is None or self._scale <= 0:
            return None
        x = (cx - self._offset[0]) / self._scale
        y = (cy - self._offset[1]) / self._scale
        h, w = self._image.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            return x, y
        return None

    def to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return x * self._scale + self._offset[0], y * self._scale + self._offset[1]

    # -- rendering ----------------------------------------------------------- #
    def _redraw(self) -> None:
        self.delete("all")
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        if self._image is None:
            self.create_text(cw / 2, ch / 2, text=self.placeholder, fill=styles.MUTED,
                             font=(styles.FAMILY, 16, "bold"))
            self._photo = None
            self._draw_banner(cw)
            return
        h, w = self._image.shape[:2]
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(self._image, (nw, nh), interpolation=interp)
        if resized.ndim == 2:
            rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        self._scale, self._offset = scale, (ox, oy)
        self.create_image(ox, oy, anchor="nw", image=self._photo)

        for key, (roi, color) in self._rects.items():
            x, y, rw, rh = roi
            x0, y0 = self.to_canvas(x, y)
            x1, y1 = self.to_canvas(x + rw, y + rh)
            self.create_rectangle(x0, y0, x1, y1, outline=color, width=2, dash=(6, 3))
            self.create_text(x0 + 4, y0 + 4, text=key, anchor="nw", fill=color, font=styles.FONT_BOLD)
        for i, (px, py) in enumerate(self._points):
            cx, cy = self.to_canvas(px, py)
            self.create_line(cx - 10, cy, cx + 10, cy, fill=styles.WARN, width=2)
            self.create_line(cx, cy - 10, cx, cy + 10, fill=styles.WARN, width=2)
            self.create_text(cx + 8, cy - 8, text=f"P{i + 1}", anchor="sw", fill=styles.WARN,
                             font=styles.FONT_BOLD)
        if len(self._points) == 2:
            a, b = (self.to_canvas(*p) for p in self._points)
            self.create_line(*a, *b, fill=styles.WARN, dash=(4, 2))
        self._draw_banner(cw)

    def _draw_banner(self, cw: int) -> None:
        if not self._banner:
            return
        text, color = self._banner
        self.create_rectangle(0, 0, cw, 26, fill="#000000", outline="", stipple="gray50")
        self.create_text(cw / 2, 13, text=text, fill=color, font=styles.FONT_BOLD)

    # -- mouse handling ------------------------------------------------------- #
    def _on_press(self, event) -> None:
        pos = self.to_image(event.x, event.y)
        if pos is None:
            return
        if self.mode == "points" and self.on_point:
            self.on_point(*pos)
        elif self.mode == "rect":
            self._drag_start = pos

    def _on_drag(self, event) -> None:
        if self.mode != "rect" or self._drag_start is None:
            return
        self.delete("drag")
        x0, y0 = self.to_canvas(*self._drag_start)
        self.create_rectangle(x0, y0, event.x, event.y, outline=styles.WARN, width=2, tags="drag")

    def _on_release(self, event) -> None:
        if self.mode != "rect" or self._drag_start is None or self._image is None:
            return
        h, w = self._image.shape[:2]
        ex = min(max((event.x - self._offset[0]) / self._scale, 0), w - 1)
        ey = min(max((event.y - self._offset[1]) / self._scale, 0), h - 1)
        sx, sy = self._drag_start
        self._drag_start = None
        self.delete("drag")
        x0, y0 = int(round(min(sx, ex))), int(round(min(sy, ey)))
        x1, y1 = int(round(max(sx, ex))), int(round(max(sy, ey)))
        if x1 - x0 >= 8 and y1 - y0 >= 8 and self.on_rect:
            self.on_rect((x0, y0, x1 - x0, y1 - y0))

    def _on_move(self, event) -> None:
        if self.on_motion:
            self.on_motion(self.to_image(event.x, event.y))
