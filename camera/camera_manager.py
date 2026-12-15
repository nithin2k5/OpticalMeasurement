"""Threaded camera acquisition with automatic reconnection.

A background thread keeps reading frames so the latest frame is always
available without blocking the GUI. Read failures mark the camera as
disconnected, release it and retry periodically until ``stop()``.
"""
from __future__ import annotations

import logging
import platform
import threading
import time
from enum import Enum
from typing import Callable

import cv2
import numpy as np

from core.config import CameraSettings

log = logging.getLogger(__name__)

BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "avfoundation": cv2.CAP_AVFOUNDATION,
    "v4l2": cv2.CAP_V4L2,
    "any": cv2.CAP_ANY,
}


def default_backend() -> int:
    system = platform.system()
    if system == "Windows":
        return cv2.CAP_DSHOW  # opens quickly and exposes exposure/brightness controls
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def resolve_backend(name: str) -> int:
    return default_backend() if name == "auto" else BACKENDS.get(name, cv2.CAP_ANY)


class CameraState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    ERROR = "ERROR"


class CameraManager:
    MAX_READ_FAILURES = 10
    RETRY_DELAY_S = 2.0

    def __init__(self, settings: CameraSettings, on_state: Callable[[CameraState, str], None] | None = None):
        self.settings = settings
        self._on_state = on_state
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._frame_time = 0.0
        self.state = CameraState.DISCONNECTED
        self.message = ""
        self.actual_size: tuple[int, int] | None = None

    # ------------------------------------------------------------ control
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self._thread = None
        self._release()
        self._set_state(CameraState.DISCONNECTED, "Camera stopped.")

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def latest(self) -> tuple[np.ndarray | None, int, float]:
        """(copy of the latest frame, frame counter, capture time)."""
        with self._lock:
            if self._frame is None:
                return None, self._frame_id, self._frame_time
            return self._frame.copy(), self._frame_id, self._frame_time

    # ------------------------------------------------------------ internals
    def _set_state(self, state: CameraState, message: str) -> None:
        changed = state != self.state or message != self.message
        self.state, self.message = state, message
        if changed:
            log.info("Camera %s: %s", state.value, message)
            if self._on_state:
                try:
                    self._on_state(state, message)
                except Exception:  # GUI callback must never kill the camera thread
                    log.exception("camera state callback failed")

    def _open(self) -> bool:
        s = self.settings
        self._set_state(CameraState.CONNECTING, f"Connecting to camera {s.index}...")
        cap = cv2.VideoCapture(s.index, resolve_backend(s.backend))
        if not cap.isOpened():
            cap.release()
            self._set_state(CameraState.ERROR, f"Camera {s.index} could not be opened. "
                                               "Check the cable, the camera index and that no other program uses it.")
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.height)
        cap.set(cv2.CAP_PROP_FPS, s.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Exposure semantics differ per driver; these are the common conventions
        # (DirectShow/V4L2: 0.75 = auto, 0.25 = manual). Unsupported calls are ignored.
        if s.auto_exposure:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        else:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            if s.exposure is not None:
                cap.set(cv2.CAP_PROP_EXPOSURE, float(s.exposure))
        if s.brightness is not None:
            cap.set(cv2.CAP_PROP_BRIGHTNESS, float(s.brightness))
        if s.contrast is not None:
            cap.set(cv2.CAP_PROP_CONTRAST, float(s.contrast))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            self._set_state(CameraState.ERROR, f"Camera {s.index} opened but delivers no images.")
            return False
        self._cap = cap
        h, w = frame.shape[:2]
        self.actual_size = (w, h)
        note = "" if (w, h) == (s.width, s.height) else f" (requested {s.width}x{s.height})"
        self._set_state(CameraState.CONNECTED, f"Camera {s.index} connected, {w}x{h}{note}.")
        self._store(frame)
        return True

    def _release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None

    def _store(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self._frame_id += 1
            self._frame_time = time.time()

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            if self._cap is None:
                if not self._open():
                    self._stop.wait(self.RETRY_DELAY_S)
                    continue
                failures = 0
            ok, frame = self._cap.read()
            if ok and frame is not None:
                failures = 0
                self._store(frame)
                continue
            failures += 1
            if failures >= self.MAX_READ_FAILURES:
                self._release()
                with self._lock:
                    self._frame = None
                self._set_state(CameraState.ERROR, "Camera disconnected. Reconnecting...")
                self._stop.wait(self.RETRY_DELAY_S)
            else:
                time.sleep(0.02)
        self._release()


def list_cameras(max_index: int = 6, backend: str = "auto") -> list[int]:
    """Indices of cameras that open and deliver a frame."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, resolve_backend(backend))
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append(i)
        finally:
            cap.release()
    return found
