"""Camera integration: frame sources and a threaded acquisition manager.

* :class:`OpenCVCamera` - an industrial/USB camera through ``cv2.VideoCapture``.
* :class:`ImageFileSource` - **IMAGE TEST MODE**: replays still images from a
  file or folder when no camera is available. Its frames are always marked
  as test frames.
* :class:`CameraManager` - owns a source, grabs frames on a background thread,
  detects disconnection (too many consecutive read failures), reconnects
  automatically and gives thread-safe access to the latest frame.

Status-change callbacks run on the acquisition thread. GUI code must hand
them over to the Tk main loop (see ``app/dashboard.py``).
"""

from __future__ import annotations

import abc
import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core import paths

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BACKENDS = {
    "auto": cv2.CAP_ANY,
    "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
    "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
    "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
    "gstreamer": getattr(cv2, "CAP_GSTREAMER", cv2.CAP_ANY),
}


class CameraStatus(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    TEST_MODE = "IMAGE TEST MODE"
    ERROR = "ERROR"


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    frame_id: int
    timestamp: float              # time.time() when the frame was acquired
    source_label: str
    test_mode: bool

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]


# --------------------------------------------------------------------------- #
# Frame sources
# --------------------------------------------------------------------------- #
class FrameSource(abc.ABC):
    """Abstract frame source."""

    test_mode: bool = False

    @abc.abstractmethod
    def open(self) -> bool: ...

    @abc.abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]: ...

    @abc.abstractmethod
    def close(self) -> None: ...

    @property
    @abc.abstractmethod
    def is_open(self) -> bool: ...

    @property
    def label(self) -> str:
        return self.__class__.__name__

    def frame_interval(self) -> float:
        """Minimum seconds between reads (sources that do not block on read)."""
        return 0.0


class OpenCVCamera(FrameSource):
    """Camera via cv2.VideoCapture with resolution/FPS/exposure configuration."""

    def __init__(self, device_index: int = 0, width: int = 1920, height: int = 1080, fps: float = 30,
                 backend: str = "auto", exposure: float | None = None, autofocus: bool = False):
        self.device_index = device_index
        self.width, self.height, self.fps = width, height, fps
        self.backend = backend
        self.exposure = exposure
        self.autofocus = autofocus
        self._cap: cv2.VideoCapture | None = None

    @property
    def label(self) -> str:
        return f"Camera #{self.device_index} ({self.backend})"

    def open(self) -> bool:
        self.close()
        cap = cv2.VideoCapture(self.device_index, BACKENDS.get(self.backend, cv2.CAP_ANY))
        if not cap.isOpened():
            cap.release()
            log.warning("Unable to open camera #%d", self.device_index)
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # minimise latency / stale frames
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if self.autofocus else 0)
        if self.exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # manual mode on most UVC drivers
            cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
        actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if actual != (self.width, self.height):
            log.warning("Camera delivers %dx%d instead of requested %dx%d", *actual, self.width, self.height)
        self._cap = cap
        log.info("Camera #%d opened at %dx%d", self.device_index, *actual)
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        return (ok and frame is not None and frame.size > 0), frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            log.info("Camera #%d released", self.device_index)

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()


class ImageFileSource(FrameSource):
    """IMAGE TEST MODE source: serves still images from a file or a folder.

    In a folder, the operator steps through images with :meth:`next_image` /
    :meth:`previous_image`. The current image is served repeatedly, like a
    live feed of a stationary part.
    """

    test_mode = True

    def __init__(self, path: str | Path, fps: float = 10.0):
        self.path = paths.resolve(path)
        self.fps = fps
        self._files: list[Path] = []
        self._index = 0
        self._image: np.ndarray | None = None
        self._open = False
        self._lock = threading.Lock()

    @property
    def label(self) -> str:
        name = self.current_file.name if self.current_file else str(self.path)
        return f"IMAGE TEST MODE: {name}"

    @property
    def current_file(self) -> Path | None:
        return self._files[self._index] if self._files else None

    @property
    def files(self) -> list[Path]:
        return list(self._files)

    def open(self) -> bool:
        if self.path.is_file():
            self._files = [self.path]
        elif self.path.is_dir():
            self._files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            self._files = []
        if not self._files:
            log.warning("Image test mode: no images found at %s", self.path)
            self._open = False
            return False
        self._index = min(self._index, len(self._files) - 1)
        self._open = self._load_current()
        return self._open

    def _load_current(self) -> bool:
        file = self.current_file
        image = cv2.imread(str(file), cv2.IMREAD_COLOR) if file else None
        if image is None:
            log.error("Image test mode: cannot read %s", file)
            with self._lock:
                self._image = None
            return False
        with self._lock:
            self._image = image
        log.info("Image test mode: serving %s", file.name)
        return True

    def select(self, index: int) -> bool:
        if not self._files:
            return False
        self._index = index % len(self._files)
        return self._load_current()

    def next_image(self) -> bool:
        return self.select(self._index + 1)

    def previous_image(self) -> bool:
        return self.select(self._index - 1)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if not self._open or self._image is None:
                return False, None
            return True, self._image.copy()

    def close(self) -> None:
        self._open = False
        with self._lock:
            self._image = None

    @property
    def is_open(self) -> bool:
        return self._open

    def frame_interval(self) -> float:
        return 1.0 / max(self.fps, 0.1)


def create_source(camera_settings: dict[str, Any]) -> FrameSource:
    """Build the frame source described by the ``camera`` settings section."""
    if camera_settings.get("source_type") == "image":
        return ImageFileSource(camera_settings.get("sample_image_path", "storage/samples"))
    return OpenCVCamera(device_index=int(camera_settings.get("device_index", 0)),
                        width=int(camera_settings.get("width", 1920)),
                        height=int(camera_settings.get("height", 1080)),
                        fps=float(camera_settings.get("fps", 30)),
                        backend=str(camera_settings.get("backend", "auto")),
                        exposure=camera_settings.get("exposure"),
                        autofocus=bool(camera_settings.get("autofocus", False)))


# --------------------------------------------------------------------------- #
# Acquisition manager
# --------------------------------------------------------------------------- #
class CameraManager:
    """Background acquisition with disconnection handling and fresh-frame capture."""

    def __init__(self, source: FrameSource, *, reconnect_interval_s: float = 2.0, max_read_failures: int = 10,
                 on_status: Callable[[CameraStatus, str], None] | None = None):
        self.source = source
        self.reconnect_interval_s = reconnect_interval_s
        self.max_read_failures = max_read_failures
        self._on_status = on_status
        self._status = CameraStatus.DISCONNECTED
        self._status_message = ""
        self._latest: Frame | None = None
        self._frame_counter = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- status ------------------------------------------------------------ #
    @property
    def status(self) -> CameraStatus:
        return self._status

    @property
    def status_message(self) -> str:
        return self._status_message

    @property
    def is_streaming(self) -> bool:
        return self._status in (CameraStatus.CONNECTED, CameraStatus.TEST_MODE)

    def _set_status(self, status: CameraStatus, message: str = "") -> None:
        if status is self._status and message == self._status_message:
            return
        self._status, self._status_message = status, message
        log.info("Camera status: %s %s", status.value, message)
        if self._on_status:
            try:
                self._on_status(status, message)
            except Exception:  # never let a GUI callback kill acquisition
                log.exception("Camera status callback failed")

    # -- lifecycle ----------------------------------------------------------- #
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="CameraAcquire", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Stop acquisition and release the camera (safe to call repeatedly)."""
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout)
        self._thread = None
        try:
            self.source.close()
        finally:
            with self._cond:
                self._latest = None
            self._set_status(CameraStatus.DISCONNECTED, "stopped")

    def _connect(self) -> bool:
        self._set_status(CameraStatus.CONNECTING, self.source.label)
        try:
            ok = self.source.open()
        except Exception as exc:  # driver errors surface as exceptions on some backends
            log.exception("Opening frame source failed")
            self._set_status(CameraStatus.ERROR, str(exc))
            return False
        if ok:
            self._set_status(CameraStatus.TEST_MODE if self.source.test_mode else CameraStatus.CONNECTED,
                             self.source.label)
        else:
            self._set_status(CameraStatus.DISCONNECTED, f"{self.source.label} unavailable")
        return ok

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            if not self.source.is_open:
                if not self._connect():
                    self._stop.wait(self.reconnect_interval_s)
                    continue
                failures = 0
            t0 = time.perf_counter()
            try:
                ok, image = self.source.read()
            except Exception:
                log.exception("Frame read raised")
                ok, image = False, None
            if ok and image is not None:
                failures = 0
                with self._cond:
                    self._frame_counter += 1
                    self._latest = Frame(image=image, frame_id=self._frame_counter, timestamp=time.time(),
                                         source_label=self.source.label, test_mode=self.source.test_mode)
                    self._cond.notify_all()
            else:
                failures += 1
                if failures >= self.max_read_failures:
                    log.error("Camera lost after %d consecutive read failures", failures)
                    try:
                        self.source.close()
                    finally:
                        with self._cond:
                            self._latest = None       # never serve a stale frame as live
                        self._set_status(CameraStatus.DISCONNECTED, "connection lost - reconnecting")
                    self._stop.wait(self.reconnect_interval_s)
                    continue
                self._stop.wait(0.02)
            interval = self.source.frame_interval()
            remaining = interval - (time.perf_counter() - t0)
            if remaining > 0:
                self._stop.wait(remaining)

    # -- frame access -------------------------------------------------------- #
    def latest(self) -> Frame | None:
        """Most recent frame (or None). The image array must be treated as read-only."""
        with self._cond:
            return self._latest

    def capture_fresh(self, timeout: float = 3.0) -> Frame | None:
        """Wait for a frame acquired *after* this call, so the result is never stale."""
        deadline = time.time() + timeout
        with self._cond:
            last_id = self._latest.frame_id if self._latest else 0
            while not self._stop.is_set():
                if self._latest is not None and self._latest.frame_id > last_id:
                    frame = self._latest
                    return Frame(frame.image.copy(), frame.frame_id, frame.timestamp,
                                 frame.source_label, frame.test_mode)
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
        return None

    def restart(self, source: FrameSource | None = None) -> None:
        """Stop, optionally swap the source, and start again."""
        self.stop()
        if source is not None:
            self.source = source
        self.start()
