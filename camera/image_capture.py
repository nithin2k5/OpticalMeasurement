"""Inspection triggering for live video, and saving inspection images.

Only triggered frames are inspected and stored, never every video frame:

* ``manual``   - the operator presses Capture (or the space bar).
* ``interval`` - one inspection every N seconds while inspection runs.
* ``motion``   - one inspection per part: the scene must move (part
                 exchanged) and then stay still for ``stable_frames`` frames.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core.annotator import annotate
from core.image_processor import save_image
from core.measurement_engine import InspectionResult


class InspectionTrigger:
    def __init__(self, mode: str = "manual", interval_s: float = 3.0, motion_threshold: float = 8.0,
                 stable_frames: int = 8):
        self.mode = mode
        self.interval_s = interval_s
        self.motion_threshold = motion_threshold
        self.stable_frames = stable_frames
        self.reset()

    def reset(self) -> None:
        self._manual = False
        self._last_fire = 0.0
        self._prev: np.ndarray | None = None
        self._still = 0
        self._armed = True  # the part present at start gets inspected once
        self.last_motion = 0.0

    def request(self) -> None:
        """Manual trigger (works in every mode)."""
        self._manual = True

    def update(self, frame: np.ndarray | None, now: float | None = None) -> bool:
        """Feed a new frame; returns True when an inspection should run now."""
        now = time.monotonic() if now is None else now
        if self._manual:
            self._manual = False
            self._last_fire = now
            self._armed = False
            return True
        if frame is None:
            return False
        if self.mode == "interval":
            if now - self._last_fire >= self.interval_s:
                self._last_fire = now
                return True
            return False
        if self.mode == "motion":
            return self._motion(frame)
        return False

    def _motion(self, frame: np.ndarray) -> bool:
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (160, max(1, int(160 * g.shape[0] / g.shape[1]))), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)
        if self._prev is None:
            self._prev = small
            return False
        diff = float(np.mean(np.abs(small - self._prev)))
        self._prev = small
        self.last_motion = diff
        if diff > self.motion_threshold:
            self._still = 0
            self._armed = True  # something moved: next still scene is a new part
            return False
        self._still += 1
        if self._armed and self._still >= self.stable_frames:
            self._armed = False
            return True
        return False


def inspection_image_paths(images_dir: Path, when: datetime, record_hint: str = "") -> tuple[Path, Path]:
    day = images_dir / when.strftime("%Y%m%d")
    stem = when.strftime("%H%M%S_%f")[:-3] + (f"_{record_hint}" if record_hint else "")
    return day / f"{stem}_original.png", day / f"{stem}_annotated.png"


def save_inspection_images(images_dir: Path, original: np.ndarray, result: InspectionResult) -> tuple[str, str]:
    """Store the acquired image and the annotated result. Returns both paths."""
    orig_path, ann_path = inspection_image_paths(images_dir, result.timestamp)
    save_image(orig_path, original)
    save_image(ann_path, annotate(result))
    return str(orig_path), str(ann_path)
