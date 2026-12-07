"""Tests: camera connection, disconnection, reconnection, fresh frames, test-mode source."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from vision.camera import CameraManager, CameraStatus, FrameSource, ImageFileSource, create_source, OpenCVCamera


class FakeCamera(FrameSource):
    """Controllable fake: can refuse to open, and can 'unplug' mid-stream."""

    def __init__(self, can_open=True):
        self.can_open = can_open
        self.unplugged = False
        self._open = False
        self.open_calls = 0
        self.close_calls = 0
        self._n = 0

    def open(self):
        self.open_calls += 1
        self._open = self.can_open and not self.unplugged
        return self._open

    def read(self):
        if not self._open or self.unplugged:
            return False, None
        self._n += 1
        return True, np.full((48, 64, 3), self._n % 255, np.uint8)

    def close(self):
        self.close_calls += 1
        self._open = False

    @property
    def is_open(self):
        return self._open

    def frame_interval(self):
        return 0.005


def wait_for(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def statuses():
    seen: list[CameraStatus] = []
    lock = threading.Lock()

    def cb(status, _msg):
        with lock:
            seen.append(status)
    cb.seen = seen
    return cb


def test_connect_and_stream(statuses):
    cam = FakeCamera()
    mgr = CameraManager(cam, reconnect_interval_s=0.05, max_read_failures=3, on_status=statuses)
    mgr.start()
    try:
        assert wait_for(lambda: mgr.status is CameraStatus.CONNECTED)
        frame = mgr.capture_fresh(timeout=1.0)
        assert frame is not None and frame.size == (64, 48) and not frame.test_mode
        newer = mgr.capture_fresh(timeout=1.0)
        assert newer.frame_id > frame.frame_id          # never the same (stale) frame twice
    finally:
        mgr.stop()
    assert CameraStatus.CONNECTING in statuses.seen and CameraStatus.CONNECTED in statuses.seen


def test_disconnection_and_reconnect():
    cam = FakeCamera()
    mgr = CameraManager(cam, reconnect_interval_s=0.05, max_read_failures=3)
    mgr.start()
    try:
        assert wait_for(lambda: mgr.status is CameraStatus.CONNECTED)
        cam.unplugged = True
        assert wait_for(lambda: mgr.status is CameraStatus.DISCONNECTED)
        assert mgr.latest() is None                     # stale frame dropped on disconnect
        assert mgr.capture_fresh(timeout=0.2) is None
        cam.unplugged = False
        assert wait_for(lambda: mgr.status is CameraStatus.CONNECTED)
        assert mgr.capture_fresh(timeout=1.0) is not None
        assert cam.open_calls >= 2
    finally:
        mgr.stop()


def test_unavailable_camera_retries():
    cam = FakeCamera(can_open=False)
    mgr = CameraManager(cam, reconnect_interval_s=0.02, max_read_failures=3)
    mgr.start()
    try:
        assert wait_for(lambda: cam.open_calls >= 3)
        assert mgr.status is CameraStatus.DISCONNECTED
        assert mgr.latest() is None
    finally:
        mgr.stop()


def test_stop_releases_camera():
    cam = FakeCamera()
    mgr = CameraManager(cam, reconnect_interval_s=0.05)
    mgr.start()
    assert wait_for(lambda: mgr.is_streaming)
    mgr.stop()
    assert cam.close_calls >= 1 and not cam.is_open
    assert mgr.status is CameraStatus.DISCONNECTED
    mgr.stop()                                          # idempotent


def test_image_file_source(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"img_{i}.png"), np.full((40, 60, 3), i * 50, np.uint8))
    (tmp_path / "notes.txt").write_text("ignored")
    src = ImageFileSource(tmp_path)
    assert src.open() and src.test_mode
    assert len(src.files) == 3
    ok, img = src.read()
    assert ok and img[0, 0, 0] == 0
    src.next_image()
    assert src.read()[1][0, 0, 0] == 50
    src.previous_image()
    src.previous_image()                                # wraps around
    assert src.read()[1][0, 0, 0] == 100
    assert "IMAGE TEST MODE" in src.label


def test_image_source_reports_test_mode(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((40, 60, 3), np.uint8))
    mgr = CameraManager(ImageFileSource(tmp_path))
    mgr.start()
    try:
        assert wait_for(lambda: mgr.status is CameraStatus.TEST_MODE)
        frame = mgr.capture_fresh(timeout=2.0)
        assert frame is not None and frame.test_mode
    finally:
        mgr.stop()


def test_image_source_empty_folder(tmp_path):
    assert not ImageFileSource(tmp_path).open()


def test_create_source():
    assert isinstance(create_source({"source_type": "image", "sample_image_path": "x"}), ImageFileSource)
    cam = create_source({"source_type": "camera", "device_index": 2, "width": 1280, "height": 720})
    assert isinstance(cam, OpenCVCamera) and cam.device_index == 2 and cam.width == 1280
