"""Camera acquisition thread: connect, deliver frames, disconnect, reconnect."""
import time

import numpy as np

import camera.camera_manager as cm
from camera.camera_manager import CameraManager, CameraState
from core.config import CameraSettings


class FakeCapture:
    """Behaves like cv2.VideoCapture; ``plan`` controls availability."""
    plan = {"open": True, "fail_after": None}
    opened = 0

    def __init__(self, index, backend=None):
        FakeCapture.opened += 1
        self._open = self.plan["open"]
        self._reads = 0

    def isOpened(self):
        return self._open

    def set(self, prop, value):
        return True

    def read(self):
        self._reads += 1
        fa = self.plan["fail_after"]
        if not self._open or (fa is not None and self._reads > fa):
            return False, None
        return True, np.full((48, 64, 3), self._reads % 255, np.uint8)

    def release(self):
        self._open = False


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_camera_connects_disconnects_and_reconnects(monkeypatch):
    monkeypatch.setattr(cm.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(CameraManager, "RETRY_DELAY_S", 0.05)
    FakeCapture.plan = {"open": True, "fail_after": 30}
    FakeCapture.opened = 0
    states = []
    cam = CameraManager(CameraSettings(index=0), on_state=lambda s, m: states.append(s))
    cam.start()
    try:
        assert wait_for(lambda: cam.latest()[0] is not None)
        assert cam.actual_size == (64, 48)
        # reads start failing: the camera is reported lost, then reopened
        assert wait_for(lambda: CameraState.ERROR in states)
        assert wait_for(lambda: FakeCapture.opened >= 2)
        assert states.count(CameraState.CONNECTED) >= 2
    finally:
        cam.stop()
    assert cam.state is CameraState.DISCONNECTED
    assert not cam.is_running


def test_camera_that_cannot_open_reports_error(monkeypatch):
    monkeypatch.setattr(cm.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(CameraManager, "RETRY_DELAY_S", 0.05)
    FakeCapture.plan = {"open": False, "fail_after": None}
    cam = CameraManager(CameraSettings(index=3))
    cam.start()
    try:
        assert wait_for(lambda: cam.state is CameraState.ERROR)
        assert "could not be opened" in cam.message
        assert cam.latest()[0] is None
    finally:
        cam.stop()
