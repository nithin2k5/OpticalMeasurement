"""Pixel-to-mm calibration: two points, ruler ticks, chessboard plane, lens."""
import math

import cv2
import numpy as np
import pytest

from core.calibration import (CalibrationData, CalibrationError, CalibrationStore, LensResult, Undistorter,
                              calibrate_lens, calibrate_plane_chessboard, detect_ruler_ticks, scale_from_points,
                              with_lens, with_scale)


def test_two_point_scale():
    mmpp, px = scale_from_points((100, 100), (400, 500), 50.0)
    assert px == pytest.approx(500.0)
    assert mmpp == pytest.approx(0.1)


@pytest.mark.parametrize("p2, mm", [((105, 100), 10.0), ((400, 500), 0.0), ((400, 500), -3.0)])
def test_two_point_rejects_bad_input(p2, mm):
    with pytest.raises(CalibrationError):
        scale_from_points((100, 100), p2, mm)


def render_ruler(px_per_mm=7.3, angle_deg=2.0, size=(900, 220), noise=3.0, seed=0):
    """Ruler with 1 mm ticks (longer every 5 and 10 mm), rendered at 4x."""
    ss = 4
    w, h = size
    img = np.full((h * ss, w * ss), 215, np.uint8)
    a = math.radians(angle_deg)
    u, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    origin = np.array([60.0, 70.0])
    ticks = []
    for k in range(0, 110):
        p = origin + u * k * px_per_mm
        if p[0] > w - 40:
            break
        length = 40 if k % 10 == 0 else 28 if k % 5 == 0 else 18
        q = p + n * length
        cv2.line(img, tuple(int(v) for v in (p * ss + ss / 2 - 0.5)), tuple(int(v) for v in (q * ss + ss / 2 - 0.5)),
                 40, thickness=ss)
        ticks.append(p)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + np.random.default_rng(seed).normal(0, noise, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8), origin, u, n


def test_ruler_ticks_give_the_scale():
    img, origin, u, n = render_ruler()
    # Points on the graduation line, between ticks 2 and 95.
    a = origin + u * 2.3 * 7.3 + n * 8
    b = origin + u * 95.6 * 7.3 + n * 8
    r = detect_ruler_ticks(img, a, b, 1.0)
    assert r.mm_per_pixel == pytest.approx(1 / 7.3, rel=0.002)
    assert len(r.tick_positions) >= 90
    assert r.residual_px < 0.3


def test_ruler_without_ticks_fails():
    blank = np.full((200, 600), 200, np.uint8)
    with pytest.raises(CalibrationError):
        detect_ruler_ticks(blank, (50, 100), (550, 100), 1.0)


def chessboard_image(pattern=(9, 6), square_px=40, tilt=True):
    cols, rows = pattern
    board = np.full(((rows + 1) * square_px + 80, (cols + 1) * square_px + 80), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                board[40 + r * square_px:40 + (r + 1) * square_px, 40 + c * square_px:40 + (c + 1) * square_px] = 0
    h, w = board.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[120, 90], [w + 150, 110], [w + 130, h + 140], [100, h + 100]]) if tilt else src + 100
    H = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(board, H, (w + 300, h + 250), borderValue=255)
    return img, H


def test_chessboard_plane_corrects_perspective():
    square_mm = 5.0
    img, H = chessboard_image()
    res = calibrate_plane_chessboard(img, (9, 6), square_mm)
    assert res.rms_mm < 0.05
    cal = CalibrationData(homography=res.homography.tolist())
    # Two board corners 8 squares apart (40 mm), as they appear in the warped image.
    pa = cv2.perspectiveTransform(np.float32([[[40 + 40, 40 + 40]]]), H)[0, 0]
    pb = cv2.perspectiveTransform(np.float32([[[40 + 9 * 40, 40 + 40]]]), H)[0, 0]
    assert cal.distance_mm(pa, pb) == pytest.approx(8 * square_mm, rel=0.003)


def test_chessboard_not_found():
    with pytest.raises(CalibrationError):
        calibrate_plane_chessboard(np.full((300, 400), 128, np.uint8), (9, 6), 5.0)


def test_lens_calibration_from_views():
    """Views of a known board through an ideal (distortion-free) camera,
    spread over the frame as a real calibration should be."""
    K = np.array([[800.0, 0, 400], [0, 800.0, 300], [0, 0, 1]])
    pattern, square_mm, square_px = (9, 6), 20.0, 40
    cols, rows = pattern
    board = np.full(((rows + 1) * square_px + 80, (cols + 1) * square_px + 80), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                board[40 + r * square_px:40 + (r + 1) * square_px, 40 + c * square_px:40 + (c + 1) * square_px] = 0
    mm_per_tex = square_mm / square_px
    views = []
    rng = np.random.default_rng(1)
    for tx in (-260.0, -100.0, 40.0):
        for ty in (-190.0, -70.0, 40.0):
            rvec = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-0.1, 0.1)])
            R, _ = cv2.Rodrigues(rvec)
            t = np.array([tx, ty, rng.uniform(650, 750)])
            Hm = K @ np.column_stack([R[:, 0], R[:, 1], t])  # board mm -> image
            Ht = Hm @ np.diag([mm_per_tex, mm_per_tex, 1.0]) @ np.array([[1, 0, -40], [0, 1, -40], [0, 0, 1]])
            views.append(cv2.warpPerspective(board, Ht, (800, 600), borderValue=255))
    res = calibrate_lens(views, pattern, square_mm)
    assert res.used_images >= 7
    assert res.rms_px < 0.5
    assert res.camera_matrix[0, 0] == pytest.approx(800, rel=0.03)
    # No real distortion: correcting with the result must barely move points
    # inside the field the board views covered. (Nine interpolated views leave
    # about a pixel of uncertainty at the edge of that field.)
    grid = np.stack(np.meshgrid(np.linspace(130, 670, 7), np.linspace(110, 490, 5)), -1).reshape(-1, 1, 2)
    moved = cv2.undistortPoints(grid.astype(np.float32), res.camera_matrix, res.dist_coeffs, P=res.camera_matrix)
    assert np.abs(moved - grid).max() < 1.5
    with pytest.raises(CalibrationError):
        calibrate_lens(views[:3], pattern, square_mm)


def test_store_history_and_lens_resets_scale(tmp_path):
    store = CalibrationStore(tmp_path / "cal.json")
    assert not store.load().has_scale
    a = with_scale(CalibrationData(), method="two_point", mm_per_pixel=0.05, image_size=(1920, 1080),
                   reference_mm=50, reference_px=1000, points=[(0, 0), (1000, 0)])
    store.save(a)
    assert store.load().mm_per_pixel == pytest.approx(0.05)
    lens = LensResult(np.eye(3) * 1000, np.zeros(5), 0.2, (1920, 1080), 12)
    b = with_lens(store.load(), lens)
    assert b.has_lens and not b.has_scale
    store.save(b)
    c = with_scale(store.load(), method="two_point", mm_per_pixel=0.051, image_size=(1920, 1080))
    assert c.has_lens and c.has_scale  # lens kept when the scale is redone
    store.save(c)
    assert [h.mm_per_pixel for h in store.history()] == [None, 0.05]


def test_calibration_checks_image_size():
    c = CalibrationData(mm_per_pixel=0.1, image_size=[1920, 1080])
    assert c.check_image(1920, 1080) is None
    assert "1920x1080" in c.check_image(1280, 720)
    assert "No pixel-to-mm" in CalibrationData().check_image(1920, 1080)


def test_undistorter():
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    assert Undistorter(CalibrationData())(img) is img  # no lens calibration: unchanged
    K = [[200.0, 0, 80], [0, 200.0, 60], [0, 0, 1]]
    c = CalibrationData(camera_matrix=K, dist_coeffs=[0.0] * 5, lens_image_size=[160, 120])
    out = Undistorter(c)(img)
    assert np.abs(out[10:-10, 10:-10].astype(int) - img[10:-10, 10:-10].astype(int)).max() <= 1
    with pytest.raises(CalibrationError):
        Undistorter(c)(np.zeros((240, 320, 3), np.uint8))
