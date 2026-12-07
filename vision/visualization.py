"""Overlay rendering for the visual inspection mode.

Colours (BGR):
* M1 - orange dimension line drawn on one side of the cable
* M2 - cyan/blue dimension line drawn on the other side
* references - green cross (valid) / red cross (invalid) with confidence labels
* ROIs - grey rectangles; cable outline - thin teal; cable axis - dim yellow
"""

from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np

from vision.cable_detector import CableDetection
from vision.image_processor import to_bgr
from vision.measurement_engine import InspectionResult, MeasurementResult, Status

M1_COLOR = (0, 140, 255)       # orange
M2_COLOR = (255, 180, 0)       # cyan-blue
VALID_COLOR = (60, 220, 60)
INVALID_COLOR = (40, 40, 230)
ROI_COLOR = (170, 170, 170)
CABLE_COLOR = (160, 160, 0)
AXIS_COLOR = (0, 200, 200)
STATUS_COLORS = {
    Status.OK: (60, 180, 60),
    Status.NG: (40, 40, 220),
    Status.ERROR: (0, 200, 230),
    Status.NOT_MEASURED: (128, 128, 128),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _scale(image: np.ndarray) -> float:
    """Drawing scale relative to a 1920-px-wide reference image."""
    return max(image.shape[1] / 1920.0, 0.4)


def _pt(p: Iterable[float]) -> tuple[int, int]:
    x, y = p
    return int(round(x)), int(round(y))


def _label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], s: float,
           size: float = 0.7) -> None:
    """Text with a dark background box for legibility on any image."""
    fs, th = size * s, max(1, int(round(2 * s)))
    (w, h), base = cv2.getTextSize(text, FONT, fs, th)
    x, y = org
    x = int(np.clip(x, 0, max(0, img.shape[1] - w - 4)))
    y = int(np.clip(y, h + 4, img.shape[0] - base - 2))
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 2), (25, 25, 25), -1)
    cv2.putText(img, text, (x, y), FONT, fs, color, th, cv2.LINE_AA)


def draw_rois(img: np.ndarray, references: dict[str, dict], color=ROI_COLOR) -> np.ndarray:
    """Draw the configured reference ROIs (used on the live view and in configuration)."""
    s = _scale(img)
    for key, ref in references.items():
        x, y, w, h = (int(v) for v in ref["roi"])
        cv2.rectangle(img, (x, y), (x + w, y + h), color, max(1, int(round(2 * s))))
        _label(img, key, (x + 4, y + int(24 * s)), color, s, 0.6)
    return img


def _draw_cable(img: np.ndarray, cable: CableDetection, s: float) -> None:
    if cable.contour is not None:
        cv2.drawContours(img, [cable.contour], -1, CABLE_COLOR, max(1, int(round(s))))
    t0, t1 = cable.extent
    h, w = img.shape[:2]
    t0, t1 = max(t0, -2 * max(h, w)), min(t1, 2 * max(h, w))
    cv2.line(img, _pt(cable.point_at(t0)), _pt(cable.point_at(t1)), AXIS_COLOR, 1, cv2.LINE_AA)


def _draw_dimension(img: np.ndarray, m: MeasurementResult, cable: CableDetection, side: int,
                    color: tuple[int, int, int], s: float) -> None:
    """Dimension line with extension lines and arrowheads, offset to one cable side."""
    if m.start_point is None or m.end_point is None:
        return
    nx, ny = cable.normal
    offset = side * (0.5 * cable.width_px + 70 * s)
    p1 = (m.start_point[0] + nx * offset, m.start_point[1] + ny * offset)
    p2 = (m.end_point[0] + nx * offset, m.end_point[1] + ny * offset)
    thick = max(1, int(round(2 * s)))
    for base, top in ((m.start_point, p1), (m.end_point, p2)):
        cv2.line(img, _pt(base), _pt((top[0] + nx * side * 12 * s, top[1] + ny * side * 12 * s)),
                 color, max(1, thick - 1), cv2.LINE_AA)
    length = math.dist(p1, p2)
    tip = min(0.2, 25 * s / max(length, 1.0))
    cv2.arrowedLine(img, _pt(p1), _pt(p2), color, thick, cv2.LINE_AA, tipLength=tip)
    cv2.arrowedLine(img, _pt(p2), _pt(p1), color, thick, cv2.LINE_AA, tipLength=tip)
    text = f"{m.key} = {m.value_mm:.2f} mm [{m.status.value}]" if m.value_mm is not None \
        else f"{m.key}: {m.status.value}"
    mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
    label_off = side * 30 * s
    _label(img, text, _pt((mid[0] - 150 * s + nx * label_off, mid[1] + ny * label_off + (10 * s if side > 0 else 0))),
           color, s, 0.8)


def render_inspection(result: InspectionResult, references_cfg: dict[str, dict] | None = None,
                      *, test_mode: bool = False) -> np.ndarray:
    """Full overlay for an inspection result (returns a new BGR image)."""
    if result.image is None:
        raise ValueError("Inspection result carries no image")
    img = to_bgr(result.image)
    s = _scale(img)

    if references_cfg:
        draw_rois(img, references_cfg)
    cable = result.cable
    if cable is not None and cable.found:
        _draw_cable(img, cable, s)
        _draw_dimension(img, result.m1, cable, -1, M1_COLOR, s)
        _draw_dimension(img, result.m2, cable, +1, M2_COLOR, s)

    tick = 0.75 * cable.width_px if cable is not None and cable.found else 40 * s
    for key, ref in result.references.items():
        if ref.point is None:
            if references_cfg and key in references_cfg:
                x, y, w, h = references_cfg[key]["roi"]
                _label(img, f"{key} NOT FOUND", (x, y + h + int(30 * s)), INVALID_COLOR, s, 0.6)
            continue
        color = VALID_COLOR if ref.valid else INVALID_COLOR
        nx, ny = cable.normal
        a = (ref.point[0] - nx * tick, ref.point[1] - ny * tick)
        b = (ref.point[0] + nx * tick, ref.point[1] + ny * tick)
        cv2.line(img, _pt(a), _pt(b), color, max(1, int(round(2 * s))), cv2.LINE_AA)
        cv2.drawMarker(img, _pt(ref.point), color, cv2.MARKER_CROSS, int(24 * s), max(1, int(round(2 * s))))
        conf = f"{key} {ref.confidence:.2f}" + ("" if ref.valid else " INVALID")
        _label(img, conf, _pt((b[0] + 6 * s, b[1] + 40 * s)), color, s, 0.6)

    # Header banner.
    color = STATUS_COLORS[result.overall]
    banner_h = int(56 * s)
    cv2.rectangle(img, (0, 0), (img.shape[1], banner_h), (30, 30, 30), -1)
    cv2.rectangle(img, (0, banner_h - int(6 * s)), (img.shape[1], banner_h), color, -1)
    header = f"OVERALL: {result.overall.value}   |   {result.timestamp:%Y-%m-%d %H:%M:%S}"
    if result.calibration_version is not None:
        header += f"   |   CAL v{result.calibration_version}"
    cv2.putText(img, header, (int(16 * s), int(36 * s)), FONT, 0.9 * s, color, max(1, int(round(2 * s))),
                cv2.LINE_AA)
    if test_mode:
        _label(img, "IMAGE TEST MODE", (img.shape[1] - int(320 * s), int(36 * s)), (0, 220, 255), s, 0.9)
    if result.errors:
        y = img.shape[0] - int(16 * s)
        for err in reversed(result.errors[:3]):
            _label(img, err[:140], (int(16 * s), y), INVALID_COLOR, s, 0.6)
            y -= int(34 * s)
    return img
