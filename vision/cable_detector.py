"""Cable segmentation and cable-axis estimation.

The detected axis (a point and a unit direction) defines the measurement
direction for the reference detectors. The direction is normalised so that,
for a near-horizontal cable, it points left→right (+x). For a near-vertical
cable it points top→bottom (+y). "Rising"/"falling" edge polarities are
therefore always relative to that reading direction.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from vision.image_processor import (PreprocessedImage, ProcessingParams, morphology_clean,
                                    threshold)

log = logging.getLogger(__name__)


@dataclass
class CableDetection:
    """Result of cable detection."""

    found: bool
    method: str = "none"                       # contour | hough | fixed | none
    axis_point: tuple[float, float] = (0.0, 0.0)
    axis_dir: tuple[float, float] = (1.0, 0.0)
    width_px: float = 0.0
    extent: tuple[float, float] = (0.0, 0.0)   # min/max position along axis (t)
    confidence: float = 0.0
    contour: np.ndarray | None = None
    mask: np.ndarray | None = field(default=None, repr=False)
    message: str = ""

    @property
    def angle_deg(self) -> float:
        return math.degrees(math.atan2(self.axis_dir[1], self.axis_dir[0]))

    @property
    def normal(self) -> tuple[float, float]:
        ux, uy = self.axis_dir
        return (-uy, ux)

    def position_along(self, x: float, y: float) -> float:
        """Signed position ``t`` of an image point projected onto the axis."""
        return (x - self.axis_point[0]) * self.axis_dir[0] + (y - self.axis_point[1]) * self.axis_dir[1]

    def point_at(self, t: float) -> tuple[float, float]:
        """Image coordinates of the axis point at position ``t``."""
        return (self.axis_point[0] + t * self.axis_dir[0], self.axis_point[1] + t * self.axis_dir[1])


def normalise_direction(dx: float, dy: float) -> tuple[float, float]:
    """Unit vector pointing +x for near-horizontal lines, +y for near-vertical ones."""
    norm = math.hypot(dx, dy)
    if norm == 0:
        raise ValueError("Zero-length direction vector")
    dx, dy = dx / norm, dy / norm
    if abs(dx) >= abs(dy):
        if dx < 0:
            dx, dy = -dx, -dy
    elif dy < 0:
        dx, dy = -dx, -dy
    return dx, dy


class CableDetector:
    """Segments the cable and estimates its axis."""

    def __init__(self, params: ProcessingParams):
        self.params = params

    def segment(self, pre: PreprocessedImage) -> np.ndarray:
        """Binary cable mask (255 = cable)."""
        binary = threshold(pre.blurred, self.params, foreground_dark=self.params.cable_polarity == "dark")
        return morphology_clean(binary, self.params.morph_kernel)

    def detect(self, pre: PreprocessedImage) -> CableDetection:
        mask = self.segment(pre)

        if self.params.axis_mode == "fixed":
            return self._fixed_axis(pre, mask)

        result = self._from_contours(mask)
        if result.found:
            return result

        log.info("Contour-based cable detection failed (%s) - trying Hough fallback", result.message)
        hough = self._from_hough(pre, mask)
        if hough.found:
            return hough
        return CableDetection(found=False, mask=mask,
                              message=result.message or "Cable not detected")

    # ------------------------------------------------------------------ #
    def _from_contours(self, mask: np.ndarray) -> CableDetection:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best = None
        best_area = 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.params.cable_min_area_px:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            short_side = max(min(rw, rh), 1e-6)
            aspect = max(rw, rh) / short_side
            if aspect < self.params.cable_min_aspect:
                continue
            if area > best_area:
                best, best_area = c, area
        if best is None:
            return CableDetection(found=False, mask=mask,
                                  message="No elongated object large enough to be the cable")

        pts = best.reshape(-1, 2).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        ux, uy = normalise_direction(float(vx), float(vy))
        det = CableDetection(found=True, method="contour", axis_point=(float(x0), float(y0)),
                             axis_dir=(ux, uy), contour=best, mask=mask)
        t = (pts[:, 0] - det.axis_point[0]) * ux + (pts[:, 1] - det.axis_point[1]) * uy
        t_min, t_max = float(t.min()), float(t.max())

        # Re-centre the axis point on the middle of the cable and estimate thickness.
        mid = 0.5 * (t_min + t_max)
        det.axis_point = det.point_at(mid)
        det.extent = (t_min - mid, t_max - mid)
        det.width_px = self._estimate_width(mask, det)

        # Confidence: how well the contour fills its rotated bounding box (a straight
        # cable fills it almost completely) - a cheap shape-plausibility measure.
        (_, _), (rw, rh), _ = cv2.minAreaRect(best)
        fill = best_area / max(rw * rh, 1e-6)
        det.confidence = float(np.clip(fill, 0.0, 1.0))
        if det.width_px <= 1.0:
            return CableDetection(found=False, mask=mask, message="Cable thickness could not be estimated")
        return det

    def _estimate_width(self, mask: np.ndarray, det: CableDetection) -> float:
        """Cable thickness = 2 x median distance-transform value along the axis."""
        dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        h, w = mask.shape[:2]
        t0, t1 = det.extent
        samples = []
        for t in np.linspace(t0, t1, num=max(int(t1 - t0) // 4, 10)):
            x, y = det.point_at(float(t))
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < w and 0 <= yi < h and dist[yi, xi] > 0:
                samples.append(dist[yi, xi])
        if not samples:
            return 0.0
        return float(2.0 * np.median(samples))

    def _from_hough(self, pre: PreprocessedImage, mask: np.ndarray) -> CableDetection:
        h, w = pre.shape
        min_len = int(0.25 * max(h, w))
        lines = cv2.HoughLinesP(pre.edges, 1, np.pi / 360, threshold=80,
                                minLineLength=min_len, maxLineGap=20)
        if lines is None:
            return CableDetection(found=False, mask=mask, message="No dominant line found (Hough)")
        lines = lines.reshape(-1, 4).astype(np.float64)
        lengths = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
        # Length-weighted mean direction of the longest lines (cable outline pair).
        order = np.argsort(lengths)[::-1][:10]
        dirs = np.array([normalise_direction(lines[i, 2] - lines[i, 0], lines[i, 3] - lines[i, 1])
                         for i in order])
        ux, uy = normalise_direction(*np.average(dirs, axis=0, weights=lengths[order]))
        mids = np.column_stack([(lines[order, 0] + lines[order, 2]) / 2,
                                (lines[order, 1] + lines[order, 3]) / 2])
        cx, cy = np.average(mids, axis=0, weights=lengths[order])
        det = CableDetection(found=True, method="hough", axis_point=(float(cx), float(cy)),
                             axis_dir=(ux, uy), mask=mask, confidence=0.5,
                             extent=(-max(h, w), max(h, w)))
        det.width_px = self._estimate_width(mask, det) or 0.0
        if det.width_px <= 1.0:
            return CableDetection(found=False, mask=mask,
                                  message="Hough axis found but cable body not segmented")
        return det

    def _fixed_axis(self, pre: PreprocessedImage, mask: np.ndarray) -> CableDetection:
        """Axis direction from configuration; position and width from the mask."""
        angle = math.radians(self.params.fixed_axis_angle_deg)
        ux, uy = normalise_direction(math.cos(angle), math.sin(angle))
        # Axis position from the largest connected component (other dark objects in
        # the scene must not pull the axis off the cable).
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest = max(contours, key=cv2.contourArea, default=None)
        if largest is None or cv2.contourArea(largest) < self.params.cable_min_area_px:
            return CableDetection(found=False, method="fixed", mask=mask,
                                  message="Cable mask too small in fixed-axis mode")
        m = cv2.moments(largest)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        h, w = pre.shape
        det = CableDetection(found=True, method="fixed", axis_point=(cx, cy), axis_dir=(ux, uy),
                             mask=mask, confidence=1.0, extent=(-max(h, w), max(h, w)), contour=largest)
        det.width_px = self._estimate_width(mask, det)
        if det.width_px <= 1.0:
            return CableDetection(found=False, method="fixed", mask=mask,
                                  message="Configured axis does not pass through the cable")
        return det
