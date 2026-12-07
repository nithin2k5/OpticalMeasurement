"""Calibration algorithms: pixel → millimetre conversion.

Two methods are supported:

* **Checkerboard (calibration plate).** Corner detection plus a least-squares
  homography from image pixels to plate millimetres. This corrects
  perspective (camera tilt) and gives a reprojection RMS error in mm. It can
  be reduced to a uniform scale when perspective correction is turned off.
* **Two-point (known reference length).** The operator marks both ends of a
  gauge of certified length. This gives a uniform scale only.

The plate or gauge must lie in the same plane as the cable (see
docs/METHODOLOGY.md, parallax).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Sequence

import cv2
import numpy as np

from vision.image_processor import to_gray


class CalibrationError(RuntimeError):
    """Raised when a calibration cannot be computed from the given data."""


@dataclass
class Calibration:
    """A pixel→mm calibration. ``homography`` maps image px to plane mm when set."""

    method: str
    mm_per_px: float
    image_size: tuple[int, int]                   # (width, height)
    rms_error_mm: float
    perspective_corrected: bool = False
    homography: list[list[float]] | None = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    version: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    # -- conversion ------------------------------------------------------ #
    def to_world(self, points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Convert image points (N×2, px) to plane coordinates (N×2, mm)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if self.perspective_corrected and self.homography is not None:
            h = np.asarray(self.homography, dtype=np.float64)
            return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), h).reshape(-1, 2)
        return pts * self.mm_per_px

    def distance_mm(self, p1: Sequence[float], p2: Sequence[float]) -> float:
        """Distance in millimetres between two image points."""
        w = self.to_world([p1, p2])
        return float(np.linalg.norm(w[1] - w[0]))

    # -- serialisation --------------------------------------------------- #
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["image_size"] = list(self.image_size)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibration":
        try:
            return cls(
                method=str(data["method"]),
                mm_per_px=float(data["mm_per_px"]),
                image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
                rms_error_mm=float(data["rms_error_mm"]),
                perspective_corrected=bool(data.get("perspective_corrected", False)),
                homography=data.get("homography"),
                created_at=str(data.get("created_at", "")),
                version=int(data.get("version", 0)),
                details=dict(data.get("details", {})),
            )
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise CalibrationError(f"Malformed calibration data: {exc}") from exc


# --------------------------------------------------------------------------- #
# Two-point calibration
# --------------------------------------------------------------------------- #
def calibrate_two_point(p1: Sequence[float], p2: Sequence[float], known_length_mm: float,
                        image_size: tuple[int, int], *, point_uncertainty_px: float = 0.5) -> Calibration:
    """Uniform scale from two image points spanning a known length.

    ``rms_error_mm`` is an *estimate* (not a measurement) of the point
    position error: ``point_uncertainty_px`` converted to mm. This makes it
    comparable with the checkerboard reprojection RMS. The resulting relative
    scale uncertainty, which grows the error in proportion to the measured
    length, is stored in ``details['relative_scale_uncertainty']``.
    """
    if known_length_mm <= 0:
        raise CalibrationError("Known reference length must be positive")
    dist_px = math.dist(p1, p2)
    if dist_px < 20:
        raise CalibrationError(f"Reference points too close ({dist_px:.1f} px) - use a longer gauge")
    mm_per_px = known_length_mm / dist_px
    rel_unc = math.sqrt(2) * point_uncertainty_px / dist_px
    return Calibration(
        method="two_point",
        mm_per_px=mm_per_px,
        image_size=(int(image_size[0]), int(image_size[1])),
        rms_error_mm=point_uncertainty_px * mm_per_px,
        perspective_corrected=False,
        details={"p1": [float(v) for v in p1], "p2": [float(v) for v in p2],
                 "known_length_mm": float(known_length_mm), "distance_px": dist_px,
                 "relative_scale_uncertainty": rel_unc, "rms_is_estimate": True},
    )


# --------------------------------------------------------------------------- #
# Checkerboard calibration
# --------------------------------------------------------------------------- #
def find_checkerboard(image: np.ndarray, pattern: tuple[int, int]) -> np.ndarray:
    """Detect inner corners of a checkerboard; returns an (N, 2) float32 array.

    ``pattern`` is (columns, rows) of *inner* corners.
    """
    gray = to_gray(image)
    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    found, corners = (False, None)
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags_sb)
    if not found:
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    if not found or corners is None:
        raise CalibrationError(f"Checkerboard with {pattern[0]}x{pattern[1]} inner corners not found")
    return corners.reshape(-1, 2).astype(np.float32)


def _adjacent_spacing_px(corners: np.ndarray, pattern: tuple[int, int]) -> np.ndarray:
    grid = corners.reshape(pattern[1], pattern[0], 2)
    horiz = np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel()
    vert = np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel()
    return np.concatenate([horiz, vert])


def calibrate_checkerboard(image: np.ndarray, pattern: tuple[int, int], square_mm: float, *,
                           perspective_correction: bool = True,
                           corners: np.ndarray | None = None) -> Calibration:
    """Compute a calibration from one image of a checkerboard plate."""
    if square_mm <= 0:
        raise CalibrationError("Checkerboard square size must be positive")
    cols, rows = pattern
    if corners is None:
        corners = find_checkerboard(image, pattern)
    if len(corners) != cols * rows:
        raise CalibrationError("Corner count does not match the checkerboard pattern")

    gx, gy = np.meshgrid(np.arange(cols), np.arange(rows))
    world = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64) * square_mm
    img_pts = corners.astype(np.float64)

    spacing = _adjacent_spacing_px(corners, pattern)
    mm_per_px = square_mm / float(np.mean(spacing))
    h_img, w_img = image.shape[:2]

    if perspective_correction:
        homography, _ = cv2.findHomography(img_pts, world, 0)
        if homography is None:
            raise CalibrationError("Homography estimation failed")
        projected = cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), homography).reshape(-1, 2)
        residuals = np.linalg.norm(projected - world, axis=1)
        rms = float(np.sqrt(np.mean(residuals ** 2)))
        # Local scale at the image centre (for display / sanity range checks).
        centre = np.array([[[w_img / 2.0, h_img / 2.0], [w_img / 2.0 + 1.0, h_img / 2.0]]])
        c = cv2.perspectiveTransform(centre, homography).reshape(-1, 2)
        mm_per_px = float(np.linalg.norm(c[1] - c[0]))
        h_list = homography.tolist()
    else:
        rms = float(np.sqrt(np.mean((spacing * mm_per_px - square_mm) ** 2)))
        h_list = None

    # Relative spread of square sizes in px indicates residual perspective/distortion.
    spacing_cv = float(np.std(spacing) / np.mean(spacing))
    return Calibration(
        method="checkerboard",
        mm_per_px=mm_per_px,
        image_size=(int(w_img), int(h_img)),
        rms_error_mm=rms,
        perspective_corrected=perspective_correction,
        homography=h_list,
        details={"pattern": [cols, rows], "square_mm": float(square_mm),
                 "corners": int(len(corners)), "spacing_cv": spacing_cv,
                 "rms_is_estimate": False},
    )
