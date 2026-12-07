"""Detection of the three reference positions R1, R2 and R3.

Each reference has its own ROI and detection method (see docs/METHODOLOGY.md):

* ``edge`` - caliper search: 1-D directional-gradient profile along the cable
  axis inside the ROI, sub-pixel peak, validated by strength, uniqueness and
  Canny edge support.
* ``blob`` - threshold + morphology + contour inside the ROI; the reference
  point is the blob's leading/trailing edge or centroid along the axis.

A detector never invents a position: if the evidence is insufficient the
returned :class:`ReferenceDetection` has ``valid = False`` and a reason.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from vision.cable_detector import CableDetection
from vision.image_processor import (ImageError, PreprocessedImage, ProcessingParams, clip_roi,
                                    morphology_clean, threshold)

log = logging.getLogger(__name__)

#: Minimum separation (px) between the best and the "second best" edge peak.
PEAK_EXCLUSION_PX = 3
#: SNR (peak / robust noise) that maps to a full strength score.
SNR_FULL_SCORE = 12.0


@dataclass
class ReferenceConfig:
    key: str
    label: str
    roi: tuple[int, int, int, int]
    method: str = "edge"
    polarity: str = "any"
    edge_select: str = "strongest"

    @classmethod
    def from_dict(cls, key: str, data: dict[str, Any]) -> "ReferenceConfig":
        return cls(key=key, label=data.get("label", key), roi=tuple(int(v) for v in data["roi"]),
                   method=data.get("method", "edge"), polarity=data.get("polarity", "any"),
                   edge_select=data.get("edge_select", "strongest"))


@dataclass
class ReferenceDetection:
    """Detected reference position (image pixel coordinates)."""

    key: str
    valid: bool
    point: tuple[float, float] | None = None
    t: float | None = None                  # position along the cable axis (px)
    confidence: float = 0.0
    strength: float = 0.0
    uniqueness: float = 0.0
    support: float = 0.0
    method: str = ""
    message: str = ""
    profile: np.ndarray | None = field(default=None, repr=False)

    def summary(self) -> str:
        if not self.valid:
            return f"{self.key}: INVALID ({self.message})"
        return (f"{self.key}: ({self.point[0]:.2f}, {self.point[1]:.2f}) conf={self.confidence:.2f} "
                f"strength={self.strength:.1f} uniq={self.uniqueness:.2f} support={self.support:.2f}")


def _subpixel_peak(profile: np.ndarray, idx: int) -> float:
    """Parabolic interpolation of a peak at integer index ``idx``."""
    if idx <= 0 or idx >= len(profile) - 1:
        return float(idx)
    y0, y1, y2 = profile[idx - 1], profile[idx], profile[idx + 1]
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(idx)
    offset = 0.5 * (y0 - y2) / denom
    return float(idx) + float(np.clip(offset, -0.5, 0.5))


def _local_maxima(values: np.ndarray) -> np.ndarray:
    """Indices of local maxima (plateaus count once)."""
    if values.size < 3:
        return np.array([int(np.argmax(values))]) if values.size else np.array([], dtype=int)
    left = np.r_[-np.inf, values[:-1]]
    right = np.r_[values[1:], -np.inf]
    return np.nonzero((values > left) & (values >= right))[0]


class ReferenceDetector:
    """Detects reference positions relative to a detected cable axis."""

    def __init__(self, params: ProcessingParams):
        self.params = params

    def detect(self, pre: PreprocessedImage, cable: CableDetection, ref: ReferenceConfig) -> ReferenceDetection:
        if not cable.found:
            return ReferenceDetection(ref.key, False, method=ref.method, message="Cable not detected")
        try:
            roi = clip_roi(ref.roi, pre.shape)
        except ImageError as exc:
            return ReferenceDetection(ref.key, False, method=ref.method, message=str(exc))
        if ref.method == "edge":
            det = self._detect_edge(pre, cable, ref, roi)
        elif ref.method == "blob":
            det = self._detect_blob(pre, cable, ref, roi)
        else:
            det = ReferenceDetection(ref.key, False, method=ref.method,
                                     message=f"Unknown detection method {ref.method!r}")
        log.debug(det.summary())
        return det

    # ------------------------------------------------------------------ #
    # Edge / caliper method
    # ------------------------------------------------------------------ #
    def _detect_edge(self, pre: PreprocessedImage, cable: CableDetection, ref: ReferenceConfig,
                     roi: tuple[int, int, int, int]) -> ReferenceDetection:
        x, y, w, h = roi
        ux, uy = cable.axis_dir
        nx, ny = cable.normal
        ax, ay = cable.axis_point

        ys, xs = np.mgrid[y:y + h, x:x + w]
        dx = xs.astype(np.float32) - ax
        dy = ys.astype(np.float32) - ay
        t = dx * ux + dy * uy                 # position along axis
        n = dx * nx + dy * ny                 # offset from axis
        half_band = 0.5 * self.params.band_fraction * cable.width_px
        in_band = np.abs(n) <= half_band
        if np.count_nonzero(in_band) < 10:
            return ReferenceDetection(ref.key, False, method="edge",
                                      message="Cable axis does not pass through the ROI")

        g = pre.gx[y:y + h, x:x + w] * ux + pre.gy[y:y + h, x:x + w] * uy
        edges = pre.edges[y:y + h, x:x + w] > 0

        t_band = t[in_band]
        t_min = float(np.floor(t_band.min()))
        bins = np.floor(t_band - t_min).astype(np.int64)
        n_bins = int(bins.max()) + 1
        if n_bins < 5:
            return ReferenceDetection(ref.key, False, method="edge",
                                      message="ROI too short along the cable axis")
        counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
        g_sum = np.bincount(bins, weights=g[in_band].astype(np.float64), minlength=n_bins)
        e_sum = np.bincount(bins, weights=edges[in_band].astype(np.float64), minlength=n_bins)
        valid_bins = counts >= max(3.0, 0.5 * np.median(counts[counts > 0]))
        profile = np.where(valid_bins, g_sum / np.maximum(counts, 1), 0.0)
        support_profile = np.where(valid_bins, e_sum / np.maximum(counts, 1), 0.0)

        if ref.polarity == "rising":
            score = np.clip(profile, 0, None)
        elif ref.polarity == "falling":
            score = np.clip(-profile, 0, None)
        else:
            score = np.abs(profile)
        score = np.where(valid_bins, score, 0.0)

        # Ignore the first/last bin: partial bins at the ROI border are unreliable.
        score[0] = score[-1] = 0.0
        candidates = [i for i in _local_maxima(score) if score[i] >= self.params.min_edge_strength]
        if not candidates:
            peak_val = float(score.max()) if score.size else 0.0
            return ReferenceDetection(
                ref.key, False, method="edge", strength=peak_val, profile=profile,
                message=f"No edge stronger than {self.params.min_edge_strength:g} "
                        f"(max {peak_val:.1f}, polarity {ref.polarity})")

        if ref.edge_select == "first":
            idx = min(candidates)
        elif ref.edge_select == "last":
            idx = max(candidates)
        else:
            idx = max(candidates, key=lambda i: score[i])
        peak = float(score[idx])

        # Uniqueness: margin of the selected edge over competing peaks in the ROI.
        # * strongest: competitor = strongest other local maximum.
        # * first/last: other genuine edges are expected, so the competitor is the
        #   strongest *sub-threshold* clutter peak (margin over background texture).
        others = [float(score[i]) for i in _local_maxima(score) if abs(i - idx) > PEAK_EXCLUSION_PX]
        if ref.edge_select != "strongest":
            others = [v for v in others if v < self.params.min_edge_strength]
        second = max(others) if others else 0.0
        uniqueness = float(np.clip(1.0 - second / peak, 0.0, 1.0))

        # Robust noise estimate (MAD of the profile away from the peak).
        mask_noise = np.ones_like(score, dtype=bool)
        mask_noise[max(0, idx - 4):idx + 5] = False
        noise_vals = np.abs(profile[mask_noise & valid_bins])
        noise = float(1.4826 * np.median(noise_vals)) if noise_vals.size else 0.0
        snr = peak / max(noise, 0.25)
        strength_score = float(np.clip(snr / SNR_FULL_SCORE, 0.0, 1.0))

        lo, hi = max(0, idx - 2), min(len(support_profile), idx + 3)
        support = float(np.clip(support_profile[lo:hi].sum(), 0.0, 1.0))

        confidence = 0.4 * strength_score + 0.3 * uniqueness + 0.3 * support
        t_peak = t_min + _subpixel_peak(score, idx) + 0.5   # +0.5: bin centre
        point = cable.point_at(t_peak)

        det = ReferenceDetection(ref.key, True, point=point, t=t_peak, confidence=float(confidence),
                                 strength=peak, uniqueness=uniqueness, support=support,
                                 method="edge", profile=profile)
        if uniqueness < self.params.min_uniqueness:
            det.valid = False
            det.message = (f"Ambiguous edge: competing edge at {second / peak:.0%} of the selected "
                           f"edge strength")
        elif confidence < self.params.min_confidence:
            det.valid = False
            det.message = f"Low confidence {confidence:.2f} < {self.params.min_confidence:.2f}"
        return det

    # ------------------------------------------------------------------ #
    # Blob / contour method
    # ------------------------------------------------------------------ #
    def _detect_blob(self, pre: PreprocessedImage, cable: CableDetection, ref: ReferenceConfig,
                     roi: tuple[int, int, int, int]) -> ReferenceDetection:
        x, y, w, h = roi
        patch = pre.blurred[y:y + h, x:x + w]

        # Only the cable band is searched, so the background beside the cable can
        # never be mistaken for a marker.
        ys, xs = np.mgrid[y:y + h, x:x + w]
        nx, ny = cable.normal
        n = (xs - cable.axis_point[0]) * nx + (ys - cable.axis_point[1]) * ny
        band = (np.abs(n) <= 0.5 * self.params.band_fraction * cable.width_px).astype(np.uint8) * 255
        if cv2.countNonZero(band) < 10:
            return ReferenceDetection(ref.key, False, method="blob",
                                      message="Cable axis does not pass through the ROI")
        # Thresholds are computed from band pixels only (Otsu over the band
        # histogram). Markers are assumed to contrast against the cable: bright on
        # a dark cable and vice versa.
        band_pixels = patch[band > 0].reshape(-1, 1)
        fg_dark = self.params.cable_polarity == "light"
        if self.params.threshold_mode == "otsu":
            level, _ = cv2.threshold(band_pixels, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            _, binary = cv2.threshold(patch, level, 255, cv2.THRESH_BINARY_INV if fg_dark else cv2.THRESH_BINARY)
        else:
            binary = threshold(patch, self.params, foreground_dark=fg_dark)
        binary = cv2.bitwise_and(binary, band)
        binary = morphology_clean(binary, self.params.morph_kernel)

        # A real marker contrasts with the rest of the band and does not fill it.
        fg = (binary > 0) & (band > 0)
        bg = (binary == 0) & (band > 0)
        fill = np.count_nonzero(fg) / max(np.count_nonzero(band), 1)
        if fill > 0.9 or not bg.any():
            return ReferenceDetection(ref.key, False, method="blob",
                                      message="No distinct marker: the whole cable band is uniform")
        contrast = abs(float(patch[fg].mean()) - float(patch[bg].mean())) if fg.any() else 0.0
        if contrast < self.params.blob_min_contrast:
            return ReferenceDetection(ref.key, False, method="blob", strength=contrast,
                                      message=f"Marker contrast {contrast:.0f} below "
                                              f"{self.params.blob_min_contrast:g} grey levels")
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = [c for c in contours if cv2.contourArea(c) >= self.params.blob_min_area_px]
        if not contours:
            return ReferenceDetection(ref.key, False, method="blob",
                                      message=f"No marker blob >= {self.params.blob_min_area_px:g} px²")
        contours.sort(key=cv2.contourArea, reverse=True)
        best = contours[0]
        area = float(cv2.contourArea(best))
        second_area = float(cv2.contourArea(contours[1])) if len(contours) > 1 else 0.0
        uniqueness = float(np.clip(1.0 - second_area / area, 0.0, 1.0))
        hull_area = float(cv2.contourArea(cv2.convexHull(best)))
        solidity = area / hull_area if hull_area > 0 else 0.0

        pts = best.reshape(-1, 2).astype(np.float64) + (x, y)
        t_vals = np.array([cable.position_along(px, py) for px, py in pts])
        if ref.edge_select == "first":
            t_ref = float(np.percentile(t_vals, 1))
        elif ref.edge_select == "last":
            t_ref = float(np.percentile(t_vals, 99))
        else:
            m = cv2.moments(best)
            if m["m00"] == 0:
                return ReferenceDetection(ref.key, False, method="blob", message="Degenerate blob")
            t_ref = cable.position_along(m["m10"] / m["m00"] + x, m["m01"] / m["m00"] + y)

        confidence = float(0.5 * solidity + 0.5 * uniqueness)
        det = ReferenceDetection(ref.key, True, point=cable.point_at(t_ref), t=t_ref,
                                 confidence=confidence, strength=area, uniqueness=uniqueness,
                                 support=solidity, method="blob")
        if uniqueness < self.params.min_uniqueness:
            det.valid = False
            det.message = "Several marker blobs of similar size in ROI"
        elif confidence < self.params.min_confidence:
            det.valid = False
            det.message = f"Low confidence {confidence:.2f} < {self.params.min_confidence:.2f}"
        return det
