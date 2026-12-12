"""Two-point calibration from an image of a millimetre ruler.

The 1 mm ticks are located with sub-pixel precision in a horizontal band that
crosses the tick marks. A quadratic (tick index -> pixel x) is fitted through
them so that individual missed or spurious ticks do not matter. The fitted
positions of two ticks far apart are then used as the two calibration points.

The result is a *uniform* scale (no perspective correction). The tool reports
how far the ticks deviate from a uniform scale. That deviation, and parallax
from a ruler that does not lie in the cable plane, are NOT part of the stored
RMS value. Check the calibration with docs/VALIDATION.md.

Usage::

    python -m tools.ruler_calibration storage/samples/master/master_scale.jpg \
        --band 392 406 --x-range 250 1560 --ticks 10 280 [--dry-run]

The ruler must be roughly horizontal in the image.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

import cv2
import numpy as np

from calibration.calibrator import Calibration, CalibrationError, calibrate_two_point
from core import paths


@dataclass
class TickFit:
    coeffs: np.ndarray          # quadratic: x = c0*i^2 + c1*i + c2
    indices: np.ndarray         # tick index (mm) of each inlier tick
    positions: np.ndarray       # pixel x of each inlier tick
    residual_std_px: float
    uniform_max_dev_px: float   # worst deviation of the ticks from a straight-line fit

    def x_at(self, index: float) -> float:
        return float(np.polyval(self.coeffs, index))

    def px_per_mm_at(self, index: float) -> float:
        return float(2 * self.coeffs[0] * index + self.coeffs[1])

    @property
    def position_std_error_px(self) -> float:
        """Approximate standard error of a fitted tick position."""
        return self.residual_std_px * float(np.sqrt(3.0 / len(self.indices)))


def find_ticks(gray: np.ndarray, band: tuple[int, int], x_range: tuple[int, int],
               min_prominence: float = 8.0, min_distance: int = 3) -> np.ndarray:
    """Sub-pixel x positions of dark tick marks in rows ``band`` and columns ``x_range``."""
    y0, y1 = band
    x0, x1 = x_range
    prof = gray[y0:y1, x0:x1].astype(np.float64).mean(axis=0)
    inv = prof.max() - prof                                # ticks become peaks
    if len(inv) < 3:
        raise CalibrationError("Search region is too small")
    # Local maxima.
    cand = np.where((inv[1:-1] > inv[:-2]) & (inv[1:-1] >= inv[2:]))[0] + 1
    # Prominence (as in scipy.signal.peak_prominences): on each side, the
    # minimum up to the next higher sample or the edge; the base is the
    # higher of the two minima.
    keep = []
    for p in cand:
        higher_left = np.where(inv[:p] > inv[p])[0]
        higher_right = np.where(inv[p + 1:] > inv[p])[0]
        lo = higher_left[-1] if len(higher_left) else 0
        hi = p + 1 + higher_right[0] if len(higher_right) else len(inv) - 1
        base = max(inv[lo:p + 1].min(), inv[p:hi + 1].min())
        if inv[p] - base >= min_prominence:
            keep.append(p)
    # Enforce a minimum distance, keeping the stronger peak.
    peaks: list[int] = []
    for p in keep:
        if peaks and p - peaks[-1] < min_distance:
            if inv[p] > inv[peaks[-1]]:
                peaks[-1] = p
            continue
        peaks.append(p)
    xs = []
    for p in peaks:
        a, b, c = inv[p - 1], inv[p], inv[p + 1]
        den = a - 2 * b + c
        xs.append(x0 + p + (0.5 * (a - c) / den if den != 0 else 0.0))
    return np.asarray(xs)


def fit_ticks(xs: np.ndarray, pitch_guess_px: float | None = None) -> TickFit:
    """Number the ticks (bridging missed ones) and fit index -> x with a quadratic."""
    if len(xs) < 10:
        raise CalibrationError(f"Only {len(xs)} ticks found - check the band and x-range")
    pitch = pitch_guess_px or float(np.median(np.diff(xs)))
    idx, pos = [0], [float(xs[0])]
    for x in xs[1:]:
        gap = x - pos[-1]
        n = round(gap / pitch)
        if n < 1:
            continue                                       # spurious, too close
        if n == 1:
            pitch = 0.8 * pitch + 0.2 * gap                # follow a slowly changing pitch
        idx.append(idx[-1] + n)
        pos.append(float(x))
    i = np.asarray(idx, dtype=np.float64)
    x = np.asarray(pos)
    coeffs = np.polyfit(i, x, 2)
    res = x - np.polyval(coeffs, i)
    inl = np.abs(res) < 3 * max(res.std(), 1e-6)
    coeffs = np.polyfit(i[inl], x[inl], 2)
    res = x[inl] - np.polyval(coeffs, i[inl])
    lin = np.polyfit(i[inl], x[inl], 1)
    dev = float(np.abs(x[inl] - np.polyval(lin, i[inl])).max())
    return TickFit(coeffs, i[inl], x[inl], float(res.std()), dev)


def calibrate_from_ruler(gray: np.ndarray, band: tuple[int, int], x_range: tuple[int, int],
                         ticks: tuple[int, int], source: str = "") -> tuple[Calibration, TickFit]:
    xs = find_ticks(gray, band, x_range)
    fit = fit_ticks(xs)
    i1, i2 = ticks
    last = int(fit.indices[-1])
    if not (0 <= i1 < i2 <= last):
        raise CalibrationError(f"Ticks {i1}, {i2} outside the detected range 0..{last}")
    yc = (band[0] + band[1] - 1) / 2.0
    p1, p2 = (fit.x_at(i1), yc), (fit.x_at(i2), yc)
    h, w = gray.shape[:2]
    cal = calibrate_two_point(p1, p2, float(i2 - i1), (w, h),
                              point_uncertainty_px=max(fit.position_std_error_px, 0.1))
    cal.details.update(
        source_image=source,
        method_note=f"ruler mm ticks, quadratic fit of {len(fit.indices)} ticks",
        tick_fit_resid_px=fit.residual_std_px,
        local_px_per_mm_first=fit.px_per_mm_at(0),
        local_px_per_mm_last=fit.px_per_mm_at(last),
        uniform_scale_max_dev_px=fit.uniform_max_dev_px,
    )
    return cal, fit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Two-point calibration from a millimetre ruler image.")
    ap.add_argument("image", help="image of the ruler (same resolution as the inspection images)")
    ap.add_argument("--band", nargs=2, type=int, metavar=("Y0", "Y1"), required=True,
                    help="image rows that cross the 1 mm tick marks")
    ap.add_argument("--x-range", nargs=2, type=int, metavar=("X0", "X1"), required=True,
                    help="image columns covering the ruler scale")
    ap.add_argument("--ticks", nargs=2, type=int, metavar=("I1", "I2"), default=(10, 280),
                    help="tick indices (mm from the first detected tick) used as the two points")
    ap.add_argument("--dry-run", action="store_true", help="compute and print, do not save")
    args = ap.parse_args(argv)

    img = cv2.imread(str(paths.resolve(args.image)), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Cannot read image {args.image}", file=sys.stderr)
        return 2
    try:
        cal, fit = calibrate_from_ruler(img, tuple(args.band), tuple(args.x_range),
                                        tuple(args.ticks), source=args.image)
    except CalibrationError as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        return 1

    last = int(fit.indices[-1])
    print(f"Ticks fitted: {len(fit.indices)} over {last} mm, residual {fit.residual_std_px:.3f} px")
    print(f"Local scale: {fit.px_per_mm_at(0):.3f} px/mm (first) -> {fit.px_per_mm_at(last):.3f} px/mm (last)")
    print(f"Max deviation from a uniform scale: {fit.uniform_max_dev_px:.2f} px "
          f"({fit.uniform_max_dev_px * cal.mm_per_px:.2f} mm)")
    print(f"Scale: {cal.mm_per_px:.6f} mm/px from {cal.details['p1']} -> {cal.details['p2']}")

    if args.dry_run:
        print("Dry run - nothing saved.")
        return 0

    from calibration.calibration_manager import CalibrationLimits, CalibrationManager

    with open(paths.SETTINGS_FILE, "r", encoding="utf-8") as fh:
        settings = json.load(fh)["calibration"]
    mgr = CalibrationManager(settings["file"], settings["history_dir"],
                             CalibrationLimits.from_settings(settings))
    mgr.save(cal)
    status = mgr.status(cal.image_size)
    print(f"Saved calibration v{cal.version}: {status.state.value} - {status.message}")
    return 0 if status.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
