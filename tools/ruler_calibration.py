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
    anchored: bool = False      # numbered from the 5 mm ticks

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


def _number_sequence(xs: np.ndarray, step_px: float) -> tuple[list[int], list[float]]:
    """Number sorted positions in units of ``step_px``, bridging missed marks.

    Each index is predicted from a straight line through the last marks: a
    single gap is too noisy a pitch estimate to count the marks hidden by
    glare or labels, a fit over several marks is not.
    """
    idx, pos = [0], [float(xs[0])]
    for x in xs[1:]:
        if len(idx) >= 4:
            k = min(len(idx), 20)
            slope, icpt = np.polyfit(pos[-k:], idx[-k:], 1)
            est = slope * x + icpt
        else:
            est = idx[-1] + (x - pos[-1]) / step_px
        n = round(est)
        if n <= idx[-1]:
            continue                                       # spurious, too close
        idx.append(n)
        pos.append(float(x))
    return idx, pos


def tick_lengths(gray: np.ndarray, xs: np.ndarray, band: tuple[int, int],
                 pitch_px: float, min_contrast: float = 15.0) -> np.ndarray:
    """Length in px of the dark vertical line through each tick at the band centre."""
    h = gray.shape[0]
    yc = (band[0] + band[1]) // 2
    reach = max(40, 3 * (band[1] - band[0]))
    y0, y1 = max(0, yc - reach), min(h, yc + reach)
    off = max(2, int(round(0.6 * pitch_px)))
    g = gray.astype(np.float64)
    out = []
    for x in xs:
        xi = int(round(x))
        if xi - off < 0 or xi + off >= g.shape[1]:
            out.append(0)
            continue
        line = g[y0:y1, xi - 1:xi + 2].min(axis=1)
        bg = np.maximum(g[y0:y1, xi - off], g[y0:y1, xi + off])
        dark = (bg - line) >= min_contrast
        c = yc - y0
        up = 0
        while c - up - 1 >= 0 and dark[c - up - 1]:
            up += 1
        down = 0
        while c + down < len(dark) and dark[c + down]:
            down += 1
        out.append(up + down)
    return np.asarray(out)


def fit_ticks(xs: np.ndarray, lengths: np.ndarray | None = None,
              pitch_guess_px: float | None = None) -> TickFit:
    """Number the ticks and fit index (mm) -> x with a quadratic.

    When tick ``lengths`` are given and the longer 5 mm ticks can be told
    apart, these are numbered first (in 5 mm steps, far more robust across
    gaps) and every 1 mm tick takes its number from a fit through them.
    Otherwise the 1 mm ticks are counted directly.
    """
    if len(xs) < 10:
        raise CalibrationError(f"Only {len(xs)} ticks found - check the band and x-range")
    pitch = pitch_guess_px or float(np.median(np.diff(xs)))

    anchored = False
    if lengths is not None:
        short = float(np.median(lengths[lengths > 0])) if np.any(lengths > 0) else 0.0
        long_mask = lengths >= 1.5 * short if short > 0 else np.zeros(len(xs), bool)
        if short > 0 and long_mask.sum() >= 4:
            a_idx, a_pos = _number_sequence(xs[long_mask], 5 * pitch)
            a_mm = 5.0 * np.asarray(a_idx)
            inv = np.polyfit(np.asarray(a_pos), a_mm, 2 if len(a_mm) >= 6 else 1)
            est = np.polyval(inv, xs)
            n = np.round(est)
            ok = np.abs(est - n) < 0.3
            # one tick per mm: keep the one closest to a whole millimetre
            best: dict[int, tuple[float, float]] = {}
            for e, k, x in zip(est[ok], n[ok].astype(int), xs[ok]):
                if k not in best or abs(e - k) < abs(best[k][0] - k):
                    best[k] = (float(e), float(x))
            keys = sorted(best)
            i = np.asarray(keys, dtype=np.float64)
            x = np.asarray([best[k][1] for k in keys])
            anchored = len(i) >= 10
    if not anchored:
        idx, pos = _number_sequence(xs, pitch)
        i = np.asarray(idx, dtype=np.float64)
        x = np.asarray(pos)
    i = i - i[0]                                       # index 0 = first numbered tick

    coeffs = np.polyfit(i, x, 2)
    res = x - np.polyval(coeffs, i)
    inl = np.abs(res) < 3 * max(res.std(), 1e-6)
    coeffs = np.polyfit(i[inl], x[inl], 2)
    res = x[inl] - np.polyval(coeffs, i[inl])
    lin = np.polyfit(i[inl], x[inl], 1)
    dev = float(np.abs(x[inl] - np.polyval(lin, i[inl])).max())
    return TickFit(coeffs, i[inl], x[inl], float(res.std()), dev, anchored)


def calibrate_from_ruler(gray: np.ndarray, band: tuple[int, int], x_range: tuple[int, int],
                         ticks: tuple[int, int], source: str = "") -> tuple[Calibration, TickFit]:
    xs = find_ticks(gray, band, x_range)
    pitch = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.0
    fit = fit_ticks(xs, tick_lengths(gray, xs, band, pitch) if len(xs) > 1 else None)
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
        method_note=(f"ruler mm ticks, quadratic fit of {len(fit.indices)} ticks, numbered "
                     + ("from the 5 mm ticks" if fit.anchored else "by counting")),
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
    print(f"Ticks fitted: {len(fit.indices)} over {last} mm, residual {fit.residual_std_px:.3f} px, "
          f"numbered {'from the 5 mm ticks' if fit.anchored else 'by counting (5 mm ticks not found)'}")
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
