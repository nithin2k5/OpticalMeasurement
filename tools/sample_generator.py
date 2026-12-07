"""Synthetic test-image generator for the image-testing mode and the test suite.

THESE IMAGES ARE SYNTHETIC. They let the pipeline be developed and checked
against an exact ground truth when no camera is available. Every image is
stamped "SYNTHETIC TEST IMAGE" and must never be used as evidence of
real-world accuracy.

Scene (default scale 0.1 mm/px, 1920x1080):

    [metal connector] = = dark jacket = = [sleeve] = = jacket = = [copper conductor]
                     R1                   R2                      R3

* R1: connector face  (bright metal → dark jacket : falling edge, left→right)
* R2: sleeve start    (dark jacket → grey sleeve  : rising edge)
* R3: jacket end      (dark jacket → copper        : rising edge)

Usage::

    python -m tools.sample_generator            # writes storage/samples/*.png
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

SYNTHETIC_LABEL = "SYNTHETIC TEST IMAGE - NOT PRODUCTION DATA"


@dataclass
class CableScene:
    width: int = 1920
    height: int = 1080
    mm_per_px: float = 0.1
    r1_mm: float = 30.0            # connector face position
    m1_mm: float = 80.0            # R1 -> R2
    m2_mm: float = 60.0            # R2 -> R3
    angle_deg: float = 0.0         # cable rotation about the image centre
    centre_y: float = 540.0
    cable_thickness_px: float = 60.0
    noise_sigma: float = 4.0
    blur_sigma: float = 1.2
    seed: int = 0
    background: int = 215
    jacket: int = 45
    sleeve: int = 100
    connector: int = 165
    copper: int = 175
    sleeve_length_mm: float = 15.0
    remove_reference: str = ""     # "R1"/"R2"/"R3": omit that feature (negative tests)

    @property
    def r2_mm(self) -> float:
        return self.r1_mm + self.m1_mm

    @property
    def r3_mm(self) -> float:
        return self.r2_mm + self.m2_mm


def _cable_coords(scene: CableScene, ox: float, oy: float) -> tuple[np.ndarray, np.ndarray]:
    """Cable-frame coordinates (u along the cable, v across) of sub-sample points.

    ``u`` is the image x-coordinate before rotation about (width/2, centre_y),
    so feature positions can be given in un-rotated pixels. Pixel centres are at
    integer coordinates; (ox, oy) is the sub-sample offset inside the pixel.
    """
    ys, xs = np.mgrid[0:scene.height, 0:scene.width].astype(np.float32)
    a = math.radians(scene.angle_deg)
    dx = xs + ox - scene.width / 2.0
    dy = ys + oy - scene.centre_y
    u = scene.width / 2.0 + dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return u, v


def render_cable(scene: CableScene, supersample: int = 4) -> tuple[np.ndarray, dict]:
    """Render a synthetic cable image. Returns (BGR image, ground-truth dict).

    Pixel values are the exact average of ``supersample``² point samples per
    pixel (area coverage), so feature edges carry no rendering bias.
    """
    s = supersample
    px = 1.0 / scene.mm_per_px
    x_r1, x_r2, x_r3 = scene.r1_mm * px, scene.r2_mm * px, scene.r3_mm * px
    half = scene.cable_thickness_px / 2.0
    sleeve_end = x_r2 + scene.sleeve_length_mm * px
    acc = np.zeros((scene.height, scene.width), dtype=np.float32)

    for i in range(s):
        for j in range(s):
            u, v = _cable_coords(scene, (j + 0.5) / s - 0.5, (i + 0.5) / s - 0.5)
            av = np.abs(v)
            val = np.full(u.shape, scene.background, dtype=np.float32)
            # Painter's order: jacket, conductor, sleeve, connector.
            val[(av <= half) & (u >= x_r1) & (u < x_r3)] = scene.jacket
            tail = (u >= x_r3) & (u < x_r3 + 120)
            if scene.remove_reference == "R3":
                val[tail & (av <= half)] = scene.jacket
            else:
                val[tail & (av <= half * 0.6)] = scene.copper
            if scene.remove_reference != "R2":
                val[(av <= half) & (u >= x_r2) & (u < sleeve_end)] = scene.sleeve
            head = (u >= x_r1 - 150) & (u < x_r1)
            if scene.remove_reference == "R1":
                val[head & (av <= half)] = scene.jacket
            else:
                val[head & (av <= half * 2.2)] = scene.connector
            acc += val
    img = np.clip(np.round(acc / (s * s)), 0, 255).astype(np.uint8)

    if scene.blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), scene.blur_sigma)
    if scene.noise_sigma > 0:
        rng = np.random.default_rng(scene.seed)
        img = np.clip(img.astype(np.float32) + rng.normal(0, scene.noise_sigma, img.shape), 0, 255)
        img = img.astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.putText(bgr, SYNTHETIC_LABEL, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2, cv2.LINE_AA)

    def to_img(x: float) -> list[float]:
        a = math.radians(scene.angle_deg)
        dx = x - scene.width / 2.0
        return [scene.width / 2.0 + dx * math.cos(a), scene.centre_y + dx * math.sin(a)]

    truth = {"scene": asdict(scene), "m1_mm": scene.m1_mm, "m2_mm": scene.m2_mm,
             "R1_px": to_img(x_r1), "R2_px": to_img(x_r2), "R3_px": to_img(x_r3)}
    return bgr, truth


def render_checkerboard(width: int = 1920, height: int = 1080, cols: int = 9, rows: int = 6,
                        square_px: float = 100.0, origin: tuple[float, float] = (460.0, 190.0),
                        homography: np.ndarray | None = None, noise_sigma: float = 2.0,
                        seed: int = 0) -> np.ndarray:
    """Render a checkerboard with ``cols``x``rows`` inner corners (optionally warped)."""
    img = np.full((height, width), 230, dtype=np.uint8)
    ox, oy = origin
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x0, y0 = ox + c * square_px, oy + r * square_px
                cv2.rectangle(img, (int(round(x0)), int(round(y0))),
                              (int(round(x0 + square_px)) - 1, int(round(y0 + square_px)) - 1), 20, -1)
    if homography is not None:
        img = cv2.warpPerspective(img, homography, (width, height), flags=cv2.INTER_LINEAR,
                                  borderValue=230)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise_sigma, img.shape), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.putText(bgr, SYNTHETIC_LABEL, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2, cv2.LINE_AA)
    return bgr


SAMPLE_SET = [
    ("sample_01_ok_nominal", CableScene(seed=1)),
    ("sample_02_ok_rotated", CableScene(angle_deg=1.5, seed=2)),
    ("sample_03_ok_within_tol", CableScene(m1_mm=80.3, m2_mm=59.7, seed=3)),
    ("sample_04_ng_m1_long", CableScene(m1_mm=81.2, seed=4)),
    ("sample_05_ng_m2_short", CableScene(m2_mm=58.9, seed=5)),
    ("sample_06_ng_both", CableScene(m1_mm=79.0, m2_mm=61.0, angle_deg=-1.0, seed=6)),
    ("sample_07_error_missing_r2", CableScene(remove_reference="R2", seed=7)),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SYNTHETIC OptiLength 2D test images.")
    parser.add_argument("--out", default="storage/samples", help="output directory")
    args = parser.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = Path(__file__).resolve().parent.parent / out
    out.mkdir(parents=True, exist_ok=True)
    truth_all = {}
    for name, scene in SAMPLE_SET:
        img, truth = render_cable(scene)
        cv2.imwrite(str(out / f"{name}.png"), img)
        truth_all[name] = truth
        print(f"wrote {name}.png  (M1={scene.m1_mm} mm, M2={scene.m2_mm} mm)")
    cal_dir = out / "calibration"
    cal_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(cal_dir / "checkerboard_9x6_10mm.png"), render_checkerboard())
    (out / "ground_truth.json").write_text(json.dumps(truth_all, indent=2), encoding="utf-8")
    print(f"wrote calibration/checkerboard_9x6_10mm.png (10 mm squares, 0.1 mm/px) and ground_truth.json -> {out}")


if __name__ == "__main__":
    main()
