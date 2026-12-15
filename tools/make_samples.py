"""Write synthetic test images (with known geometry) for trying the application.

    python tools/make_samples.py            -> images/samples/*.png + ground_truth.csv

The parts are rendered, not photographed: use them to learn the software and
to check the pipeline end to end, not to judge accuracy on real parts. At the
synthetic scale of 0.05 mm/px, calibrate with the two-point method on
``calibration_target.png`` (marks 50 mm apart) before inspecting.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.image_processor import save_image  # noqa: E402
from tests.synthetic import Part, Scene, render  # noqa: E402

MM_PER_PX = 0.05
SIZE = (1600, 520)


def part(cap_mm: float, foam_mm: float, **kw) -> Part:
    return Part(cap_px=cap_mm / MM_PER_PX, foam_px=foam_mm / MM_PER_PX, **kw)


SAMPLES = [
    ("01_nominal", part(13.0, 16.5), Scene(size=SIZE)),
    ("02_tilted", part(13.0, 16.5), Scene(size=SIZE, angle_deg=3.0, seed=2)),
    ("03_short_cap", part(11.5, 16.5), Scene(size=SIZE, seed=3)),
    ("04_long_foam", part(13.0, 18.2), Scene(size=SIZE, seed=4)),
    ("05_grey_cap", part(13.0, 16.5, cap_level=95.0), Scene(size=SIZE, seed=5)),
    ("06_dim", part(13.0, 16.5), Scene(size=SIZE, brightness=0.6, seed=6)),
    ("07_blurred", part(13.0, 16.5), Scene(size=SIZE, blur_sigma=5.0, seed=7)),
    ("08_obstructed", part(13.0, 16.5), Scene(size=SIZE, occluders=[(1000, 150, 1250, 380, 60.0)], seed=8)),
]


def calibration_target() -> np.ndarray:
    img = np.full((SIZE[1], SIZE[0], 3), 200, np.uint8)
    y = SIZE[1] // 2
    x0 = 300
    x1 = x0 + int(round(100 / MM_PER_PX)) // 2  # 50 mm span keeps it in frame
    for x in (x0, x1):
        cv2.line(img, (x, y - 60), (x, y + 60), (20, 20, 20), 2)
    cv2.putText(img, "marks 50.00 mm apart", (x0, y - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    return img


def main() -> int:
    out = ROOT / "images" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["image,part_id,actual_cap_mm,actual_foam_mm"]
    for name, p, s in SAMPLES:
        img, _ = render(p, s)
        save_image(out / f"{name}.png", img)
        lines.append(f"{name}.png,{name},{p.cap_px * MM_PER_PX:.3f},{p.foam_px * MM_PER_PX:.3f}")
        print("wrote", out / f"{name}.png")
    save_image(out / "calibration_target.png", calibration_target())
    (out / "ground_truth.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Calibrate on calibration_target.png: click the two marks, enter 50 mm "
          f"(expected {MM_PER_PX} mm/px).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
