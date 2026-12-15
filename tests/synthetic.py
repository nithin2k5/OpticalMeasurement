"""Render synthetic cap/foam components with exact ground truth.

Used by the tests and by ``tools/make_samples.py``. The part is drawn like the
reference photo: a thin inner wire, a cap, a black conduit, a textured foam
sleeve and the conduit continuing, over a cluttered metal background, with
cylinder shading, optical blur and sensor noise. It is rendered at 4x and
area-downsampled, so edges are anti-aliased and boundary positions are exact
to well below a pixel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Part:
    cap_px: float = 260.0  # A: P1 -> P2 (cap + conduit up to the foam)
    foam_px: float = 330.0  # B: P2 -> P3
    cap_section_px: float = 90.0  # length of the thick cap itself (from P1)
    r_wire: float = 1.5
    r_cap: float = 13.0
    r_conduit: float = 8.0
    r_foam: float = 18.0
    cap_level: float = 215.0  # light grey, like the reference photo's cap
    conduit_level: float = 28.0
    foam_level: float = 95.0
    foam_texture: float = 28.0
    wire_level: float = 45.0


@dataclass
class Scene:
    size: tuple[int, int] = (1600, 520)  # w, h
    angle_deg: float = 0.0
    center: tuple[float, float] = (800.0, 260.0)  # where the middle of P1..P3 lies
    background_level: float = 170.0
    clutter: bool = True
    occluders: list[tuple[int, int, int, int, float]] = field(default_factory=list)  # x0,y0,x1,y1,level
    brightness: float = 1.0
    blur_sigma: float = 0.8
    noise_sigma: float = 2.5
    seed: int = 1


def render(part: Part = Part(), scene: Scene = Scene()) -> tuple[np.ndarray, dict]:
    ss = 4
    rng = np.random.default_rng(scene.seed)
    w, h = scene.size
    W, H = w * ss, h * ss
    a = math.radians(scene.angle_deg)
    u = np.array([math.cos(a), math.sin(a)])
    n = np.array([-u[1], u[0]])
    total = part.cap_px + part.foam_px
    c = np.asarray(scene.center, float)
    p1 = c - u * total / 2
    p2 = p1 + u * part.cap_px
    p3 = p2 + u * part.foam_px

    # background: smooth gradient + low-frequency blotches + clutter blocks
    # Sub-sample centres, so that output pixel k is centred on coordinate k
    # (OpenCV convention) after area downsampling.
    yy, xx = (np.mgrid[0:H, 0:W].astype(np.float32) + 0.5) / ss - 0.5
    bg = scene.background_level + 15 * (xx / w - 0.5) - 10 * (yy / h - 0.5)
    blot = cv2.resize(rng.normal(0, 10, (h // 20 + 2, w // 20 + 2)).astype(np.float32), (W, H),
                      interpolation=cv2.INTER_CUBIC)
    bg = bg + blot
    if scene.clutter:
        for _ in range(10):
            x0, y0 = rng.integers(0, w - 60), rng.integers(0, h - 40)
            bw, bh = rng.integers(30, 160), rng.integers(20, 120)
            # keep clutter away from the part's axis band
            d = abs((np.array([x0 + bw / 2, y0 + bh / 2]) - c) @ n)
            if d < part.r_foam * 2.2 + bh / 2:
                continue
            bg[y0 * ss:(y0 + bh) * ss, x0 * ss:(x0 + bw) * ss] = rng.uniform(70, 220)
    img = bg

    # the part, in axis coordinates
    X = xx - p1[0]
    Y = yy - p1[1]
    s = X * u[0] + Y * u[1]
    t = X * n[0] + Y * n[1]
    cap_end = part.cap_section_px
    conds = [s < 0, s < cap_end, s < part.cap_px, s < part.cap_px + part.foam_px]
    radius = np.select(conds, [part.r_wire, part.r_cap, part.r_conduit, part.r_foam], part.r_conduit)
    level = np.select(conds, [part.wire_level, part.cap_level, part.conduit_level, part.foam_level],
                      part.conduit_level).astype(np.float32)
    inside = np.abs(t) <= radius
    shade = 0.7 + 0.3 * np.sqrt(np.clip(1 - (t / np.maximum(radius, 1e-3)) ** 2, 0, 1))
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), ss * 0.8)
    tex = tex / (tex.std() + 1e-6) * part.foam_texture
    is_foam = (s >= part.cap_px) & (s < part.cap_px + part.foam_px)
    part_img = level * shade + np.where(is_foam, tex, 0)
    img = np.where(inside, part_img, img)

    for x0, y0, x1, y1, lvl in scene.occluders:
        img[y0 * ss:y1 * ss, x0 * ss:x1 * ss] = lvl

    img = cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    if scene.blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), scene.blur_sigma)
    img = img * scene.brightness + rng.normal(0, scene.noise_sigma, img.shape)
    gray = np.clip(img, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    truth = {"P1": p1, "P2": p2, "P3": p3, "A_px": part.cap_px, "B_px": part.foam_px, "u": u, "n": n}
    return bgr, truth
