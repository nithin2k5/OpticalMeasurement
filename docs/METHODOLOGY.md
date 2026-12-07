# OptiLength 2D – Measurement Methodology

This document defines *what* is measured and *how*, before any GUI is built.

> **Note on the reference photograph.** The project brief refers to a machine
> photograph with red arrows marking the two measurement regions. That
> photograph was not part of the repository when this software was written,
> so no layout is hard-coded. Every reference position is a **configurable
> region of interest (ROI)** with an image-based detector. The defaults match
> the bundled *synthetic* sample images. They **must** be re-taught on the real
> machine (Measurement Configuration → Reference Regions → *Draw on image*).

## 1. Measurement definition

```
   R1                     R2                         R3
   |<-------- M1 -------->|<---------- M2 ---------->|
 ==[connector]============[sleeve]===================[conductor]==
```

| Measurement | From | To | Notes |
|---|---|---|---|
| **M1** | Reference 1 | Reference 2 | Own nominal length, upper and lower tolerance |
| **M2** | Reference 2 | Reference 3 | Own nominal length, upper and lower tolerance |

* R2 is **shared**: it is detected once and used by both measurements.
* The overall cable length is **not** measured.
* M1 and M2 are judged independently. The overall result is **OK only if
  both are OK**. If either has a measurement error, the overall result is
  **ERROR**. An error is never turned into an assumed value.

## 2. Assumptions about the fixture

1. The camera is fixed overhead, with its optical axis roughly at right
   angles to the plane the cable lies in.
2. The fixture holds the cable **straight** between R1 and R3. Distances are
   straight-line distances along the fitted cable axis. A bent cable gives
   a chord, not an arc length.
3. The cable contrasts with the background (dark cable on a light background
   by default; this can be switched to *light* in the configuration).
4. Each reference position shows up as an **intensity transition along the
   cable** (connector face, sleeve or marker edge, jacket end, …), or as a
   separate blob such as a coloured tape marker.

## 3. Processing pipeline

```
frame ─► grayscale ─► Gaussian blur ─► cable segmentation ─► cable axis
                                          (threshold/adaptive,  (contour + fitLine,
                                           morphology)           Hough fallback)
                                                                   │
        ┌──────────────────────────────────────────────────────────┘
        ▼
  for R1, R2, R3:  caliper search inside the ROI along the cable axis
                   (directional gradient profile + Canny support)  or  blob/contour
        ▼
  reference points (sub-pixel, on the cable axis) + confidence
        ▼
  calibration transform (scale or homography)  ─► millimetres
        ▼
  M1 = |W(R2) − W(R1)|,  M2 = |W(R3) − W(R2)|  ─► tolerance check ─► OK / NG / ERROR
```

### 3.1 Cable detection (`vision/cable_detector.py`)
* Binary segmentation with Otsu, adaptive or fixed thresholding (configurable).
* Morphological opening then closing removes noise and fills small gaps.
* External contours are filtered by area and by the aspect ratio of the
  minimum-area rectangle. The largest elongated contour is the cable.
* `cv2.fitLine` (Huber-robust) on the contour gives the axis point and
  direction. The direction is normalised so it points left→right (or
  top→bottom for a near-vertical cable).
* Cable thickness = 2 × median of the distance transform along the axis.
* Fallback: if no contour passes the filters, a probabilistic Hough
  transform on Canny edges estimates the axis angle. Confidence is lower and
  this is reported.
* `axis_mode = fixed` uses a configured angle instead, for fixtures where
  segmentation is unreliable.

### 3.2 Reference detection (`vision/reference_detector.py`)
**Edge (caliper) method.** This is the default.
1. Directional gradient `g = Gx·ux + Gy·uy` (Sobel), projected onto the cable
   axis `u`.
2. Only pixels inside the ROI **and** inside a band around the cable axis
   (`band_fraction` × cable thickness) are used. This keeps the outline of the
   cable from adding gradients.
3. Pixels are binned by their 1-pixel position `t` along the axis. The mean
   gradient per bin gives a 1-D edge profile.
4. The peak is picked by polarity (`rising` = dark→bright along `u`,
   `falling` = bright→dark, `any`) and selection rule (`strongest`, `first`,
   `last`). A parabola fitted to the peak and its neighbours gives the
   **sub-pixel** position.
5. Quality indicators:
   * **strength**: peak gradient in grey levels per pixel. It must be at least `min_edge_strength`.
   * **uniqueness**: `1 − second_peak/peak`, where the second peak is at least 3 px away. It must be at least `min_uniqueness`.
   * **Canny support**: the share of band cross-section pixels that carry a
     Canny edge within ±2 px of the peak.
   * **confidence** = 0.4·strength score + 0.3·uniqueness + 0.3·support. It must be at least `min_confidence`.

   If any check fails, the reference is **invalid** and the measurements that
   depend on it return an **error**. No value is substituted.

**Blob method.** For markers such as tape or paint dots:
threshold (Otsu/adaptive/fixed) inside the ROI, then morphology, then the
largest contour. The reference point is the contour's leading (`first`),
trailing (`last`) or centroid (`strongest`) position along the cable axis.

### 3.3 Pixel → millimetre conversion (`calibration/`)
* **Calibration plate (recommended).** A printed or etched checkerboard of
  known square size lies *in the cable plane*. Its corners give a
  **homography** from image pixels to plate millimetres. This corrects
  perspective (a slightly tilted camera) and sets the scale in one step. The
  RMS reprojection error in mm is stored and checked.
* **Known reference length.** The operator marks the two ends of a gauge of
  certified length. This gives a uniform scale (mm/px) only, with no
  perspective correction, so the camera must be square to the plane.
* Calibrations carry a version number and an image resolution, and are
  archived. Production measurements are **blocked** when a calibration is
  missing, out of range, older than `max_age_days`, has too high an RMS
  error, or was made at a different resolution.

## 4. Error budget and accuracy

Accuracy depends on camera resolution (mm/px), lens distortion, lighting,
focus, how straight the cable is, the height difference between the cable
and the calibration plate, and calibration quality. **No accuracy is
claimed by this software.** Accuracy has to be established on the real
station with the procedure in [`VALIDATION.md`](VALIDATION.md).

On the synthetic sample images (0.1 mm/px, noise σ≈4 grey levels) the
automated tests show sub-pixel agreement with the generated ground truth.
That shows the algorithms are correct. It is **not** a statement of
real-world accuracy.

## 5. Known limitations

* Lens distortion is not modelled. Use a low-distortion (ideally
  telecentric) lens, or keep the measured features near the image centre.
* Parallax: the cable surface must lie in the calibrated plane. A height
  offset `h` at working distance `D` scales lengths by about `D/(D−h)`.
* A single camera measures in 2D only. Cable sag or twist out of the plane
  is not detected.
* Reflective jackets or conductors may need diffuse lighting or a backlight
  to give stable edges.
