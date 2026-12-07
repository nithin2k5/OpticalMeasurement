# OptiLength 2D – Validation Procedure

This procedure establishes the **actual** measurement capability of an
OptiLength 2D station against a calibrated reference instrument. Until it has
been completed and passed on the real station, no accuracy figure may be
stated for the system. The synthetic-image test results in `tests/` show
that the algorithms are correct. They are **not** evidence of real-world
accuracy.

Repeat the procedure after any change to camera, lens, working distance,
lighting, fixture, image-processing parameters or software version, and
whenever a recalibration shows a significant change in scale.

---

## 1. Equipment

| Item | Requirement |
|---|---|
| Reference instrument | Calibrated measuring microscope, profile projector, or vision CMM with a valid certificate. Its uncertainty should be **≤ 1/10 of the tightest tolerance band** (e.g. ≤ 0.1 mm for a ±0.5 mm tolerance). |
| Calibration plate | Checkerboard with certified square size (glass or metal, flat). Its square-size uncertainty is part of the budget. |
| Gauge (optional) | Certified length gauge for the two-point method and for scale checks. |
| Reference parts | At least **10 cables** covering the tolerance range: some near nominal, some near each limit, and at least one clearly outside each limit (for M1 and M2). |
| Records | This document's tables, or a spreadsheet. |

## 2. Preconditions

1. The station has been powered on for at least 30 minutes (thermal stability
   of camera and lights).
2. Lens focus and aperture are **locked**. Autofocus is **off**.
3. Exposure is fixed (Camera settings → Exposure). The image is not saturated
   on the cable or the background.
4. Reference ROIs are taught on the real cable (Measurement Configuration →
   Reference Regions) and edge polarities are set.
5. The software runs in **camera mode**, not IMAGE TEST MODE.

## 3. Step A – Calibration check

1. Calibrate with the plate **at the cable plane** (Recalibrate → Calibration
   plate). Write down the version, mm/px and RMS error.
2. Acceptance: RMS error ≤ 10 % of the tightest tolerance band, and the
   square-size spread is plausible (below about 1 % without a strong tilt).
3. Scale verification: place the certified gauge (or the plate rotated by 90°)
   in the measurement area. Measure its length with the reference instrument
   and as an image distance. The difference must be within the instrument
   uncertainty plus 1 px × mm/px.

## 4. Step B – Bias (accuracy) against the reference instrument

1. Number each reference part. Measure M1 and M2 on every part with the
   **reference instrument**, three times each, and use the mean as the
   reference value. Use the same definition of the reference positions
   (connector face, sleeve edge, jacket end, …) as taught in the software.
2. Measure every part **5 times** on OptiLength 2D. Remove and re-load the
   part between repetitions. Accept each result in the GUI so it is stored.
3. Export the records (Inspection History → Export CSV).
4. For each part and measurement compute:
   * mean of the 5 readings, and bias = mean − reference
   * standard deviation of the 5 readings
5. Acceptance (suggested, agree on the final limits with Quality):
   * |bias| ≤ 10 % of the tolerance band for every part
   * a linear regression of system value vs. reference value over all parts has
     a slope within 1 ± 0.002. A larger slope error indicates a scale
     (calibration) error.

| Part | Ref M1 | Mean M1 | Bias M1 | SD M1 | Ref M2 | Mean M2 | Bias M2 | SD M2 |
|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | |
| … | | | | | | | | |

## 5. Step C – Repeatability & reproducibility (Gauge R&R)

Run a standard **Type 1 study** and an **ANOVA Gauge R&R**:

* **Type 1:** one part near nominal, 25–50 repeated loads by one operator.
  Report Cg/Cgk, where Cg = 0.2·T / (6·s) and Cgk = (0.1·T − |bias|) / (3·s),
  with T the tolerance band. Typical acceptance: Cg, Cgk ≥ 1.33.
* **Gauge R&R:** 10 parts × 3 operators × 3 repetitions. Include loading and
  unloading by each operator. Typical acceptance: %GRR ≤ 10 % (≤ 30 %
  conditional) of the tolerance, and ndc ≥ 5.

Evaluate M1 and M2 **separately**. They have independent tolerances.

## 6. Step D – Attribute agreement (OK/NG decision)

Using the parts near and outside the limits, check that the overall decision
matches the reference classification for every load. Every reference-NG part
must be classified NG or ERROR, never OK. Record any missed rejects. **A
single missed reject fails the validation.**

## 7. Step E – Robustness checks

| Check | Expected behaviour |
|---|---|
| Remove a cable from the fixture | ERROR (cable not detected), no value |
| Cover one reference feature (e.g. R2) | M1 and M2 both ERROR (shared reference) |
| Cover R3 only | M1 measured, M2 ERROR, overall ERROR |
| Unplug the camera | Camera status DISCONNECTED, inspection disabled, automatic reconnect after re-plugging |
| Change camera resolution | Calibration status RESOLUTION MISMATCH, measurement blocked |
| Delete or expire the calibration | Calibration MISSING/EXPIRED, measurement blocked |
| Lighting reduced by ~30 % | Results stable within repeatability, or ERROR. Never a wrong OK. |

## 8. Report

The validation report should contain: station ID, software version (git
commit), calibration version, camera/lens/lighting description, the
configuration files used (`config/*.json`), all raw data (CSV export), the
computed statistics, the pass/fail decision and signatures. Only the figures
from this report may be quoted as the station's measurement capability.
