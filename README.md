# OptiLength 2D

**Dual-zone optical cable length measurement and inspection system**

OptiLength 2D measures two sections of an electrical cable with a fixed
overhead camera and judges each against its own tolerance:

| | From → To | Result |
|---|---|---|
| **M1** | Reference 1 → Reference 2 | length in mm, deviation, OK/NG |
| **M2** | Reference 2 → Reference 3 | length in mm, deviation, OK/NG |

Reference 2 is shared by both measurements. The overall cable length is not
measured. The overall result is **OK only when M1 and M2 are both OK**. If a
reference position cannot be detected reliably, the result is **ERROR** and
no value is substituted.

Built with Python 3.11+, Tkinter/ttk, OpenCV, NumPy and SQLite.

> **Accuracy statement.** This software does not claim any measurement
> accuracy. Accuracy depends on the camera, lens, lighting, fixture and
> calibration of each station. It must be established with the procedure in
> [`docs/VALIDATION.md`](docs/VALIDATION.md).

---

## Contents
1. [Installation](#installation)
2. [Quick start (image test mode)](#quick-start-image-test-mode)
3. [Running with a camera](#running-with-a-camera)
4. [Operating the dashboard](#operating-the-dashboard)
5. [Calibration](#calibration)
6. [Measurement configuration](#measurement-configuration)
7. [Inspection history & reports](#inspection-history--reports)
8. [Architecture](#architecture)
9. [Testing](#testing)
10. [Limitations](#limitations)

---

## Installation

Requirements: Python **3.11 or newer** with Tk (included in the python.org
Windows/macOS installers; on Debian/Ubuntu run `sudo apt install python3-tk`).

```bash
git clone <repository-url> OptiLength2D
cd OptiLength2D
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start (image test mode)

Without a camera, the application can replay still images. This is the
clearly labelled **IMAGE TEST MODE**.

```bash
# 1. Generate SYNTHETIC sample images (cable scenes + a calibration plate)
python -m tools.sample_generator

# 2. Start the application in image test mode
python main.py --test-mode
```

3. Click **Recalibrate**, then **Load image file…**, and select
   `storage/samples/calibration/checkerboard_9x6_10mm.png`. Click **Detect plate
   & compute**, then **Save as new calibration**.
4. Click **START INSPECTION** (or press F5). Step through the samples with
   **◀ Prev / Next ▶**. They include OK, NG and missing-reference (ERROR)
   cases.

Synthetic images are stamped *SYNTHETIC TEST IMAGE*. Results from test mode
are stored with source `IMAGE_TEST` and must not be used as production
records.

## Running with a camera

```bash
python main.py --camera 0        # this session only
```

To make it permanent, open **Camera Settings** and set *Image source* =
`camera`, the device index, the resolution, the frame rate and a fixed
exposure. Any USB/GigE camera that OpenCV `VideoCapture` can open will work
(choose the `dshow`/`msmf` backend on Windows, `v4l2` on Linux).
Recommendations:

* Turn autofocus **off** and use a fixed, locked lens.
* Use diffuse or back lighting with constant intensity.
* Mount the camera square to the cable plane. Use plate calibration to
  correct any remaining tilt.

The camera runs on its own thread. If it is unplugged, the status turns
**DISCONNECTED**, inspection is disabled, and the software reconnects
automatically when the camera comes back.

## Operating the dashboard

| Element | Function |
|---|---|
| **Camera / Calibration chips** | Live status (green OK, yellow warning/test mode, red fault) |
| **Live Camera** tab | Live preview with the taught reference ROIs |
| **Inspection View** tab | Overlay: detected cable, R1–R3 with confidence, M1 (orange) and M2 (blue) dimension lines |
| **START INSPECTION** (F5) | Takes a *fresh* frame (never a cached one) and measures it |
| **Accept (Enter) / Reject (Esc)** | Operator review of the overlay before the result is stored (can be turned off) |
| **Capture Image** (F8) | Saves the raw frame to `storage/captures/` |
| **Recalibrate / Camera Settings / Measurement Configuration** | PIN-protected setup dialogs |
| **Inspection History** | Search, view images, export CSV |

Status colours: **green** = OK, **red** = NG, **yellow** = processing, warning
or measurement error, **grey** = not measured.

When an inspection starts, the result panels switch to *processing*, so an
earlier result is never shown as a new one. Results that arrive after the
configuration or calibration changed are discarded.

## Calibration

Production measurements are **blocked** until a valid calibration exists.

* **Calibration plate (recommended).** A checkerboard of certified square size
  lying *in the cable plane*. A homography corrects perspective, and the RMS
  error is checked against a limit.
* **Known reference length.** Click both ends of a certified gauge. This gives
  a uniform scale only.
* **Millimetre ruler image (command line).** `tools/ruler_calibration.py`
  finds the 1 mm ticks in a band across the ruler and saves a two-point
  calibration from two fitted ticks. Like the known-length method, this gives
  a uniform scale only. It also reports how far the image deviates from a
  uniform scale:

  ```bash
  python -m tools.ruler_calibration storage/samples/master/master_scale.jpg \
      --band 392 406 --x-range 250 1560 --ticks 10 280 --dry-run
  ```

Every saved calibration gets a new **version number** and is archived in
`config/calibration_history/`. Each inspection record stores the calibration
version it used. A calibration becomes invalid when it is older than the
configured maximum age, when its error is too large, when its scale is
implausible, or when the camera resolution changes. **Recalibrate after
any change to the camera position, lens or focus.**

## Measurement configuration

`config/measurement_config.json` is edited through **Measurement Configuration**:

* **Tolerances:** M1/M2 nominal length, upper (+) and lower (−) tolerance (in mm, both entered as positive values).
* **Reference Regions:** a ROI for each reference. Teach it by dragging on a
  live image. Set the detection method (`edge` caliper or `blob` marker), the
  edge polarity (`rising` = dark→bright, `falling` = bright→dark, read along
  the cable) and the selection (`strongest`/`first`/`last`).
* **Image Processing:** blur, threshold mode (Otsu/adaptive/fixed), morphology, Canny, cable polarity, axis mode and the quality thresholds (minimum edge strength, uniqueness, confidence).
* **Camera, Calibration, Inspection & Security:** camera parameters, calibration limits, operator review, and the configuration PIN.

All inputs are validated, and nothing is saved while any field is invalid.
Set a configuration PIN under *Inspection & Security* (none is set by default,
and the dialog warns about it).

## Inspection history & reports

Every stored inspection is written to SQLite (`storage/inspections.db`). The
record holds the ID, timestamp, M1/M2 values, statuses and deviations, the
tolerances in force, the overall result, the calibration version, a camera
configuration snapshot, the image path, the operator decision and any error
message. The raw image and the overlay are saved under
`storage/captures/YYYYMMDD/`.

The **Inspection History** window filters by date range, result and decision,
shows the yield, opens the stored image, and exports to **CSV**
(`storage/reports/`, Excel-compatible UTF-8). The application log is
`storage/logs/optilength.log` (rotating).

## Architecture

```
main.py                      entry point, CLI overrides
app/                         Tkinter GUI (presentation only)
  dashboard.py               main window, threading, workflow
  camera_view.py             scalable image canvas (view / point pick / ROI drag)
  widgets.py                 status chips, measurement & overall panels
  configuration.py           PIN-protected configuration dialog
  calibration_view.py        calibration dialog
  history_view.py            history, filtering, CSV export
  styles.py                  industrial ttk theme
vision/                      computer vision (no GUI code)
  camera.py                  camera / image-file sources, threaded acquisition
  image_processor.py         gray, blur, threshold, morphology, Canny, Sobel
  cable_detector.py          cable segmentation, axis (fitLine / Hough fallback)
  reference_detector.py      sub-pixel caliper & blob reference detection
  measurement_engine.py      M1/M2, tolerances, OK/NG/ERROR classification
  visualization.py           inspection overlays
calibration/
  calibrator.py              checkerboard homography, two-point scale
  calibration_manager.py     persistence, versioning, validity rules
database/
  models.py, db_manager.py   SQLite schema and access layer
  report_exporter.py         CSV export
core/
  config_manager.py          JSON config loading, validation, atomic save
  inspection_service.py      workflow orchestration (frame → result → storage)
  logging_setup.py, security.py, paths.py
tools/sample_generator.py    SYNTHETIC test images with exact ground truth
docs/                        METHODOLOGY.md, VALIDATION.md
tests/                       pytest suite
```

The measurement method is described in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Testing

```bash
python -m pytest
```

The suite covers pixel→mm conversion (scale and homography), M1 and M2
calculation, independent tolerance evaluation, overall classification,
calibration algorithms and validity rules, cable and reference detection
(including invalid and ambiguous references), camera connection and
disconnection, database records, CSV generation, configuration validation and
dashboard behaviour (calibration gate, operator review, stale results).
Detection tests run on synthetic images with exact ground truth. The GUI
tests are skipped automatically when no display is available.

## Limitations

* Measurements are 2D straight-line distances along the fitted cable axis.
  The fixture must hold the cable straight and flat.
* Lens distortion is not modelled, and parallax between the cable surface and
  the calibration plane is not compensated. See `docs/METHODOLOGY.md`.
* The default ROIs match the synthetic samples. The reference photograph of
  the target machine was not available during development, so ROIs,
  polarities and thresholds **must be taught on the real station**.
* The configuration PIN is a station-level barrier, not a user management
  system.
* Accuracy has not been validated on physical hardware. See
  `docs/VALIDATION.md`.

## License

MIT, see [LICENSE](LICENSE).
