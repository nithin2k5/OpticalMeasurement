# Foam & Cap Measurement System

Desktop machine-vision application that measures two lengths on a cylindrical
cable part from a fixed camera or an uploaded photo:

| | Measurement | From → to | Drawn as |
|---|---|---|---|
| **A** | Cap length | P1 (cap tip) → P2 (cap/foam junction) | yellow line |
| **B** | Foam length | P2 → P3 (foam end) | red line |

P1, P2 and P3 are marked in green on the image. Each length is checked against
its limits; the part is **PASS** when both pass, **FAIL** when either fails, and
**INVALID** when the image, the detection or the calibration cannot support a
measurement. An INVALID result never shows a length and can never be stored as
PASS (enforced in code and by the database schema).

Python · OpenCV · NumPy · CustomTkinter · Pillow · pandas · SQLite.
Runs on Windows and macOS (and Linux).

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Python 3.11 or newer. On macOS, grant the terminal (or the packaged app) camera
access in System Settings → Privacy & Security → Camera.

## First-time setup (in this order)

1. **Camera** – *Settings → Camera*: camera index (*Detect cameras* lists them),
   resolution, exposure. Measurements and calibration belong to one resolution.
2. **Lens distortion** (recommended) – *Calibration → Lens*: 10–20 photos of a
   printed chessboard in different positions and tilts covering the whole frame,
   taken with the inspection camera at the inspection resolution.
3. **Pixel-to-mm scale** – *Calibration*, one of:
   * **Two points**: click two points a known distance apart (gauge block,
     reference part), type the distance. `mm_per_pixel = known_mm / pixel_distance`.
   * **Ruler**: click the start and end of a span along a ruler's graduations;
     the ticks between them are detected (green marks) and their spacing gives
     the scale. Adjust the points and detect again if a tick is missed.
   * **Chessboard**: a chessboard lying in the measurement plane gives a full
     plane mapping, which also corrects perspective when the camera is not
     exactly square to the part.

   **The reference must lie in the plane of the part's axis.** A reference that
   is nearer to or farther from the camera has a different mm/px; a single
   ratio is only correct on the plane where it was measured.
4. **Region of interest** – on the *Inspection* screen load an image, press
   **Set ROI** and drag a rectangle around the cap, the foam and some conduit
   *after* the foam (the conduit after the foam is used to confirm the foam's end).
5. **Teach the caps** (recommended) – *Calibration → Cap*: load an inspection
   image, press *Draw box around the cap* and drag a box tightly around the
   cap, starting exactly at its tip; *Add taught cap*. Teach one cap of every
   cap design in use (each is added to the list); every inspection searches
   the image for all of them, which works even when the cap sits among
   fixture blocks and when the part moves or turns a little. Caps are
   recognised by their shape, not their colour, so one taught cap also finds
   the same design in other colours. A cap of a design not taught is usually
   reported as "cap not found"; teach it. Teach again after the camera
   position or zoom changes (*Forget all taught caps*, or *Remove last taught
   cap* for a wrong one). Caps taught before colour support are still matched
   by grey level; teach them again to find other colours.
   Without a taught cap the cap is found from the cable's thickness alone,
   which needs a tight ROI.
6. **Orientation** – *Settings → Detection → Cap → foam direction*: 0° when the
   cap is on the left of the foam, 180° when it is on the right.
7. **Tolerances** – *Settings → Tolerances*: min/max for A and B. Until they are
   set, results are INVALID rather than an unchecked PASS.

## Operation

**Image Upload**: *Browse Image…* (JPG, JPEG, PNG, BMP). With *Process uploads
immediately* on (default) it is measured at once, otherwise press *Process Image*.
Browse again to replace it.

**Live Camera**: *Connect* shows the video. *Capture & Inspect* (or the space
bar) measures the current frame. *Start Inspection* enables the configured
trigger (*Settings → Inspection*):

* `manual` – only on *Capture* / space;
* `interval` – one inspection every N seconds;
* `motion` – one inspection per part: after the scene moves (part exchanged)
  and then stays still for the configured number of frames.

Only triggered inspections are saved, never every video frame. A lost camera is
reported in the header and reconnected automatically.

Both modes run the same pipeline. Results, confidence and messages appear on
the right; *Original / Annotated* switches the view. Mouse wheel zooms, right-
or middle-drag pans, double-click fits.

**Manual correction**: when a boundary is wrong or detection failed, press
*Manual Correction*, drag P1/P2/P3 (or click them in order if none were found)
and watch A and B update. Points are projected onto the component axis.
*Accept* stores the corrected measurement over the original record (flagged as
manual); *Reject* discards it. The original image is never modified.

**History**: search by date range, filter PASS/FAIL/INVALID, export the listed
inspections to CSV or Excel (with a summary sheet), open the saved original or
annotated image (double-click a row).

Headless use, same settings and calibration:

```bash
python main.py inspect part1.png part2.png          # print results, exit code 0 = all PASS
python main.py inspect part1.png --save             # also record in the history
```

## How the measurement works

All processing is in `core/` and is independent of the GUI.

1. **Preprocessing** (`image_processor.py`): lens-distortion correction, light
   noise reduction, optional lighting normalisation, CLAHE contrast enhancement,
   greyscale / LAB / HSV conversions.
2. **Axis** (`component_detector.py`): a cylinder seen from the side has two
   silhouette edges symmetric about its axis with opposite gradient signs.
   Every point is scored as the midpoint of such an edge pair; a line search
   over the allowed tilt range finds the straight line best supported along its
   length, refined by a robust fit at full resolution. Parts tilted beyond the
   limit, or with too little visible silhouette, are rejected.
3. **Profiles** (`boundary_detector.py`): the image is resampled into a straight
   strip along the axis. For every position along it: silhouette half-width,
   edge strength, surface texture (|Laplacian|), lightness and chroma.
4. **Foam, P2–P3** (`foam_detector.py`): the foam is markedly thicker than the
   conduit it sits on and usually textured. The conduit's width is the
   thinnest width level that a substantial stretch of conduit of that width
   follows the foam (ten half-widths, or most of the rest of the ROI): a
   level thinner than the conduit finds "conduit" only in scraps at fixture
   edges and takes the conduit itself for foam. Candidates are ranked by
   conduit on both sides, then by strength. A foam end moves inwards past a
   stretch measuring conduit width near it (a dark gap between fixture blocks
   looks thick for a few columns) and past a part whose centre-line lightness
   differs from the foam's by over 25 L\* where the width is not the foam's
   (black conduit before a white fixture bar, next to a light foam). With a
   located cap, the foam is the first one after the cap; if cap and foam have
   merged into one thick stretch, it is cut at the cap's tail.
5. **Cap, P1** (`cap_reference.py`, `cap_detector.py`): with a taught cap,
   the image is searched for it (normalised correlation over small rotations
   and sizes) by its outline: unsigned colour-edge strength in L\*a\*b\*,
   log-scaled to the image's edge noise, so neither the cap's colour nor
   brightness changes matter. Edges across the cable (tip, collars) weigh more
   than the long edges, which carry the cylinder's colour-dependent highlights.
   With several taught caps, all are matched (sharing the search work) and
   tried from the best score down; the first from which a cap thicker than
   the conduit (over at least a fifth of it) and a foam after it can be
   measured is used: a taught cap of another design can fit a foam end well.
   The match anchors the centre
   line, the measured foam is the first one after the cap, and P1 is refined on
   the tip's end face. A weak match, or a matched section no thicker than the
   conduit, is "cap not found" (INVALID). Without a
   taught cap: from the foam back towards the cap, the
   visible chain is followed (bridging short stretches with no contrast, e.g. a
   fixture crossing in front); the cap is the outermost thick section on it.
   Where the cap's outline fades into the background, the tip is reported as
   ambiguous instead of guessing.
6. **Sub-pixel boundaries**: each boundary is located on the end face itself –
   the peak of the along-axis gradient in the band between the thin and thick
   radii, measured on the *linear* greyscale image (tone mapping shifts edges).
   Upper and lower halves are located separately and averaged, so a face cut
   at a slant is measured at its middle.
7. **Validation** (`image_validator.py`, `measurement_engine.py`): order
   P1 < P2 < P3, minimum lengths, not touching the ROI edge, hidden fraction,
   conduit visible after the foam (otherwise the foam end may be obstructed),
   blur (silhouette edge width in px), exposure, confidence threshold,
   calibration present and made at the image's resolution.
8. **Millimetres**: distance between the points × mm/px, or through the plane
   homography for chessboard calibration.

Every threshold is in *Settings → Detection*. Nothing uses fixed pixel positions.

## Accuracy validation

No accuracy is claimed until it has been measured on real parts.

1. Measure a set of parts with a calibrated instrument (caliper, height gauge,
   measuring microscope). Cover short/long caps and foams, and capture each part
   several times (remove and replace it between captures) for repeatability.
2. Write a CSV: `image,part_id,actual_cap_mm,actual_foam_mm`.
3. Run `python tools/validate_accuracy.py samples.csv --out accuracy.xlsx`.

It reports per image `Error_mm = measured − actual` and the absolute error, and
overall bias, mean and maximum absolute error, error spread and repeatability
(pooled standard deviation of repeated captures). Rejected (INVALID) images are
counted, not dropped. Repeat under different lighting and on different days.

`python tools/make_samples.py` writes synthetic images with known geometry to
`images/samples/` (plus a ground-truth CSV and a calibration target) for trying
the software without real parts.

### What has been verified so far

* **Synthetic parts** (rendered with known geometry, anti-aliased, blurred, noisy,
  cluttered background): boundaries within ±0.75 px in all accepted test cases
  (tilt up to ±4°, black / grey / light caps, cap the same grey as the foam,
  dim and bright lighting, a fixture across the conduit); over 12 random scenes
  bias ≤ 0.07 px and spread ≤ 0.26 px per boundary. Blurred, obstructed,
  over-tilted, empty and low-contrast-cap images are rejected with a reason.
* **Reference photograph** (`tests/data/reference_annotated.png`, 877 px wide,
  hand-annotated): P1 and P3 within 3 px of the hand-drawn lines, P2 about 8 px
  before its line, where the foam's tapered start coincides with a steel plate
  edge and a yellow tape mark. The photo carries drawn lines exactly at the
  boundaries and its scale (~0.5 mm/px) is far coarser than an inspection
  camera's, so it confirms the method works on the real part, not its accuracy.
* **Machine photograph** (`tests/data/machine_eyelet_bent.png`, 1599×899): the
  cable bends a few degrees between cap and foam and an eyelet terminal lies
  beyond the cap. With a region of interest around the cable, P1 falls on the
  cap tip (within 3 px of the operator's mark), not on the eyelet, and P2/P3 on
  the foam ends. With the whole machine in view the cap is lost among the
  fixture blocks and the result is rejected, which is why the ROI matters.
  With the cap taught from this photo, the whole frame is measured correctly,
  also after shifting the image 70 px, turning it 2.5° and darkening it 20 %
  (within 2 px along the cable). The cap was taught and tested on the same
  photo, so photos of other parts are still needed to confirm it.
* **Cap colours** (`machine_green_cap.jpg`, `machine_pink_cap_zoomed.jpg`,
  `machine_pink_cap.jpg`): a green cap taught on one photo finds the pink cap
  on another (P1 on the tip), and the reverse; on one photo with the cap
  recoloured, a cap taught in pink, black or yellow is found in black, white,
  green or pink. Grey-level matching, used before, lost the cap between
  black and lighter colours or matched the wrong place.
* **Several cap designs** (`machine_black_cap.jpg`, `machine_white_cap.jpg`,
  `machine_orange_bands_light_foam.jpg`, `machine_red_bands.jpg`): with the
  three designs taught, each photo is measured within 6 px of the boundaries
  read off it, despite red or orange bands on the conduit, white fixture bars
  behind it and a light foam on a light bar. On eight machine scenes the
  results were right with every design taught; with a scene's own design left
  out, three of eight were still right, three were rejected and two were off
  by 7–8 px, so teach every design.

## Tests

```bash
python -m pytest
```

Detection on synthetic parts and the reference photo; mm conversion, verdicts
and limits; missing / mismatched calibration; manual correction; ruler,
two-point, chessboard-plane and lens calibration; database filters and the
PASS guarantee; CSV/Excel export; accuracy statistics; live-trigger logic;
camera disconnection and reconnection (simulated device).

## Project structure

```
main.py                     GUI entry point; `main.py inspect` for headless use
config/settings.json        all settings (created with defaults on first run)
config/calibration.json     current calibration + history (created when calibrating)
core/
  config.py                 typed settings, load/save
  image_processor.py        loading (unicode-safe), undistortion, enhancement
  component_detector.py     component axis
  boundary_detector.py      axial profiles, gap handling, sub-pixel edges
  foam_detector.py          P2, P3
  cap_detector.py           P1
  image_validator.py        blur / exposure checks, boundary validation
  measurement_engine.py     pipeline, mm conversion, verdict, manual correction
  annotator.py              drawing A/B lines and markers
  calibration.py            two-point, ruler, chessboard plane, lens, storage
  inspection_service.py     background worker: inspect, save images, record
camera/
  camera_manager.py         threaded capture, reconnection, camera properties
  image_capture.py          inspection triggers, image saving
database/                   SQLite schema and access
reports/report_generator.py CSV/Excel export, accuracy statistics
ui/                         CustomTkinter screens
tools/                      accuracy validation, synthetic samples
tests/                      pytest suite, synthetic renderer, reference photo
data/                       inspection database and logs (created at runtime)
images/                     saved inspection images (created at runtime)
```

## Limitations

* One camera, 2-D measurement along the projected axis: the part must lie in
  the calibrated plane, roughly square to the camera. Height differences between
  the reference and the part change the scale.
* The cap is expected to be thicker than the conduit, or at least to have a
  visible end; a cap of exactly the conduit's width and colour cannot be told
  apart from the conduit.
* The foam must be visibly thicker than the conduit. Its texture helps but is
  not required.
* Where the cap or foam has no contrast against the background over more than
  *Max hidden stretch*, the result is INVALID: improve lighting (a uniform
  background or back light behind the part helps most) or correct manually.
* Camera exposure, brightness and contrast are set through OpenCV; drivers that
  ignore these properties must be configured with the vendor's tool.
