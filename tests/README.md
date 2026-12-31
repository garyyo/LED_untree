# Calibration tests

Run from the repository root, without a camera, SSH connection or GPIO access:

```bash
bash scripts/setup.sh camera    # only needed once
.venv-camera/bin/python -m unittest discover -s tests -v
```

The entire suite takes about 40 seconds on the development computer. Use the
camera environment: plain system Python skips the image tests if NumPy/OpenCV
are unavailable. These tests do not start the calibration wizard.

## What is simulated

[synthetic_scene.py](./synthetic_scene.py) constructs a seeded, irregular 3D
spiral, 1.6 scene metres high. A rigid rotation and a **pinhole perspective
camera** project each LED into the image at 0, 90, 180 and 270 degrees; detector
cases also use non-cardinal angles. Ground truth is derived from that geometry,
independently of the recognition and reconstruction code.

Dark/lit pairs have a dim textured room, pole/wire details, static bright clutter,
subpixel Gaussian emitters with halos, clipping/saturation, and quantization.
Independent read noise and a signal-dependent shot-noise approximation are added
to both exposures. Parameters control defocus, brightness, exposure changes,
reflections, transient hot pixels and partial/full occlusion.

Full occlusions use explicit per-LED/per-angle visibility masks; partial occlusion
blocks half the emitter. This is not a full scene ray tracer or a model fitted
to the actual camera. The 12 m camera distance and 900 px focal length are
illustrative weak-perspective conditions, not recommended physical setup values.
Real photographs will be needed to establish realistic parameter ranges.

The actual `detect()` receives the images. Its coordinates then feed the actual
`reconstruct()`; tests never feed ideal coordinates in place of detections.
Known nominal focal-length/distance scale converts output pixels back to scene
units. The documented height origin is subtracted; **no fitted scale, rotation
or alignment hides reconstruction errors**.

## Acceptance criteria

| Case | Requirement |
| --- | --- |
| 144 localization combinations: seeds, angles, noise, blur, brightness | Every visible LED detected, error < 1.5 px |
| Fully hidden/no-light pairs, read-noise standard deviation 0–12 | No detections |
| Saturation, bloom and transient hot pixels with a real LED | Center error < 1.5 px |
| Half emitter hidden | Center error < 2 px |
| Equal competing reflection | Reject ambiguity |
| Four perspective views, three seeded layouts | Worst 3D error < 25 mm in the simulated scene |
| Noisy/blurred four views, mild exposure shift | Worst 3D error < 30 mm |
| One missing angle per LED | Worst 3D error < 60 mm |
| Only two adjacent views | Worst 3D error < 80 mm |
| Opposite views only, or one LED entirely missing | Reject incomplete geometry |
| Camera much closer, same apparent object size | Reject inconsistent perspective geometry |
| Shuffled rows | Preserve LED identity and results |
| Non-finite coordinates | Reject input |

These are **simulation tolerances**, not claims of real-world millimetre accuracy.
Four opposing views cancel some perspective bias; losing views relaxes the
error bound. The camera model mismatch is kept distinct from 2D detection error.
The existing protocol tests additionally check valid/invalid LED commands and
clearing the strip on worker EOF using fake hardware.

## Known failures: improvement targets

`KnownDetectorLimitations` has three `unittest.expectedFailure` tests:

- A larger reflection can be selected instead of the real LED.
- A 50% exposure increase can turn static background detail into a false LED.
- One transient hot pixel can become an accepted blob after smoothing.

These tests assert the **desired** behavior, and currently fail. The expected
failure marker makes the remaining regression suite usable while keeping those
limitations explicit in test output. If a fix succeeds, unittest reports an
unexpected success: remove the corresponding marker once the behavior is fixed.
No production recognition or reconstruction algorithm was changed by this test work.

Exposure compensation and hot-pixel rejection are candidates for future work.
Reflection handling should be guided by real images; changing the winner-selection
heuristic without those images could merely trade one false match for another.
Lens distortion, camera movement and more realistic occluder geometry are useful
follow-ups after choosing suitable models from captured images.

## Inspect/export the generated inputs and measurements

```bash
.venv-camera/bin/python tests/render_calibration_examples.py
```

This writes to the Git-ignored `calibration-runs/synthetic/` directory:

- `examples.png`: nine annotated cases; blue cross is projected truth, green
  circle is the detector result. With no visible LED, the cross marks where it
  would have been, not a valid detection target.
- Separate unannotated `*-dark.png`, `*-lit.png`, and `*-diff.png` images.
- `ground_truth.csv`: original 3D geometry.
- `results.json`: fixed seed, camera parameters, conditions, detections, false
  matches, and maximum/RMS 3D errors for the four reconstruction scenarios.

Use `--output PATH` to put the outputs elsewhere. The seed is fixed for repeatable
before/after comparisons. Real dark/lit pairs can later exercise `detect()` with
the same pixel-error assertions once their LED positions are independently labeled.
