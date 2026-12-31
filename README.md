# LED untree

Spatially organized Christmas-tree lighting, developed locally and run on
`pi@tree-pi`.

## Layout

- [lights/](./lights/): animation code, coordinate data and existing media assets.
- [web/](./web/): HTTP control server, web interface and runtime data snapshots.
- [scripts/](./scripts/): local development and deployment helpers.
- [DEVELOPMENT.md](./DEVELOPMENT.md): Git and Pi synchronization workflow.

The same layout is used locally and on the Pi. The normal Pi checkout is
`/home/pi/tree-pi`, with a root `.venv` environment. Paths are resolved from the
checkout, so a fresh clone elsewhere works too.

## Fresh Pi setup

On Raspberry Pi OS / Debian with Python 3.9 or newer:

```bash
sudo apt update
sudo apt install git python3-venv python3-dev build-essential
git clone --branch main https://github.com/garyyo/LED_untree.git ~/tree-pi
cd ~/tree-pi
bash scripts/setup.sh pi
```

Setup installs Python dependencies in `.venv`; it does not start programs.
The default hardware configuration is **400 LEDs on GPIO 18 using rpi_ws281x**,
matching this installation. A different wiring/controller requires configuration
changes; these launchers do not add a WLED network driver.

## Start and stop programs (on the Pi)

From the checkout:

```bash
bash scripts/run.sh web                       # http://tree-pi:8800
bash scripts/run.sh lights -c -o FireAnimation # standalone fire test
bash scripts/run.sh lights -h                 # animation options
bash scripts/run.sh generate-commands         # rebuild web command list only
```

Run only the mode you want, not all commands at once. Hardware modes use sudo
and an exclusive lock. Stop a foreground program with `Ctrl+C`; the web server
also stops its child animation. Nothing is installed as an automatic boot service.
For the optional local socket pipeline, start `bash scripts/run.sh socket` in one
terminal and `bash scripts/run.sh lights -s -o FireAnimation` in another. The
socket receiver binds localhost only and accepts trusted local clients.

## Upload local changes

```bash
bash scripts/pi-sync.sh preview
bash scripts/pi-sync.sh push
```

Push uploads code, CSVs, media and documentation into the matching tree at
`pi@tree-pi:/home/pi/tree-pi/`. It backs up overwritten files, never deletes
remote-only files, and never starts or restarts programs. Git metadata,
environments, caches, editor settings and raw calibration sessions are excluded.
Override `TREE_PI_HOST` and `TREE_PI_DIR` to use a different machine/location.
See [DEVELOPMENT.md](./DEVELOPMENT.md) for Git versus sync and migration details.

## Tree assembly

1. Place down the base.
2. Undo the tensioning system.
3. Unwrap the support cables.
4. Place the vertical rod into the topper.
5. Screw the vertical rod into the base.
6. Tension the support cables using the screws near the middle (or the base of
   the pole).

## Light setup

1. The lights are stored on a spool.
2. Unspool the first string; black connectors mark the boundaries between strings.
   Start at the bottom of the pole, extend out to a support-cable eye hook,
   then wrap around the tree until the other end hooks onto the topper.
3. Wrap the next string around the tree the same number of times as the first,
   preferably on the exact opposite side.
4. Bring that string around an eye hook and back to the center.
5. Repeat this up-and-down motion three more times with the other six strings.

## Power setup — needs updating

The original notes explicitly mark this section as **wrong currently**.
The current wiring has not been verified; the notes below are historical
reference, not a confirmed wiring procedure. Verify the actual supply voltage,
polarity and connector pinout before applying power.

The old arrangement described red wires connected to a white ring and blue
wires to a black ring, at the top and bottom (with a note that only one side
was necessary). White-to-white and black-to-black connections went to a banana
connector cable and a power supply with a barrel plug. The Pi connected to the
bottom light string and had a separate USB-C power supply.

The old GPIO instruction only said "outermost corner"; this is not enough to
identify a pinout. A verified wiring diagram and current power procedure are
still needed.

## Raspberry Pi test

Ensure the configured SD card is installed before powering the Pi. Connect with
`ssh pi@tree-pi`, enter `cd ~/tree-pi`, and use the fire-test launcher above.
Do not run another program against the LEDs while a test or calibration is active.
The Pi environment and command generation have been checked without lighting
LEDs; optical calibration must be validated with the actual tree and camera.

## Guided calibration (camera on this computer)

1. Stop the web server/animation on the Pi. Verify wiring, dim the room, and put
   the camera on a fixed stand with the whole tree visible.
2. On this computer, from the checkout, run:

   ```bash
   bash scripts/calibrate.sh
   ```

   First use installs camera dependencies in `.venv-camera`. On Debian/Ubuntu,
   install `python3-venv` first; OpenCV desktop display may also need
   `sudo apt install libgl1 libglib2.0-0`. Use a graphical desktop, not a headless
   SSH terminal. Use `--camera 1` if the wrong camera opens.
3. The wizard connects over SSH and starts the Pi's calibration worker. The Pi
   must already have this checkout and its environment installed. It uses the
   same SSH key as sync and noninteractive sudo on the Pi.
4. Follow the checklist, select the tree's image region, and click the rotation
   axis. Keep the camera and pole position fixed. Rotate the tree **clockwise,
   viewed from above**, to 0, 90, 180 and 270 degrees when prompted.
5. Each view captures dark/lit image pairs for every LED. Review detections and
   retry failed LEDs or recapture the whole view. Q or Ctrl+C cancels; the worker
   clears the LEDs on exit. Watch cable slack while rotating.
6. Review the front, side and top projections. The wizard saves a candidate
   `final_coords.csv` in a timestamped `calibration-runs/` directory. Type
   **INSTALL** only if satisfied: it backs up the current local coordinates and
   replaces both application copies. Otherwise the candidate stays separate.
7. To send accepted coordinates to the Pi, run sync preview then push. Start
   an animation manually afterward.

The wizard records images, per-view measurements, session settings and a review
image. These can consume substantial disk space (up to several GB); keep them
for diagnosis, then remove old sessions manually. Sessions are ignored by Git
and sync. Existing calibration data is not automatically overwritten on failure.

Reconstruction is a **weak-perspective approximation**, not a camera-calibrated
metric reconstruction. Keep the camera level and far enough away to reduce
perspective distortion. Output uses pixel units with height increasing upward.
Missing LEDs, insufficient viewing angles and inconsistent measurements block
installation. Reflections, exposure changes or incorrect rotation can still
produce wrong results: visual review and a real animation test remain necessary.

For a camera attached to a Pi with a desktop, use
`bash scripts/calibrate.sh --local-pi`. For a different Pi/checkout use
`--host pi@other-pi --remote-dir /home/pi/tree-pi`.
`bash scripts/run.sh calibration-server` is the low-level worker; normally the
wizard starts and stops it for you. The old coordinate conversion utility is
retained as historical code, not used by the guided workflow.
