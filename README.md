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
also stops its child animation. If the boot service below is enabled, stop it
before running another hardware mode: `sudo systemctl stop tree-web`.
For the optional local socket pipeline, start `bash scripts/run.sh socket` in one
terminal and `bash scripts/run.sh lights -s -o FireAnimation` in another. The
socket receiver binds localhost only and accepts trusted local clients.

## Web server at boot (on the Pi)

The `tree-web` systemd service runs the web controls at http://tree-pi:8800 and
restarts them after a crash. It uses the existing hardware lock and root access
required by the GPIO driver. It does not automatically choose an animation.
For the standard `/home/pi/tree-pi` checkout, install it with:

```bash
sudo install -m 644 scripts/systemd/tree-web.service /etc/systemd/system/tree-web.service
sudo systemctl daemon-reload
# Stop any manually launched web/animation process first.
sudo systemctl enable --now tree-web
```

For a checkout elsewhere, change `WorkingDirectory` and `ExecStart` in the unit
before installing. Useful commands:

```bash
sudo systemctl status tree-web
sudo journalctl -u tree-web -n 50 --no-pager
sudo systemctl stop tree-web     # before calibration or standalone LED tests
sudo systemctl start tree-web    # resume web controls afterwards
sudo systemctl restart tree-web  # load uploaded code changes
sudo systemctl disable --now tree-web  # stop and disable automatic startup
```

Stopping the service also stops its child animation. A manual stop stays stopped
until you start it again or reboot; uploading files does not restart the service.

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
   SSH terminal. The wizard auto-detects accessible camera devices. Use
   `--list-cameras` to list them or `--camera NUMBER` to select one explicitly.
   On the current laptop the Intel MIPI Camera is device 52; device 0 is an
   inaccessible raw IPU6 interface. Device numbers can change after reboot.
3. The wizard connects over SSH and starts the Pi's calibration worker. The Pi
   must already have this checkout and its environment installed. It uses the
   same SSH key as sync and noninteractive sudo on the Pi.
   Do not start `calibration-server` separately. If the exclusive-lock message
   appears, stop the existing tree program with Ctrl+C in its terminal first.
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

## Review and manually edit coordinates

```bash
bash scripts/edit-coordinates.sh
```

Open http://127.0.0.1:8877 on this computer. The editor provides a rotatable 3D
view and a draggable front/side/top projection. Click a point (or type its LED
number); its immediate numbered neighbors get yellow (previous) and blue (next) outlines and labels drawn
over other points in both views. For a group selection, these mark the active
LED’s neighbors. Edit XYZ, or choose **Average between neighbors** to replace only that
point with the midpoint of the two numbered adjacent lights. Undo/redo restores
edits. The third coordinate stays fixed when dragging in a projection.

Shift-click to add/remove LEDs, or enter a list/range such as `7,8,90-110` under
**Selection**. Drag the colored axis arrows to translate the selection along one
axis. In 3D, the small plane handles constrain movement to two axes; in the
projection, the white center square moves in the displayed plane. Group dragging
preserves relative positions and creates one undo step.
Use **Select failures in box** in either view to drag a selection rectangle:
only red failures and orange boundary warnings inside it are selected (in 3D,
through all depths). A plain click still selects any one LED, including passing
LEDs. Empty rectangles leave the selection unchanged. Escape cancels a rectangle;
**Done selecting** restores dragging and camera controls. XYZ fields, averaging,
and restoring still affect only the active LED. Use **Both**, **3D only**, or **Projection only** above the views to choose the
layout. A single view expands while the editing sidebar stays available.
Each view also has a fullscreen button. Click **Shortcuts (?)** for the keyboard
reference: **N / Shift+N** jump to the next/previous non-boundary error, **A**
averages the active LED, **[ / ]** move between LEDs, **B** toggles box selection,
and **F** toggles fullscreen for the view under the pointer. **1 / 2 / 3** select
both/3D/projection layouts; **P** cycles planes and **H** fits the projection.
**Ctrl/Cmd+Z**, **Ctrl/Cmd+Shift+Z**, and **Ctrl/Cmd+S** undo, redo, and save.
Shortcuts are inactive while typing in fields or dragging.
The 3D renderer uses locally bundled Three.js 0.170.0 (MIT license in
`tools/coordinate-editor/vendor/THREE-LICENSE.txt`).

Red points fail the neighbor-sphere check; orange points fail within the editable
approximate string-boundary ranges. The default extra radius is 2% of the initial
layout's longest span, and stays fixed as points move. This diagnostic was
recreated from the described rule; it is not the recovered original checker.
A midpoint repair passes the check by construction, so also inspect the shape.

**Flip all LEDs** provides **Invert X**, **Invert Y (up/down)**, and **Invert Z**.
Each negates that coordinate for every LED around zero, regardless of selection,
and refits the views. It is one undoable edit; save explicitly to keep it.

**Save coordinates** backs up both local CSVs under
`calibration-runs/coordinate-edits/` before replacing them. The editor refuses to
save over files changed externally since loading. It does not upload or start
programs. After saving, use `./scripts/pi-sync.sh push` to deploy. You can also
use **Download CSV** to keep a separate candidate without changing local defaults.

For a read-only report with all failed LED indices:

```bash
.venv-camera/bin/python scripts/check_coordinates.py
```

Outputs include `checks.csv`, `summary.json` and a standalone rotatable `view.html`
inside `calibration-runs/neighbor-check/`. Use `--tolerance NUMBER` for an absolute
extra radius or `--tolerance-fraction 0.02` for a relative one. Boundary ranges
are adjustable with `--boundaries 90:110,190:210,290:310`.
