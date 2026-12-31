# LED untree

Spatially organized Christmas-tree lighting, developed locally and run on
`pi@tree-pi`.

## Layout

- [lights/](./lights/): animation code, coordinate data and existing media assets.
- [web/](./web/): HTTP control server, web interface and runtime data snapshots.
- [scripts/](./scripts/): local development and deployment helpers.
- [DEVELOPMENT.md](./DEVELOPMENT.md): Git and Pi synchronization workflow.

One repository based on the original LED_untree history. Only the application
folders have been renamed; their internal code and data organization is unchanged.
The Pi retains its existing paths and environments.

## Deploy changes to the Pi

```bash
bash scripts/pi-sync.sh preview
bash scripts/pi-sync.sh push
```

Push uploads code, CSVs, media and documentation, backs up overwritten files,
and never starts programs or restarts services. Application files go to the
existing Pi directories; root documentation and tooling go to `/home/pi/tree-pi/`.
Git metadata, virtual environments, caches and local editor settings are excluded.
Remote-only files are not deleted. Review the preview before pushing: local CSVs
will replace differing Pi copies, including the live command lists.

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

These commands are for the existing Pi installation, not the local checkout.
The local [lights/](./lights/) folder maps to `/home/pi/LED_tests/` on the Pi;
[web/](./web/) maps to `/home/pi/http_server/` (not `http_test`).

1. With power off, ensure the Pi's configured SD card is installed, then boot it
   using the verified power arrangement.
2. Connect using the SSH key configured on this computer:

   ```bash
   ssh pi@tree-pi
   ```

3. From the Pi's animation directory, run the fire pattern explicitly:

   ```bash
   cd /home/pi/LED_tests
   sudo /home/pi/LED_tests/treeLED/bin/python3 animation_test.py -c -o FireAnimation
   ```

   Stop with `Ctrl+C`; `-c` requests clearing the lights on exit. Do not run
   this alongside another process controlling the same LEDs.

4. List the supported options and animation classes:

   ```bash
   /home/pi/LED_tests/treeLED/bin/python3 animation_test.py -h
   ```

The existing scripts use the Pi's `treeLED` environment. These commands reflect
the source and existing paths; hardware operation was not tested during this
documentation update. The old password is omitted because SSH-key login is
configured.

## Calibration — unfinished

The original notes mark calibration as outdated and incomplete. The intended
process was to point a laptop camera at the tree in a dark room, light each LED
in turn, capture its position, rotate the tree by 90 degrees, and repeat.
The exact rotation sequence and reconstruction procedure still need verification.

Existing code to review when rebuilding this procedure:

- [webcam_client_processing.py](./lights/webcam_client_processing.py): camera-side
  processing; currently contains a hard-coded host address.
- [positions_server.py](./lights/positions_server.py): Pi-side calibration code.
- [convert_tree_coordinates.py](./lights/convert_tree_coordinates.py): coordinate
  conversion code.

The animation CLI defaults to `final_coords.csv` in its working directory.
Current coordinate snapshots exist in both [lights/](./lights/final_coords.csv)
and [web/](./web/final_coords.csv). On the Pi these are in `/home/pi/LED_tests/`
and `/home/pi/http_server/`. The sync command uploads these CSVs as well;
review the preview before replacing calibration data on the Pi.

## Start the web controls

After verifying wiring and stopping any standalone animation test, start the
server on the Pi if it is not already running:

```bash
ssh pi@tree-pi
cd /home/pi/http_server
sudo /home/pi/LED_tests/treeLED/bin/python3 tree.py
```

Open [http://tree-pi:8800](http://tree-pi:8800) from a computer on the same network.
The server uses its local `commands.csv` to launch animations. Its current
commands retain the Pi's `/home/pi/LED_tests/` paths, which is intentional.
Keep this foreground session open while using the controls; automatic startup
and service management are not configured by this repository's sync script.
