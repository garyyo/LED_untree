# Development and deployment

## One layout, locally and on the Pi

The root is the LED_untree Git repository, on branch `main`. The Pi checkout is
`/home/pi/tree-pi`:

- `lights/`: animations, media, calibration worker and coordinate data.
- `web/`: HTTP controls and generated command list.
- `scripts/`: setup, launch, sync and guided camera calibration.
- `.venv/`: Pi runtime dependencies (untracked; recreated by setup).
- `.venv-camera/`: optional camera environment (untracked).
- `calibration-runs/`: raw captures, candidates and coordinate backups (untracked).

Entry points resolve paths from the checkout. The web server launches animations
with its own Python interpreter and `lights/` as the working directory; CSV
commands no longer embed `/home/pi/LED_tests`. Web command lists are regenerated
on web startup, without initializing the LED strip. Active animation coordinates
are read from `lights/final_coords.csv`; the calibration installer updates the
web copy as well for consistency.

See [README.md](./README.md) for setup, starting/stopping and guided calibration.
The old `lights/requirements.txt` remains a historical freeze; new setups use
`requirements-pi.txt` and `requirements-camera.txt` at the root.

## Sync versus Git

```bash
bash scripts/pi-sync.sh preview
bash scripts/pi-sync.sh push
```

This uploads all project files to the corresponding relative paths in the Pi
checkout. CSVs and media are included. Overwrites are backed up outside the
checkout under `/home/pi/.tree-dev-backups/<timestamp>-<process-id>/`.
Remote-only files are never deleted; programs are never started or restarted.
Excluded: Git metadata, environments, caches, local/editor/agent configuration,
terminal logs and raw calibration sessions.

`TREE_PI_HOST` defaults to `pi@tree-pi`; `TREE_PI_DIR` defaults to
`/home/pi/tree-pi`. Only absolute remote paths without spaces are accepted.
The sync script is run from the development computer, not on the Pi.

Git commits/pushes and Pi uploads are separate. Syncing uncommitted changes makes
those files modified in the Pi checkout too. Do not blindly `git pull` over such
changes: first reconcile them with the corresponding committed version. A clean
fresh clone can simply pull new commits. GitHub receives changes only when you
explicitly push Git, never as a side effect of syncing files to the Pi.

## Existing Pi migration

The old web server and animation were stopped. The old `LED_tests/` and
`http_server/` directories, including their original environments and Git data,
were moved into `/home/pi/_old/pre-unified-20261231T185236/`.
They are retained for rollback/reference, not used by the new launchers.
The new `/home/pi/tree-pi` is a real Git clone with the same layout as this repo.
No boot services were installed and no new application was started.

Old virtualenv scripts contain absolute paths; if rolling back, restore both
old directories to their original locations before using their environment.
Stop new programs before attempting a rollback.

## Validation

```bash
python3 -m unittest discover -s tests -v
for script in scripts/*.sh; do bash -n "$script"; done
bash scripts/calibrate.sh --help
```

Hardware-free tests cover reconstruction and worker protocol/cleanup. They do
not establish camera detection quality, GPIO behavior or physical wiring.
Calibration requires a supervised real-world run and visual review.

For image-detection tests too, use `.venv-camera/bin/python -m unittest discover -s tests -v`.

See [tests/README.md](./tests/README.md) for the synthetic perspective-camera
fixtures, image-to-3D accuracy thresholds, noise/occlusion coverage, and explicitly
recorded detector failures. Generate inspectable examples and measurements with
`.venv-camera/bin/python tests/render_calibration_examples.py`.
