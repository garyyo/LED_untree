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

## Deploy source changes

```bash
bash scripts/pi-sync.sh preview
bash scripts/pi-sync.sh push
```

Push uploads source only, backs up overwritten files, and never restarts services.
