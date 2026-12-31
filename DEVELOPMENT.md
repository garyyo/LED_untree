# Developing from this computer

## One Git repository

The workspace root uses the existing LED_untree history and GitHub origin:
https://github.com/garyyo/LED_untree.git

Review changes in VS Code Source Control or with `git diff` from the root.
Code, data snapshots, existing media, documentation and sync tooling are
versioned together. Python caches, environments and terminal logs are ignored.

The former HTTP Git metadata has been removed locally. Its separate history
was not merged; its application files are tracked directly in this repository.
Neither repository on the Pi was changed.

The local branch is `main` and tracks `origin/main`; the reorganization has
been pushed to GitHub. This checkout uses the SSH remote
`git@github.com:garyyo/LED_untree.git`. GitHub's default-branch setting has not
been changed as part of this setup.
The supplied commands CSV attachment matches the imported web commands CSV;
the attachment was not modified.

## Local-to-Pi mapping

| Local directory | Directory on `pi@tree-pi` |
| --- | --- |
| [lights/](./lights/) | `/home/pi/LED_tests/` |
| [web/](./web/) | `/home/pi/http_server/` |
| Root documentation and tooling (excluding the two application folders) | `/home/pi/tree-pi/` |

Only local outer folder names changed. Internal code, relative data paths,
Pi absolute paths and environments retain their existing organization.
Run hardware-dependent applications on the Pi from their own directories.

Edit locally, then run from this workspace:

```bash
bash scripts/pi-sync.sh preview
bash scripts/pi-sync.sh push
```

Preview is the default. Push copies all project files, including code, CSVs,
media and documentation. Git metadata, virtual environments, Python caches,
local backups, agent/editor settings and terminal capture logs are excluded.
It does not delete remote-only files, start programs or restart services.
Saving a local file alone does not upload it. Review preview output carefully:
local coordinate CSVs and commands.csv files replace differing Pi copies.
The root documentation and tooling are stored separately on the Pi; that folder
is not a complete runnable checkout because application files keep their legacy
locations. Run the sync helper from this computer, not from its uploaded copy.

Replaced files are backed up under
`/home/pi/.tree-dev-backups/<timestamp>-<process-id>/<local-project>/`.
Backups accumulate; remove old ones manually when no longer needed.
Avoid simultaneous edits on the Pi: push overwrites remote file changes,
retaining previous versions in the backup directory. Review the preview first.

Runtime data is included in sync; deletions still require separate handling.
No dependencies or services were changed during reorganization.
Special files such as the Pi's `LED_tests/test` FIFO are not copied locally.
