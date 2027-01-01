#!/usr/bin/env python3
"""Guided laptop camera + SSH Pi LED calibration; does not install without confirmation."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import select
import shlex
import shutil
import subprocess
import sys
import time

from calibration_math import reconstruct

ROOT = Path(__file__).resolve().parents[1]


def camera_indices():
    """Linux camera nodes the current login can access, in numeric order."""
    return sorted(int(path.name[5:]) for path in Path('/dev').glob('video*')
                  if path.name[5:].isdigit() and os.access(path, os.R_OK | os.W_OK))


def open_camera(cv, requested=None):
    candidates = [requested] if requested is not None else camera_indices()
    if not candidates and sys.platform != 'linux':
        candidates = [0]
    for index in candidates:
        camera = cv.VideoCapture(index)
        if camera.isOpened():
            print(f'Using camera {index}', flush=True)
            return camera
        camera.release()
    raise RuntimeError('Cannot open an accessible camera. Use --list-cameras, then --camera NUMBER. '
                       'Check device access and whether another application is using the camera.')


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Worker:
    def __init__(self, args):
        command = ['sudo', '-n', 'bash', args.remote_dir + '/scripts/run.sh',
                   'calibration-server', '--count', str(args.count),
                   '--brightness', str(args.brightness)]
        if args.local_pi:
            command[3] = str(ROOT / 'scripts/run.sh')
        else:
            command = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                       args.host, shlex.join(command)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, bufsize=1)
        try:
            message = self.read()
            if message.get('ready') is not True or message.get('count') != args.count:
                raise RuntimeError(f'Unexpected worker greeting: {message}')
        except BaseException:
            self.close()
            raise

    def read(self):
        if not select.select([self.process.stdout], [], [], 15)[0]:
            raise RuntimeError('Pi did not reply within 15 seconds')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Pi worker exited. Check its environment, sudo access and other running programs.')
        return json.loads(line)

    def light(self, index):
        self.process.stdin.write(str(index) + '\n')
        self.process.stdin.flush()
        message = self.read()
        if message.get('ok') != index:
            raise RuntimeError(f'Pi rejected LED command: {message}')

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()  # EOF clears LEDs and ends the worker.
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def detect(cv, np, dark, frame, roi):
    x, y, w, h = roi
    difference = cv.subtract(cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
                             cv.cvtColor(dark, cv.COLOR_BGR2GRAY))
    crop = difference[y:y+h, x:x+w]
    blurred = cv.GaussianBlur(crop, (5, 5), 0)
    peak = float(blurred.max())
    if peak < 20:
        return None, difference
    mask = (blurred >= max(20, peak * 0.55)).astype('uint8')
    n, labels, stats, centers = cv.connectedComponentsWithStats(mask)
    candidates = sorted([(int(stats[i, cv.CC_STAT_AREA]), i) for i in range(1, n)
                         if stats[i, cv.CC_STAT_AREA] >= 2], reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[1][0] > candidates[0][0] * .5):
        return None, difference
    area, label = candidates[0]
    cx, cy = centers[label]
    return (float(cx+x), float(cy+y), peak), difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='pi@tree-pi')
    parser.add_argument('--remote-dir', default='/home/pi/tree-pi')
    parser.add_argument('--local-pi', action='store_true', help='camera and LEDs on this Pi (requires graphical desktop)')
    parser.add_argument('--camera', type=int, default=None, help='camera number (default: auto-detect accessible devices)')
    parser.add_argument('--list-cameras', action='store_true', help='list accessible Linux camera devices without opening them')
    parser.add_argument('--count', type=int, default=400)
    parser.add_argument('--brightness', type=int, default=64)
    parser.add_argument('--settle', type=float, default=0.35)
    parser.add_argument('--max-residual', type=float, default=12)
    args = parser.parse_args()
    if args.list_cameras:
        for index in camera_indices():
            name_path = Path(f'/sys/class/video4linux/video{index}/name')
            name = name_path.read_text().strip() if name_path.exists() else 'camera'
            print(f'{index}: {name} (/dev/video{index})')
        return
    if args.count < 1 or not 1 <= args.brightness <= 255 or args.settle < .1 or args.max_residual <= 0:
        parser.error('count > 0, brightness 1..255, settle >= 0.1, max-residual > 0 required')
    import cv2 as cv
    import numpy as np
    print('''TREE CALIBRATION — seasonal checklist
1. Assemble the tree and verify wiring; connect this computer and Pi to the network.
2. Stop the web server, animations and socket server. The calibration worker needs exclusive LED access.
3. Fix the camera on a stand, with the WHOLE tree visible. Do not move/zoom it between views.
4. Dim the room; disable camera autofocus and auto-exposure in camera controls if available.
5. Mark the starting angle and rotation center. Rotate clockwise viewed FROM ABOVE, in 90-degree steps.
   Keep the pole in the same place; do not strain or wind up power cables.
6. Reconstruction uses a weak-perspective approximation: keep the camera far from the tree,
   level, and centered vertically. Output is in pixel units, not physical measurements.
You will select the tree region and click its vertical rotation axis.
Capture saves images and detections. Low-confidence LEDs are retried, never silently guessed.
Nothing replaces active coordinates until you explicitly type INSTALL at the end.''')
    if input('Type START when ready to light individual LEDs: ').strip() != 'START':
        return
    run = ROOT / 'calibration-runs' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    run.mkdir(parents=True)
    camera = open_camera(cv, args.camera)
    worker = None
    rows = []

    def frame():
        # Read throughout settling, flushing buffered frames after LED changes.
        deadline = time.monotonic() + args.settle
        image = None
        while time.monotonic() < deadline:
            ok, image = camera.read()
            if not ok:
                raise RuntimeError('Camera read failed; check camera index/permissions')
        return image

    try:
        if not camera.isOpened():
            raise RuntimeError('Cannot open camera; try --camera 1 and check camera permissions')
        worker = Worker(args)
        print('Preview: press SPACE when framed, or Q to cancel. Use camera controls to lock exposure/focus.')
        while True:
            image = frame()
            cv.imshow('Camera preview', image)
            key = cv.waitKey(1) & 255
            if key == ord('q'):
                return
            if key == 32:
                break
        cv.destroyAllWindows()
        roi = tuple(map(int, cv.selectROI('Select whole tree; Enter accepts', image, False)))
        cv.destroyAllWindows()
        if roi[2] == 0 or roi[3] == 0:
            raise RuntimeError('No tree region selected')
        axis = []
        title = 'Click the pole rotation axis; Enter accepts, Q cancels'
        cv.namedWindow(title)
        cv.setMouseCallback(title, lambda event, x, y, flags, param:
                            axis.append(x) if event == cv.EVENT_LBUTTONDOWN else None)
        while True:
            preview = image.copy()
            if axis:
                cv.line(preview, (axis[-1], 0), (axis[-1], image.shape[0]), (0, 255, 0), 1)
            cv.imshow(title, preview)
            key = cv.waitKey(20) & 255
            if key == ord('q'):
                return
            if key in (10, 13) and axis:
                break
        axis_x = axis[-1]
        cv.destroyAllWindows()
        (run / 'session.json').write_text(json.dumps(dict(vars(args), roi=roi, axis_x=axis_x,
                                                       rotation='clockwise viewed from above'), indent=2))
        for angle in (0, 90, 180, 270):
            worker.light(-1)
            input(f'\nSet tree to {angle} degrees clockwise from start; keep camera/pole fixed. Enter to capture: ')
            pending = list(range(args.count))
            accepted = {}
            while pending:
                failed = []
                for index in pending:
                    worker.light(-1)
                    dark = frame()
                    worker.light(index)
                    lit = frame()
                    point, difference = detect(cv, np, dark, lit, roi)
                    stem = f'{angle:03d}-{index:04d}'
                    for suffix, img in [('dark', dark), ('lit', lit), ('diff', difference)]:
                        if not cv.imwrite(str(run / f'{stem}-{suffix}.png'), img):
                            raise RuntimeError('Could not save capture image (disk full?)')
                    if point is None:
                        failed.append(index)
                    else:
                        x, y, peak = point
                        accepted[index] = dict(index=index, angle=angle, x=x, y=y, peak=peak)
                        write_csv(run / f'view-{angle}.csv', [accepted[i] for i in sorted(accepted)])
                        cv.circle(lit, (round(x), round(y)), 6, (0, 255, 0), 2)
                    cv.putText(lit, f'{angle} deg LED {index}: {"OK" if point else "RETRY"}',
                               (10, 25), cv.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
                    cv.imshow('Capture — Q aborts and saves progress', lit)
                    if cv.waitKey(1) & 255 == ord('q'):
                        raise KeyboardInterrupt
                    print(f'\rView {angle}: LED {index+1}/{args.count}; failed {len(failed)}', end='', flush=True)
                worker.light(-1)
                if accepted:
                    write_csv(run / f'view-{angle}.csv', [accepted[i] for i in sorted(accepted)])
                print(f'\nFailed LEDs: {failed}')
                answer = input('Enter to accept view; R retries failed LEDs; A recaptures all; Q aborts: ').strip().lower()
                if answer == 'q':
                    return
                if answer == 'a':
                    accepted = {}
                    pending = list(range(args.count))
                elif answer == 'r':
                    pending = failed
                else:
                    pending = []
            rows.extend(accepted.values())
            if rows:
                write_csv(run / 'observations.csv', rows)
        worker.light(-1)
        worker.close()
        worker = None
        coordinates = reconstruct(rows, args.count, axis_x, args.max_residual)
        candidate = run / 'final_coords.csv'
        write_csv(candidate, coordinates)
        # Review orthographic projections before the explicit installation step.
        review = np.zeros((600, 1200, 3), dtype='uint8')
        for panel, (horizontal, vertical) in enumerate([('x', 'y'), ('z', 'y'), ('x', 'z')]):
            xs = [row[horizontal] for row in coordinates]
            ys = [row[vertical] for row in coordinates]
            scale = min(340 / (max(xs)-min(xs)), 500 / (max(ys)-min(ys)))
            cv.putText(review, f'{horizontal} / {vertical}', (panel*400+20, 30),
                       cv.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            for row in coordinates:
                point = (int(panel*400+30+(row[horizontal]-min(xs))*scale),
                         int(560-(row[vertical]-min(ys))*scale))
                cv.circle(review, point, 2, (0, 220, 100), -1)
        cv.imwrite(str(run / 'review.png'), review)
        cv.imshow('Reconstruction: front, side, top. Press any key to continue.', review)
        cv.waitKey(0)
        cv.destroyAllWindows()
        print(f'\nCandidate: {candidate}\nReview saved images, per-view detections and coordinates before installing.')
        print('A calibration can pass consistency checks yet be mirrored/scaled incorrectly if rotation or camera setup was wrong.')
        if input('Type INSTALL to back up and replace BOTH local coordinate CSVs; anything else leaves a candidate only: ').strip() == 'INSTALL':
            for folder in ('lights', 'web'):
                target = ROOT / folder / 'final_coords.csv'
                if target.exists():
                    shutil.copy2(target, run / f'previous-{folder}-coords.csv')
                shutil.copy2(candidate, target)
            print('Installed locally. Run bash scripts/pi-sync.sh preview then push to upload; nothing is started.')
    finally:
        if worker is not None:
            worker.close()
        camera.release()
        cv.destroyAllWindows()
        print(f'\nSession files retained at {run}')


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nCalibration cancelled; existing coordinates retained unless installation already completed.', file=sys.stderr)
        sys.exit(130)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f'Calibration stopped: {exc}', file=sys.stderr)
        sys.exit(1)
