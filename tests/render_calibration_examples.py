"""Export synthetic fixtures and actual detector/reconstruction measurements.

Usage: .venv-camera/bin/python tests/render_calibration_examples.py
No hardware or camera is opened. Outputs are ignored by Git under calibration-runs.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cv2 as cv
import numpy as np
from synthetic_scene import Scene
from calibrate import detect
from test_calibration_simulation import capture, coordinate_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('calibration-runs/synthetic'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scene = Scene()
    panels, examples = [], []
    cases = [
        ('clean', {}),
        ('noise-blur', dict(noise=10, sigma=2.5, amplitude=120)),
        ('saturated', dict(amplitude=600, sigma=3)),
        ('half-occluded', dict(half_occluded=True)),
        ('fully-occluded', dict(occluded=True)),
        ('equal-reflection', dict(reflection=(45, 20, 1, 1.5))),
        ('larger-reflection', dict(reflection=(45, 20, 1, 3))),
        ('exposure-no-led', dict(occluded=True, exposure=1.5)),
        ('hot-pixel-no-led', dict(occluded=True, hot_pixels=1)),
    ]
    for name, conditions in cases:
        dark, lit, truth = scene.pair(8, 90, **conditions)
        point, diff = detect(cv, np, dark, lit, (0, 0, scene.camera.width, scene.camera.height))
        for suffix, image in [('dark', dark), ('lit', lit), ('diff', diff)]:
            cv.imwrite(str(args.output / f'{name}-{suffix}.png'), image)
        annotated = lit.copy()
        # Blue is geometric location, green is actual algorithm output.
        cv.drawMarker(annotated, tuple(np.rint(truth).astype(int)), (255, 140, 40), cv.MARKER_CROSS, 15, 1)
        if point is not None:
            cv.circle(annotated, tuple(np.rint(point[:2]).astype(int)), 7, (0, 255, 0), 1)
        cv.putText(annotated, name, (8, 22), cv.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        label = 'rejected' if point is None else f'error: {np.linalg.norm(np.array(point[:2])-truth):.2f}px'
        cv.putText(annotated, label, (8, 44), cv.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        panels.append(annotated)
        examples.append(dict(name=name, conditions=conditions, expected_uv=truth.tolist(), detected=point,
                             error_px=None if point is None else float(np.linalg.norm(np.array(point[:2])-truth))))
    cv.imwrite(str(args.output / 'examples.png'), np.vstack([np.hstack(panels[i:i+3]) for i in range(0, 9, 3)]))
    metrics = []
    for name, conditions, hidden in [
        ('four_views', {}, None),
        ('noise_blur', dict(noise=10, sigma=2.5, amplitude=120, exposure=1.03), None),
        ('one_occluded_view', dict(noise=5), lambda i, a: a == (i % 4)*90),
        ('two_adjacent_views', dict(noise=5), lambda i, a: a in (180, 270)),
    ]:
        rows, localization, missed = capture(scene, hidden=hidden, **conditions)
        errors = coordinate_errors(scene, rows)
        metrics.append(dict(case=name, accepted_views=len(rows), missed_visible=len(missed),
                            max_2d_error_px=max(localization), max_3d_error_m=float(max(errors)),
                            rms_3d_error_m=float(np.sqrt(np.mean(errors**2)))))
    # Preserve geometry independently, so future recognizers can reuse fixtures.
    with (args.output / 'ground_truth.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index', 'x_m', 'y_m', 'z_m'])
        writer.writerows((i, *point) for i, point in enumerate(scene.points))
    result = dict(seed=scene.seed, camera=vars(scene.camera), examples=examples, reconstruction=metrics)
    (args.output / 'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(metrics, indent=2))
    print(f'Examples: {args.output / "examples.png"}')


if __name__ == '__main__':
    main()
