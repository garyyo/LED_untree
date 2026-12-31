"""Image-to-3D calibration tests. Run using .venv-camera/bin/python.

Tolerances are declared in pixels/metres, without fitted scale/rotation alignment.
Scene height is 1.6 m; output's known nominal f/d scale is inverted explicitly.
"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import cv2 as cv
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest('Install requirements-camera.txt to run synthetic image tests') from exc
from synthetic_scene import Camera, Scene
from calibrate import detect
from calibration_math import reconstruct


def recognize(scene, index, angle, **conditions):
    dark, lit, truth = scene.pair(index, angle, **conditions)
    camera = scene.camera
    point, _ = detect(cv, np, dark, lit, (0, 0, camera.width, camera.height))
    return point, truth


def capture(scene, angles=(0, 90, 180, 270), hidden=None, **conditions):
    rows, errors, missed = [], [], []
    for angle in angles:
        for index in range(len(scene.points)):
            occluded = hidden is not None and hidden(index, angle)
            point, truth = recognize(scene, index, angle, occluded=occluded, **conditions)
            if occluded and point is not None:
                raise AssertionError(f'False detection for occluded LED {index} at {angle}: {point}')
            if point is None:
                if not occluded:
                    missed.append((index, angle))
            else:
                errors.append(float(np.linalg.norm(np.array(point[:2])-truth)))
                rows.append(dict(index=index, angle=angle, x=point[0], y=point[1]))
    return rows, errors, missed


def coordinate_errors(scene, rows):
    result = reconstruct(rows, len(scene.points), scene.camera.center[0])
    actual = np.array([[r['x'], r['y'], r['z']] for r in result]) / scene.camera.scale
    expected = scene.points.copy()
    expected[:, 1] -= expected[:, 1].min()  # The documented height origin only.
    return np.linalg.norm(actual-expected, axis=1)


class SingleLightSimulationTests(unittest.TestCase):
    def test_subpixel_localization_across_noise_blur_and_brightness(self):
        # 144 independent images, multiple layouts and non-cardinal angles.
        for seed in (7, 17, 39):
            scene = Scene(seed=seed)
            for noise, sigma, amplitude in ((0, .8, 100), (3, 1.5, 170),
                                            (8, 2.5, 100), (12, 3.5, 230)):
                for index in (0, 5, 14, 23):
                    for angle in (0, 37, 143):
                        with self.subTest(seed=seed, noise=noise, sigma=sigma, index=index, angle=angle):
                            point, truth = recognize(scene, index, angle, noise=noise,
                                                     sigma=sigma, amplitude=amplitude)
                            self.assertIsNotNone(point)
                            self.assertLess(np.linalg.norm(np.array(point[:2])-truth), 1.5)

    def test_dark_or_fully_occluded_frames_do_not_invent_a_light(self):
        for seed in range(10):
            scene = Scene(seed=seed)
            for noise in (0, 3, 8, 12):
                with self.subTest(seed=seed, noise=noise):
                    point, _ = recognize(scene, 5, 90, noise=noise, occluded=True)
                    self.assertIsNone(point)

    def test_transient_hot_pixels_do_not_override_the_led(self):
        for seed in (3, 7, 19):
            scene = Scene(seed=seed)
            point, truth = recognize(scene, 12, 90, hot_pixels=25)
            self.assertIsNotNone(point)
            self.assertLess(np.linalg.norm(np.array(point[:2])-truth), 1.5)

    def test_saturation_and_bloom_keep_the_center(self):
        scene = Scene()
        for sigma in (1, 2.5, 4):
            point, truth = recognize(scene, 2, 37, amplitude=600, sigma=sigma, noise=5)
            self.assertIsNotNone(point)
            self.assertLess(np.linalg.norm(np.array(point[:2])-truth), 1.5)

    def test_partial_occlusion_has_bounded_localization_bias(self):
        scene = Scene()
        point, truth = recognize(scene, 8, 90, half_occluded=True, sigma=1.5)
        self.assertIsNotNone(point)
        self.assertLess(np.linalg.norm(np.array(point[:2])-truth), 2)

    def test_equal_reflection_is_rejected(self):
        point, _ = recognize(Scene(), 8, 90, reflection=(45, 20, 1, 1.5))
        self.assertIsNone(point)

    def test_nonzero_roi_returns_full_image_coordinates(self):
        scene = Scene()
        dark, lit, truth = scene.pair(8, 37)
        roi = (int(truth[0])-20, int(truth[1])-20, 40, 40)
        point, _ = detect(cv, np, dark, lit, roi)
        self.assertIsNotNone(point)
        self.assertLess(np.linalg.norm(np.array(point[:2])-truth), 1.5)
        point, _ = detect(cv, np, dark, lit, (5, 5, 70, 70))
        self.assertIsNone(point)


class ImageTo3DSimulationTests(unittest.TestCase):
    def test_perspective_four_views_recover_layout_within_25mm(self):
        for seed in (7, 17, 39):
            with self.subTest(seed=seed):
                scene = Scene(seed=seed)
                rows, errors, missed = capture(scene)
                self.assertEqual(missed, [])
                self.assertLess(max(errors), 1.5)
                self.assertLess(max(coordinate_errors(scene, rows)), .025)

    def test_noisy_blurred_perspective_views_recover_within_30mm(self):
        scene = Scene(seed=39)
        rows, errors, missed = capture(scene, noise=10, sigma=2.5, amplitude=120, exposure=1.03)
        self.assertEqual(missed, [])
        self.assertLess(max(errors), 1.5)
        self.assertLess(max(coordinate_errors(scene, rows)), .030)

    def test_one_occluded_angle_per_led_recovers_within_60mm(self):
        scene = Scene()
        hidden = lambda index, angle: angle == (index % 4)*90
        rows, _, missed = capture(scene, hidden=hidden, noise=5)
        self.assertEqual(missed, [])
        self.assertEqual(len(rows), len(scene.points)*3)
        self.assertLess(max(coordinate_errors(scene, rows)), .060)

    def test_two_adjacent_visible_views_recover_within_80mm(self):
        scene = Scene()
        rows, _, missed = capture(scene, hidden=lambda i, a: a in (180, 270), noise=5)
        self.assertEqual(missed, [])
        self.assertLess(max(coordinate_errors(scene, rows)), .080)

    def test_only_opposite_views_cannot_determine_depth(self):
        scene = Scene(count=8)
        rows, _, _ = capture(scene, hidden=lambda i, a: a in (90, 270))
        with self.assertRaisesRegex(ValueError, 'both horizontal axes'):
            coordinate_errors(scene, rows)

    def test_led_hidden_in_every_view_blocks_installation(self):
        scene = Scene(count=8)
        rows, _, _ = capture(scene, hidden=lambda i, a: i == 2)
        with self.assertRaisesRegex(ValueError, 'LED 2: fewer than two'):
            coordinate_errors(scene, rows)

    def test_shuffled_observations_preserve_led_identity(self):
        scene = Scene(count=12)
        rows, _, _ = capture(scene)
        expected = coordinate_errors(scene, rows)
        np.random.default_rng(144).shuffle(rows)
        np.testing.assert_allclose(coordinate_errors(scene, rows), expected, atol=1e-12)

    def test_close_camera_perspective_is_rejected(self):
        # Keep the same apparent size while increasing perspective distortion.
        # This tests a known model boundary, not sensor noise resistance.
        scene = Scene(camera=Camera(distance=1.8, focal=135))
        rows, _, missed = capture(scene)
        self.assertEqual(missed, [])
        with self.assertRaisesRegex(ValueError, 'inconsistent views'):
            coordinate_errors(scene, rows)

    def test_nan_coordinate_is_rejected(self):
        scene = Scene(count=8)
        rows, _, _ = capture(scene)
        rows[0]['x'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            coordinate_errors(scene, rows)


class KnownDetectorLimitations(unittest.TestCase):
    """Desired behavior, currently failing: do not mistake clutter for the LED.

    expectedFailure records these openly without making unrelated tests unusable.
    A detector fix produces an unexpected success until the decorator is removed.
    """
    @unittest.expectedFailure
    def test_larger_reflection_must_not_be_accepted_as_the_led(self):
        point, truth = recognize(Scene(), 8, 90, reflection=(45, 20, 1, 3))
        self.assertTrue(point is None or np.linalg.norm(np.array(point[:2])-truth) < 1.5,
                        f'Reflection accepted at {point}, true LED at {truth}')

    @unittest.expectedFailure
    def test_exposure_jump_without_led_must_not_create_a_detection(self):
        point, _ = recognize(Scene(), 8, 90, occluded=True, exposure=1.5)
        self.assertIsNone(point, f'Static room detail accepted after exposure change: {point}')

    @unittest.expectedFailure
    def test_single_hot_pixel_without_led_must_not_create_a_detection(self):
        point, _ = recognize(Scene(), 8, 90, occluded=True, hot_pixels=1)
        self.assertIsNone(point, f'Sensor defect accepted: {point}')
