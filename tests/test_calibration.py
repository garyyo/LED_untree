import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from calibration_math import reconstruct


class ReconstructionTests(unittest.TestCase):
    def observations(self):
        points = [(-20, 30, 5), (15, 50, -10), (4, 80, 12)]
        return [dict(index=i, angle=a, x=320+x*math.cos(math.radians(a))+z*math.sin(math.radians(a)), y=y)
                for i, (x, y, z) in enumerate(points) for a in (0, 90, 180, 270)]

    def test_known_rotation_and_vertical_axis(self):
        rows = reconstruct(self.observations(), 3, 320)
        for row, expected in zip(rows, [(-20, 50, 5), (15, 30, -10), (4, 0, 12)]):
            for key, value in zip(('x', 'y', 'z'), expected):
                self.assertAlmostEqual(row[key], value)

    def test_missing_led_rejected(self):
        with self.assertRaisesRegex(ValueError, 'fewer than two'):
            reconstruct([r for r in self.observations() if r['index'] != 1], 3, 320)

    def test_opposite_views_are_not_independent(self):
        with self.assertRaisesRegex(ValueError, 'both horizontal axes'):
            reconstruct([r for r in self.observations() if r['angle'] in (0, 180)], 3, 320)

    def test_bad_detection_rejected(self):
        rows = self.observations()
        rows[0]['x'] += 100
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            reconstruct(rows, 3, 320)

    def test_missing_one_view_can_be_reconstructed(self):
        rows = reconstruct([r for r in self.observations() if r['angle'] != 270], 3, 320)
        self.assertAlmostEqual(rows[1]['z'], -10)

class WorkerProtocolTests(unittest.TestCase):
    def test_ack_validation_and_clear_on_eof(self):
        import importlib.util
        import io
        from types import SimpleNamespace
        from unittest.mock import patch
        states = []
        class Strip:
            def __init__(self, **kwargs):
                self.pixels = [0] * kwargs['num']
            def begin(self): pass
            def setPixelColor(self, index, color): self.pixels[index] = color
            def show(self): states.append(self.pixels.copy())
        fake = SimpleNamespace(PixelStrip=Strip, Color=lambda *rgb: 1,
                               ws=SimpleNamespace(WS2811_STRIP_RGB=0))
        path = Path(__file__).resolve().parents[1] / 'lights' / 'positions_server.py'
        spec = importlib.util.spec_from_file_location('worker', path)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        output = io.StringIO()
        with patch.dict(sys.modules, rpi_ws281x=fake), patch.object(sys, 'argv', ['worker', '--count', '3']), \
             patch.object(sys, 'stdin', io.StringIO('1\n99\n-1\n')), patch.object(sys, 'stdout', output), \
             patch.object(worker.signal, 'signal'):
            worker.main()
        self.assertIn('"ok": 1', output.getvalue())
        self.assertIn('"error":', output.getvalue())
        self.assertIn([0, 1, 0], states)
        self.assertEqual(states[-1], [0, 0, 0])

class DetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2
            import numpy
        except ImportError:
            raise unittest.SkipTest('Run with .venv-camera/bin/python for image-detection tests')
        cls.cv, cls.np = cv2, numpy

    def test_single_led_and_dark_frame(self):
        from calibrate import detect
        cv, np = self.cv, self.np
        dark = np.zeros((100, 100, 3), dtype='uint8')
        lit = dark.copy()
        cv.circle(lit, (40, 60), 4, (255, 255, 255), -1)
        point, _ = detect(cv, np, dark, lit, (0, 0, 100, 100))
        self.assertAlmostEqual(point[0], 40)
        self.assertAlmostEqual(point[1], 60)
        point, _ = detect(cv, np, dark, dark, (0, 0, 100, 100))
        self.assertIsNone(point)

    def test_ambiguous_reflection_rejected(self):
        from calibrate import detect
        cv, np = self.cv, self.np
        dark = np.zeros((100, 100, 3), dtype='uint8')
        lit = dark.copy()
        for point in [(20, 20), (70, 70)]:
            cv.circle(lit, point, 4, (255, 255, 255), -1)
        point, _ = detect(cv, np, dark, lit, (0, 0, 100, 100))
        self.assertIsNone(point)


if __name__ == '__main__':
    unittest.main()
