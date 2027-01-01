"""Camera selection must not assume that /dev/video0 is usable."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import calibrate


class CameraSelectionTests(unittest.TestCase):
    def test_auto_uses_accessible_camera_52(self):
        camera = Mock()
        camera.isOpened.return_value = True
        cv = Mock()
        cv.VideoCapture.return_value = camera
        with patch.object(calibrate, 'camera_indices', return_value=[52]):
            self.assertIs(calibrate.open_camera(cv), camera)
        cv.VideoCapture.assert_called_once_with(52)

    def test_failed_device_is_released_before_trying_next(self):
        failed, working = Mock(), Mock()
        failed.isOpened.return_value = False
        working.isOpened.return_value = True
        cv = Mock()
        cv.VideoCapture.side_effect = [failed, working]
        with patch.object(calibrate, 'camera_indices', return_value=[1, 52]):
            self.assertIs(calibrate.open_camera(cv), working)
        failed.release.assert_called_once()

    def test_explicit_camera_does_not_silently_switch_devices(self):
        failed = Mock()
        failed.isOpened.return_value = False
        cv = Mock()
        cv.VideoCapture.return_value = failed
        with self.assertRaisesRegex(RuntimeError, '--list-cameras'):
            calibrate.open_camera(cv, 0)
        cv.VideoCapture.assert_called_once_with(0)
        failed.release.assert_called_once()

    def test_no_accessible_linux_camera_has_clear_error(self):
        with patch.object(calibrate, 'camera_indices', return_value=[]), \
             patch.object(calibrate.sys, 'platform', 'linux'):
            with self.assertRaisesRegex(RuntimeError, 'accessible camera'):
                calibrate.open_camera(Mock())
