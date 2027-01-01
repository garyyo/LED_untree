"""Scheduled seeking uses the real animation clock contract, without hardware."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lights'))
import pattern_containers as patterns


class ClockProbe(patterns.AnimationContainer):
    def animate(self, delta_time, program_time, real_time, **kwargs):
        return self.internal_time, program_time, delta_time, real_time


class ScheduleSyncTests(unittest.TestCase):
    def setUp(self):
        self.coords = np.array([[0., 0., 0.], [1., 1., 1.]])

    def sequence(self, sync=True, offset=0, scheduled=True):
        return patterns.AnimationSequencer(self.coords, sequence=[
            patterns.SequenceItem(ClockProbe, 100),
            patterns.SequenceItem(ClockProbe, 20, time=100 if scheduled else None,
                                  offset=offset, sync_to_schedule=sync),
        ])

    def test_late_start_and_subsequent_frames_align_both_clocks_with_offset(self):
        seq = self.sequence(offset=3)
        self.assertEqual(seq(.25, 999, 110), (13, 13, .25, 110))
        self.assertEqual(seq(.25, 999, 110.25), (13.25, 13.25, .25, 110.25))
        self.assertEqual(seq(.25, 999, 115), (18, 18, .25, 115))

    def test_early_start_and_exact_schedule_boundaries(self):
        seq = self.sequence()
        seq(.25, 0, 99)
        self.assertEqual(seq.sequence_list[1].animation.internal_time, 0)
        self.assertEqual(seq(.25, 0, 100), (0, 0, .25, 100))
        self.assertEqual(seq(.25, 0, 119.75)[:2], (19.75, 19.75))
        seq(.25, 0, 120)
        self.assertEqual(seq.sequence_list[1].animation.internal_time, 19.75)

    def test_default_keeps_existing_accumulated_clock(self):
        seq = self.sequence(sync=False, offset=3)
        self.assertEqual(seq(.25, 0, 110), (.25, 13, .25, 110))

    def test_flag_does_not_change_unscheduled_playback(self):
        seq = self.sequence(scheduled=False, offset=3)
        seq(100, 0, 1000)
        self.assertEqual(seq.sequence_list[1].animation.internal_time, 100)

    def test_supernova_late_frame_matches_same_frame_after_running_from_start(self):
        with patch.object(patterns, 'next_new_year', return_value=patterns.datetime.datetime(2027, 1, 1)):
            np.random.seed(5)
            early = patterns.new_year_sequence(self.coords.copy())
            np.random.seed(5)
            late = patterns.new_year_sequence(self.coords.copy())
        item = early.sequence_list[1]
        self.assertTrue(item.sync_to_schedule)
        self.assertFalse(early.sequence_list[2].sync_to_schedule)
        start = item.time
        # Render from the start with coarse frames; compare the real Supernova output.
        for elapsed in range(1801):
            early(1, elapsed, start + elapsed)
        for elapsed in (1800, 3000, 3584, 3589.5):
            a = early(.02, elapsed, start + elapsed)
            b = late(.02, 0, start + elapsed)
            np.testing.assert_allclose(a, b)
            self.assertAlmostEqual(late.sequence_list[1].animation.internal_time, elapsed)
        found = late.find_scheduled(.02, start + 3590)
        self.assertIsInstance(found[0].animation, patterns.CountdownAnimation)
        self.assertEqual(found[2], 0)


if __name__ == '__main__':
    unittest.main()
