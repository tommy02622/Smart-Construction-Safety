from decimal import Decimal
import unittest

from src.evaluate_pose_fall import evaluate, window_outcome


class FallWindowTests(unittest.TestCase):
    def test_short_followup_is_not_a_completed_miss(self):
        result = {'first_delay_seconds': None}
        onset = Decimal('1.5')
        window = Decimal('2')
        self.assertEqual(window_outcome(result, onset, Decimal('3.49'), window), 'right_censored')
        self.assertEqual(window_outcome(result, onset, Decimal('3.50'), window), 'missed_with_full_window')
        self.assertEqual(window_outcome(result, None, Decimal('3.50'), window), 'not_a_fall')

    def test_detection_counts_even_if_clip_ends_before_window(self):
        onset, window = Decimal('1'), Decimal('2')
        self.assertEqual(window_outcome({'first_delay_seconds': 1.4}, onset, Decimal('2.5'), window),
                         'within_window')
        self.assertEqual(window_outcome({'first_delay_seconds': 2.0}, onset, Decimal('3'), window),
                         'within_window')
        self.assertEqual(window_outcome({'first_delay_seconds': 2.01}, onset, Decimal('4'), window),
                         'late')

    def test_invalid_window_is_refused_before_loading_media(self):
        for window in ('0', '-1', 'NaN', 'Infinity'):
            with self.subTest(window=window), self.assertRaises(ValueError):
                evaluate(None, None, None, None, window_seconds=window)
