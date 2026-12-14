from decimal import Decimal
import unittest

from src.evaluate_fall_pilot import score_clip


class FallPilotTests(unittest.TestCase):
    source = 'a' * 64
    model = 'b' * 64
    times = list(map(Decimal, ['0', '.1', '.4', '.51', '.99']))

    def trace(self):
        return [
            dict(source_sha256=self.source, model_sha256=self.model, source_frame=i,
                 aspect_fall=aspect, aspect_people_count=1,
                 fall_candidates=[dict(class_id=17, confirmed=True)] if confirmed else [])
            for i, (aspect, confirmed) in enumerate(
                [(True, False), (True, False), (True, True), (False, True), (False, False)], 1)
        ]

    def test_continuous_pre_onset_alarm_does_not_earn_detection(self):
        result = score_clip(self.trace(), self.times, self.source, self.model, Decimal('.25'))
        self.assertEqual(result['aspect'], dict(detected=False, first_delay_seconds=None,
                                                false_alarm_starts=1))
        self.assertEqual(result['class17'], dict(detected=True, first_delay_seconds=.15,
                                                 false_alarm_starts=0))

    def test_negative_clip_counts_edges_not_active_frames(self):
        result = score_clip(self.trace(), self.times, self.source, self.model, None)
        self.assertEqual(result['aspect']['false_alarm_starts'], 1)
        self.assertEqual(result['class17']['false_alarm_starts'], 1)
        self.assertIsNone(result['aspect']['detected'])

    def test_truncated_reordered_and_swapped_traces_are_rejected(self):
        rows = self.trace()
        for trace, source in ((rows[:-1], self.source), (rows[::-1], self.source), (rows, 'c' * 64)):
            with self.assertRaises(ValueError):
                score_clip(trace, self.times, source, self.model, None)

    def test_invalid_onset_or_duplicate_pts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            score_clip(self.trace(), self.times, self.source, self.model, Decimal('1.0'))
        with self.assertRaisesRegex(ValueError, 'strictly'):
            score_clip(self.trace(), [Decimal(0)] * 5, self.source, self.model, None)
