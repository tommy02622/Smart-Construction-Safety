import unittest

from src.fall_review import first_trigger, stamp


class FallReviewTests(unittest.TestCase):
    def test_three_consecutive_scores(self):
        trace = [dict(t=i, score=s) for i, s in enumerate([0.6, 0.7, 0.2, 0.5, 0.6, 0.9, 0.3])]
        self.assertIsNone(first_trigger(trace[:5]))
        self.assertEqual(first_trigger(trace), 5)

    def test_timestamp(self):
        self.assertEqual(stamp(2.704234), "0:00:02.70")
        self.assertEqual(stamp(59.999), "0:01:00.00")
