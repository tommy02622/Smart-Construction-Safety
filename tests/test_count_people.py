"""Tests for opt-in portable per-frame person counts."""
import unittest

from src.infer_onnx import count_people


class CountPeopleTests(unittest.TestCase):
    def test_both_people_classes_count_and_other_classes_ignored(self):
        hits = [
            {'class_id': 0, 'score': .92, 'xyxy': [.1, .1, .2, .4]},
            {'class_id': 1, 'score': .25, 'xyxy': [.5, .2, .7, .8]},
            {'class_id': 13, 'score': .95, 'xyxy': [.1, .1, .2, .4]},
            {'class_id': 17, 'score': .95, 'xyxy': [.1, .1, .2, .4]},
        ]
        self.assertEqual(count_people(hits),
                         {'worker': 1, 'signal_man': 1, 'total': 2, 'boxes': hits[:2]})

    def test_count_threshold_is_independent_of_fall_baseline(self):
        hits = [{'class_id': 0, 'score': .24999}, {'class_id': 1, 'score': .1}]
        self.assertEqual(count_people(hits),
                         {'worker': 0, 'signal_man': 0, 'total': 0, 'boxes': []})


class CountReplayTests(unittest.TestCase):
    def test_report_and_reject_unbound_frames(self):
        from src.evaluate_people_counts import ARCHIVE_SHA256, evaluate

        def row(frame, total):
            return {'source_sha256': 'a' * 64, 'model_sha256': ARCHIVE_SHA256,
                    'source_frame': frame, 'people': {'total': total}}

        expected = {'source_sha256': 'a' * 64, 'counts': {'1': 2, '3': 1}}
        a, b = row(1, 1), row(3, 1)
        report = evaluate(expected, [a, b])
        self.assertEqual((report['exact'], report['under'], report['mean_absolute_error']),
                         (1, 1, .5))
        for rows in ([a], [a, a, b], [a, {**b, 'source_sha256': 'b' * 64}]):
            with self.assertRaises(ValueError):
                evaluate(expected, rows)


if __name__ == '__main__':
    unittest.main()
