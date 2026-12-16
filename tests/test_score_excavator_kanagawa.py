import unittest

from src.score_excavator_kanagawa import match, normalize


class KanagawaMatchingTest(unittest.TestCase):
    def setUp(self):
        self.a = [.1, .1, .3, .3]
        self.b = [.6, .1, .8, .3]
        self.edge = [.4, .8, .6, 1.]

    @staticmethod
    def pred(box, score):
        return dict(xyxy=box, score=score)

    def test_two_targets_each_can_match_once(self):
        preds = [self.pred(self.a, .8), self.pred(self.b, .9), self.pred(self.a, .7)]
        self.assertEqual(match([self.a, self.b], [], preds), dict(tp=2, fp=1, fn=0, ignored=0))

    def test_counts_missing_target_and_false_box(self):
        preds = [self.pred(self.a, .9), self.pred([.1, .6, .3, .8], .8)]
        self.assertEqual(match([self.a, self.b], [], preds), dict(tp=1, fp=1, fn=1, ignored=0))

    def test_ignores_only_box_overlapping_cutoff_region(self):
        preds = [self.pred([.45, .85, .52, .9], .9), self.pred([.15, .75, .55, .85], .8)]
        self.assertEqual(match([], [self.edge], preds), dict(tp=0, fp=1, fn=0, ignored=1))

    def test_target_duplicate_does_not_disappear_into_ignore(self):
        preds = [self.pred(self.edge, .9), self.pred(self.edge, .8)]
        self.assertEqual(match([self.edge], [self.edge], preds), dict(tp=1, fp=1, fn=0, ignored=0))

    def test_preview_coordinates_scale_exactly(self):
        self.assertEqual(normalize([120, 27, 360, 270]), [.25, .1, .75, 1.])
        with self.assertRaises(ValueError):
            normalize([120, 27, 481, 270])


if __name__ == '__main__':
    unittest.main()
