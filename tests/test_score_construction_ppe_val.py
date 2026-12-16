import unittest

from src.score_construction_ppe_val import ground_truth, score_image


class ConstructionPPEValTest(unittest.TestCase):
    def test_known_class_mapping_and_actual_letterbox_area(self):
        items = ground_truth(b'0 .2 .2 .04 .04\n2 .5 .5 .15 .2\n6 .8 .8 .05 .05', 1280, 640)
        self.assertEqual([i['label'] for i in items], ['safety_helmet', 'safety_jacket'])
        self.assertEqual([i['small'] for i in items], [True, False])

    def test_confidence_sorted_one_to_one_with_small_truth_denominator(self):
        truth = ground_truth(b'0 .2 .2 .04 .04\n0 .8 .8 .15 .15\n2 .6 .6 .2 .2', 640, 640)
        p = dict(label='safety_helmet', score=.7, xyxy=truth[0]['xyxy'])
        rows = score_image(truth, [p, {**p, 'score': .5}])
        self.assertEqual(rows['safety_helmet'], dict(tp=1, fp=1, fn=1, small_tp=1, small_support=1))
        self.assertEqual(rows['safety_jacket'], dict(tp=0, fp=0, fn=1, small_tp=0, small_support=0))

    def test_do_not_match_across_classes(self):
        truth = ground_truth(b'0 .2 .2 .1 .1', 640, 640)
        rows = score_image(truth, [dict(label='safety_jacket', score=.7, xyxy=truth[0]['xyxy'])])
        self.assertEqual(rows['safety_helmet']['fn'], 1)
        self.assertEqual(rows['safety_jacket']['fp'], 1)
