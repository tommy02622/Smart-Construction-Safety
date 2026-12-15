import unittest

import numpy as np

from src.score_ppe_yolov8_pilot import decode, score


class TestPPEPilot(unittest.TestCase):
    def test_class_aware_nms_and_preferred_class(self):
        raw = np.zeros((1, 18, 8400), np.float32)
        raw[0, :4, :4] = np.asarray([[320, 320, 64, 64]]*4).T
        raw[0, 5, :4] = [.9, .8, 0, .6]
        raw[0, 7, 2] = .7
        raw[0, 4, 3] = .95  # non-PPE class wins, not a helmet proposal
        out = decode(raw, (1280, 720, .5, 0, 140))
        self.assertEqual([x['label'] for x in out], ['safety_helmet', 'safety_jacket'])
        np.testing.assert_allclose(out[0]['xyxy'], [.45, 148/360, .55, 212/360])

    def test_score_penalizes_extra_box(self):
        box = [.1, .2, .3, .4]
        truth = [dict(label='safety_helmet', xyxy=box)]
        pred = [dict(label='safety_helmet', xyxy=box, score=c) for c in [.8, .9]]
        self.assertEqual(score(truth, pred)['safety_helmet'], dict(tp=1, fp=1, fn=0))

    def test_bad_output_fails(self):
        raw = np.zeros((1, 18, 8400), np.float32)
        raw[0, 4, 8] = float('nan')
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            decode(raw, (640, 640, 1, 0, 0))
