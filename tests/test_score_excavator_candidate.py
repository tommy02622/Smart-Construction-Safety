from pathlib import Path
import unittest

import numpy as np

from src.score_excavator_candidate import EXCAVATOR, normalized, pick_frames, score_frame
from src.score_ppe_yolov8_pilot import decode


class ExcavatorCandidateTests(unittest.TestCase):
    def test_original_label_unletterboxes_before_comparison(self):
        self.assertEqual(normalized([0, 140, 640, 500], (0, 140, 640, 360)), [0, 0, 1, 1])
        self.assertEqual(normalized([-10, 100, 650, 600], (0, 140, 640, 360)), [0, 0, 1, 1])

    def test_matched_object_never_counts_twice(self):
        box = [.1,.2,.7,.8]
        detections = [dict(xyxy=box, score=.73), dict(xyxy=box, score=.92)]
        self.assertEqual(score_frame(box, detections), dict(tp=1, fp=1, fn=0))
        self.assertEqual(score_frame(None, detections), dict(tp=0, fp=2, fn=0))
        self.assertEqual(score_frame(box, []), dict(tp=0, fp=0, fn=1))

    def test_candidate_excavator_class_is_separate_from_ppe(self):
        out = np.zeros((1,18,8400), dtype='float32')
        out[0,:4,0] = [320,320,220,120]; out[0,4+8,0] = .91
        out[0,:4,1] = [510,310,50,40]; out[0,4+1,1] = .83
        self.assertEqual([x['label'] for x in decode(out,(640,640,1,0,0),classes=EXCAVATOR)], ['excavator'])
        self.assertEqual([x['label'] for x in decode(out,(640,640,1,0,0))], ['safety_helmet'])

    def test_hash_mismatch_is_rejected_before_decode(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            p = Path(d)/'file.webm'
            p.write_bytes(b'test')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                pick_frames(p, '0'*64,{1})
