import unittest
from unittest.mock import Mock

import numpy as np

from src import infer_onnx as model


def detections(*items):
    raw = np.zeros((1, 54, 8400), dtype=np.float32)
    for index, (cls, score, xywh) in enumerate(items):
        raw[0, :4, index] = np.asarray(xywh, dtype=np.float32) / model.SIZE
        raw[0, 4 + cls, index] = score
    return raw


class PortableInferenceTests(unittest.TestCase):
    def test_rgb_and_gray_padding(self):
        cv2 = Mock()
        cv2.resize.return_value = np.full((320, 640, 3), [0, 10, 255], np.uint8)
        batch, geo = model.tensor(np.empty((320, 640, 3), np.uint8), cv2)
        self.assertEqual((batch.shape, geo), ((1, 3, 640, 640), (0, 160, 640, 320)))
        np.testing.assert_allclose(batch[0, :, 0, 0], [114 / 255] * 3)
        np.testing.assert_allclose(batch[0, :, 160, 0], [1, 10 / 255, 0])

    def test_classes_nms_thresholds_and_letterbox_inverse(self):
        raw = detections((15, .9, [320, 320, 320, 160]),
                         (15, .8, [320, 320, 320, 160]),
                         (17, .4, [320, 320, 320, 160]),
                         (17, .3, [100, 320, 40, 50]),
                         (11, .3, [320, 320, 320, 160]),
                         (0, .99, [320, 320, 320, 160]))
        hits = model.boxes_from_output(raw, (0, 160, 640, 320), .25, .35)
        self.assertEqual([hit['class_id'] for hit in hits], [15, 17, 11])
        self.assertEqual(hits[0]['xyxy'], [.25, .25, .75, .75])

    def test_clipped_padding_only_boxes_are_dropped(self):
        raw = detections((15, .9, [100, 20, 60, 10]),
                         (15, .9, [100, 165, 60, 20]))
        hits = model.boxes_from_output(raw, (0, 160, 640, 320), .25, .35)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]['xyxy'][1], 0)

    def test_malformed_output_rejected(self):
        for raw in [np.zeros((1, 54, 5)), detections((15, float('nan'), [1, 2, 3, 4])),
                    detections((15, 1.1, [1, 2, 3, 4]))]:
            with self.assertRaises(ValueError):
                model.boxes_from_output(raw, (0, 0, 640, 640), .25, .35)

    def test_portable_aspect_uses_pixel_geometry_and_opt_in_people(self):
        raw = detections((0, .2, [320, 320, 120, 160]),
                         (1, .09, [200, 320, 160, 80]),
                         (15, .9, [320, 320, 320, 160]))
        geometry = (0, 160, 640, 320)
        default = model.boxes_from_output(raw, geometry, .25, .35)
        opt_in = model.boxes_from_output(raw, geometry, .25, .35, include_people=True)
        self.assertEqual([h['class_id'] for h in default], [15])
        self.assertEqual([h['class_id'] for h in opt_in], [15, 0])
        self.assertFalse(model.portable_aspect_fall(opt_in, 1280, 640))
        self.assertTrue(model.portable_aspect_fall(opt_in, 1920, 640))

    def test_fall_confirmation_and_reset(self):
        fall = dict(class_id=17, score=.9, xyxy=[.1, .1, .2, .3])
        other = dict(class_id=17, score=.8, xyxy=[.5, .5, .6, .7])
        tracking = model.FallConfirmation(3)
        for streak in (1, 2, 3):
            hit, = tracking.step([fall])
            self.assertEqual(hit['consecutive_frames'], streak)
            self.assertEqual(hit['confirmed'], streak == 3)
        self.assertFalse(tracking.step([other])[0]['confirmed'])
        self.assertEqual(tracking.step([]), [])
        self.assertEqual(tracking.step([fall])[0]['consecutive_frames'], 1)

    def test_prior_box_is_matched_at_most_once(self):
        box = dict(class_id=17, score=.9, xyxy=[.1, .1, .3, .4])
        tracker = model.FallConfirmation(2)
        tracker.step([box])
        self.assertEqual([d['confirmed'] for d in tracker.step([box, box])], [True, False])


if __name__ == '__main__':
    unittest.main()
