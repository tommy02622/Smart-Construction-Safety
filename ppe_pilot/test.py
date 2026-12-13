import unittest

import numpy as np

from ppe_pilot.run import FEATURE_DIM, crop_box, features, fit, metrics, predict


class PPEPilotTests(unittest.TestCase):
    def test_crop_is_clipped_and_bad_size_rejected(self):
        image = np.zeros((100, 80, 3), dtype=np.uint8)
        self.assertEqual(crop_box(image, [0, 0, .3, .3]).shape, (17, 14, 3))
        self.assertIsNone(crop_box(image, [.5, .5, .001, .001]))

    def test_features_are_finite_and_fixed_dimension(self):
        x = features(np.full((31, 23, 3), 100, np.uint8))
        self.assertEqual(x.shape, (FEATURE_DIM,))
        self.assertTrue(np.isfinite(x).all())

    def test_classifier_learns_known_direction(self):
        x = np.array([[-2, 0], [-1, 0], [1, 0], [2, 0]], dtype=np.float32)
        y = np.array([0, 0, 1, 1])
        model = fit(x, y)
        self.assertEqual(predict(model, np.array([[-.5, 0], [.5, 0]])).tolist(), [0, 1])

    def test_metrics_mark_missing_as_positive_and_do_not_invent_precision(self):
        y = np.array([0, 0, 1, 1])
        m = metrics(y, np.array([0, 1, 1, 1]))
        self.assertEqual((m['tp'], m['fp'], m['fn'], m['tn']), (2, 1, 0, 1))
        self.assertEqual(m['balanced_accuracy'], .75)
        empty = metrics(y, np.zeros(4))
        self.assertIsNone(empty['missing_precision'])
        self.assertEqual(empty['missing_recall'], 0)


if __name__ == '__main__':
    unittest.main()
