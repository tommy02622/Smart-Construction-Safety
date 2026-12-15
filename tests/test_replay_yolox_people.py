import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from src.evaluate_people_counts import evaluate, validate_manifest
from src.replay_yolox_people import YOLOX_PERSON_SHA256, decode, letterbox, load_detector


class ReplayYoloXTests(unittest.TestCase):
    def test_pins_before_parsing_onnx(self):
        with tempfile.TemporaryDirectory() as root:
            invalid = Path(root) / 'model.onnx'
            invalid.write_bytes(b'not ONNX')
            with patch('cv2.dnn.readNetFromONNX') as reader, self.assertRaises(ValueError):
                load_detector(invalid)
            reader.assert_not_called()

    def test_rgb_letterbox(self):
        bgr = np.full((20, 40, 3), [10, 20, 30], dtype=np.uint8)
        tensor, ratio = letterbox(bgr)
        self.assertEqual(ratio, 16)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor[0, :, 0, 0].tolist(), [30, 20, 10])
        self.assertEqual(tensor[0, :, 635, 0].tolist(), [114, 114, 114])

    def test_decode_nms_and_ignore_nonperson(self):
        tensor = np.zeros((1, 8400, 85), dtype=np.float32)
        tensor[0, 0, :7] = [4, 4, 1, 1, .95, .95, .1]
        tensor[0, 1, :7] = [3, 4, 1, 1, .9, .9, .1]
        tensor[0, 2, :7] = [4, 4, 1, 1, .9, .91, .92]
        tensor[0, 3, :7] = [8, 8, 1, 1, .5, .5, .1]
        result = decode(tensor, 1, 640, 640)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0]['score'], .9025)
        self.assertTrue(all(0 <= x <= 640 for x in result[0]['bbox_xyxy']))

    def test_reject_bad_tensor(self):
        with self.assertRaises(ValueError):
            decode(np.zeros((1, 8400, 84)), 1, 10, 10)
        tensor = np.zeros((1, 8400, 85), dtype=np.float32)
        tensor[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode(tensor, 1, 10, 10)

    def test_separate_model_bindings(self):
        manifest = {'source_sha256': 'a' * 64, 'counts': {'1': 0}}
        row = {'source_sha256': 'a' * 64, 'source_frame': 1,
               'model_sha256': YOLOX_PERSON_SHA256, 'people': {'total': 0}}
        self.assertEqual(evaluate(manifest, [row], model_sha256=YOLOX_PERSON_SHA256)['exact'], 1)
        with self.assertRaises(ValueError):
            evaluate(manifest, [row])
        with self.assertRaises(ValueError):
            validate_manifest({**manifest, 'counts': {1: 0}})
