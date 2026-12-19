import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.benchmark_floor import CONTROLS, GOLD
from src.benchmark_site import decode, match, people, summary
from src.floor_data import NEG, TRAIN, VAL, box
from src.posture_check import transition
from src.train_motion import probability, summarize
from src.use_retrained import verified


class RetrainingTests(unittest.TestCase):
    def test_same_relative_box_from_two_export_formats(self):
        old = np.zeros((1, 54, 1))
        old[0, :4, 0] = [0.5, 0.5, 0.5, 0.25]
        old[0, 19, 0] = 0.9
        new = np.array([256.0, 256.0, 256.0, 128.0, 0.9]).reshape(1, 5, 1)
        target = [{"box": [0.25, 0.25, 0.75, 0.75], "score": 0.9}]
        self.assertEqual(decode((old, (0, 160, 640, 320)), [15], 18, legacy=True), target)
        self.assertEqual(decode((new, (0, 128, 512, 256)), [0], 1), target)

    def test_nms_and_ppe_threshold(self):
        raw = np.array([[200, 200, 40, 40, 0.31], [201, 201, 40, 40, 0.34]], float).T[None]
        self.assertEqual(len(decode((raw, (0, 0, 448, 448)), [0], 1)), 1)
        self.assertFalse(decode((raw, (0, 0, 448, 448)), [0], 1, 0.35))
        raw[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode((raw, (0, 0, 448, 448)), [0], 1)

    def test_one_truth_cannot_match_twice(self):
        x = [0.2, 0.2, 0.6, 0.6]
        self.assertEqual(match([x], [{"box": x, "score": 0.7}] * 2)[:3], (1, 1, 0))
        self.assertIsNone(summary([{"gt": [], "hits": []}], "hits")["recall"])

    def test_truncated_ground_point_is_excluded(self):
        r = people([{"gt": [[0, 0, 0.7, 0.8]], "before": []}], "before")
        self.assertEqual(r["mae"], 1)
        self.assertEqual(r["zone"]["excluded"], 1)

    def test_no_annotation_id_reuse(self):
        ids = [*TRAIN, *NEG, *VAL, *GOLD, *CONTROLS, 2, 147]
        self.assertEqual(len(ids), len(set(ids)))
        for coords in [*TRAIN.values(), *VAL.values(), *GOLD.values()]:
            if coords:
                a, b, c, d = box(coords)
                self.assertTrue(0 <= a < c <= 1 and 0 <= b < d <= 1)

    def test_posture_reset_and_persistence(self):
        high = (0.4, 0.35, 0.2, 0.65, 0.5)
        low = (0.41, 0.7, 0.5, 0.2, 2.0)
        self.assertEqual(transition([high, low, low, low]), 4)
        self.assertIsNone(transition([high, None, low, low, low]))
        self.assertIsNone(transition([high, low, low]))
        self.assertIsNone(transition([low] * 8))

    def test_motion(self):
        with self.assertRaises(ValueError):
            summarize([[1]] * 2)
        self.assertEqual(summarize([[1] * 13] * 5).shape, (78,))
        self.assertAlmostEqual(
            probability([2], {"mean": [2], "scale": [1], "weights": [1], "intercept": 0}), 0.5
        )

    def test_reject_weight_substitution(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "sha256.json").write_text(json.dumps({"void.onnx": "0" * 64}))
            (folder / "void.onnx").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verified(folder, "void.onnx")
