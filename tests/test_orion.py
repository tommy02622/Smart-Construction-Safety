import unittest
from unittest.mock import patch

import numpy as np

from src.orion_board import bench, forward
from src.orion_check import compare, cost
from src.orion_prepare import cfg


class TestOrion(unittest.TestCase):
    def test_cix_adapter(self):
        class Fake:
            def forward(self, data):
                assert data.shape == (1, 3, 512, 512)
                assert data.dtype == np.float32 and data.max() == 1
                return [np.zeros(5 * 5376, dtype=np.float16)]

        self.assertEqual(forward(Fake(), "void", np.full((22, 22, 3), 255, np.uint8))[0], [])

    def test_mismatch(self):
        a = np.zeros((1, 5, 3), np.float32)
        a[0, :, 0] = [100, 100, 50, 50, 0.95]
        b = np.zeros_like(a)
        result = compare(a, b, [0, 0, 512, 512], "void")
        self.assertEqual(result["opening"]["missing"], 1)
        self.assertEqual(compare(b, a, [0, 0, 512, 512], "void")["opening"]["extra"], 1)
        self.assertEqual(compare(a, a, [0, 0, 512, 512], "void")["opening"]["matched"], 1)

    def test_graph(self):
        self.assertIn("X2_1204MP3", cfg("site", 640))
        self.assertEqual(cost("estimated cycle: 9," * 183)["cycle_sum"], 1647)
        with self.assertRaises(ValueError):
            cost("")

    def test_no_fallback(self):
        with patch("platform.machine", return_value="x86_64"):
            with self.assertRaises(RuntimeError):
                bench(None, None, ["void"], 1)
