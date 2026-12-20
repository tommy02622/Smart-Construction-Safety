import unittest

import numpy as np

from src.edge_probe import boxes, check_target, preprocess
from src.feature_gallery import check_hits


class TestProbe(unittest.TestCase):
    def test_device_guard(self):
        check_target(dict(system="Linux", compatible="rockchip,rk3588s"))
        for system, soc in [("Linux", "cix,p1"), ("Windows", "rk3588"), ("Linux", "")]:
            with self.assertRaises(RuntimeError):
                check_target(dict(system=system, compatible=soc))

    def test_inputs(self):
        bgr = np.full((4, 8, 3), [5, 25, 40], np.uint8)
        rgb, geo = preprocess(bgr, 8, "uint8")
        floats, _ = preprocess(bgr, 8, "unit")
        cpu, _ = preprocess(bgr, 8, "cpu")
        self.assertEqual(geo, (0, 2, 8, 4))
        self.assertEqual(rgb[0, 2, 2].tolist(), [40, 25, 5])
        np.testing.assert_allclose(cpu, floats.transpose(0, 3, 1, 2))
        np.testing.assert_allclose(floats, rgb / 255)

    def test_archive_and_site(self):
        geo = (0, 0, 640, 640)
        for task, channels, side in [("archive", 54, 1), ("site", 10, 640)]:
            raw = np.zeros((1, channels, 2), np.float32)
            raw[0, :4, 0] = side / 2
            raw[0, 4, 0] = 0.9
            output = boxes([np.zeros((1, 32, 160, 160)), raw.transpose(0, 2, 1)], geo, task)
            self.assertEqual(output[0][0], 0)
            self.assertEqual(output[0][1]["box"], [0.25, 0.25, 0.75, 0.75])
            check_hits([[0.25, 0.25, 0.75, 0.75]], [output[0][1]])
            with self.assertRaises(ValueError):
                check_hits([[0, 0, 0.1, 0.1]], [output[0][1]])
        with self.assertRaises(ValueError):
            boxes([raw], geo, "archive")
