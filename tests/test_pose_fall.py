from decimal import Decimal
import unittest

import cv2
import numpy as np

from src.pose_fall import ANCHORS, FallRule, PERSON, POSE, POLICY, pose_warp
from src.evaluate_pose_fall import score_pose


class PoseTests(unittest.TestCase):
    def point(self, height, vertical, x=100):
        return np.array([x, height]), 45, vertical

    def test_rotation_maps_reference_body_point_to_vertical(self):
        center, side = np.array([100, 64]), np.array([140, 64])
        m = pose_warp(center, side, 40, cv2)
        np.testing.assert_allclose(m @ [100, 64, 1], [128, 128], atol=1e-8)
        np.testing.assert_allclose(m @ [140, 64, 1], [128, 0], atol=1e-8)
        self.assertEqual(ANCHORS.shape, (2254, 2))
        np.testing.assert_allclose(ANCHORS[1568], [1/28, 1/28])

    def test_sustained_descent_emits_alarm_and_upright_resets(self):
        r = FallRule()
        for t, y, v in [(0, 75, 1), (.12, 91, .75), (.24, 117, .40), (.38, 122, .35)]:
            self.assertEqual(r.step(t, self.point(y, v)), 'observed')
        self.assertEqual(r.step(.48, self.point(120, .3)), 'alarm')
        self.assertEqual(r.step(.58, self.point(95, .9)), 'observed')

    def test_no_alarm_from_already_horizontal_or_pure_bending(self):
        r = FallRule()
        for k in range(12):
            self.assertNotEqual(r.step(k/10, self.point(99, .25)), 'alarm')
        r = FallRule()
        r.step(0, self.point(75, .95))
        for k in range(1, 12):
            self.assertNotEqual(r.step(k/10, self.point(82, .15)), 'alarm')

    def test_gap_does_not_connect_two_people_or_count_as_safe(self):
        r = FallRule()
        r.step(0, self.point(75, .95))
        self.assertEqual(r.step(.38, None), 'unknown')
        self.assertEqual(r.step(.48, self.point(125, .3)), 'observed')
        self.assertEqual(r.step(.62, self.point(125, .3)), 'observed')
        self.assertEqual(r.step(.76, self.point(125, .3)), 'observed')
        r = FallRule()
        r.step(0, self.point(60, 1, 20))
        for t in (.12, .26, .43):
            self.assertEqual(r.step(t, self.point(124, .2, 300)), 'observed')

    def test_same_clip_rejects_wrong_provenance_and_reports_unknown(self):
        sha = 'c' * 64
        times = [Decimal(t) for t in ('0', '.1', '.3', '.5', '.7')]
        states = ['unknown', 'unknown', 'observed', 'alarm', 'alarm']
        rows = [dict(source_sha256=sha, source_frame=i, policy=POLICY,
                     person_sha256=PERSON, pose_sha256=POSE, state=s)
                for i, s in enumerate(states, 1)]
        result = score_pose(rows, times, sha, Decimal('.35'))
        self.assertEqual(result, dict(detected=True, first_delay_seconds=.15,
                         false_alarm_starts=0, unknown_frames=2, longest_unknown_seconds=.3))
        self.assertEqual(score_pose(rows, times, sha, None)['false_alarm_starts'], 1)
        rows[-1]['pose_sha256'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            score_pose(rows, times, sha, None)
