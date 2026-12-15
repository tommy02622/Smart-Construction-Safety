import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
import io

from src.replay_custom_zone import classify, contains, load_polygon, main


class TestCustomZone(unittest.TestCase):
    def setUp(self):
        self.zone = load_polygon([[.2, .3], [.8, .3], [.8, .8], [.2, .8]])

    def test_concavity_boundary_and_winding(self):
        polygon = load_polygon([[.1, .1], [.9, .1], [.9, .9], [.5, .5], [.1, .9]])
        for ordered in (polygon, polygon[::-1]):
            self.assertFalse(contains(ordered, (.5, .8)))
            self.assertTrue(contains(ordered, (.5, .5)))
            self.assertTrue(contains(ordered, (.2, .2)))

    def test_invalid_polygons(self):
        for points in ([[0, 0], [1, 1], [0, 1], [1, 0]],
                       [[0, 0], [.5, 0], [1, 0], [1, 1]],
                       [[0, 0], [1, 0], [1, 0], [1, 1]],
                       [[0, 0], [1, 0], [True, 1]],
                       [[0, 0], [1, 0], [float('nan'), 1]],
                       [[0, 0], [1, 0], [1.1, 1]],
                       [[.1, .2], [.2, .1], [.8, .1], [.4, .2], [.25, .2]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                load_polygon(points)

    def test_ground_point_not_center_and_touch_counts_inside(self):
        result = classify(self.zone, [{'bbox_xyxy': [40, 0, 60, 80]}], 100, 100)
        self.assertEqual(result['state'], 'inside_detected')
        self.assertEqual(result['people'][0]['ground_proxy_xy'], [.5, .8])
        # The box overlaps the zone but its lower edge is outside it.
        result = classify(self.zone, [{'bbox_xyxy': [40, 60, 60, 90]}], 100, 100)
        self.assertEqual(result['state'], 'outside_only_observed')

    def test_clipped_bottom_and_side_are_unknown(self):
        hits = [{'bbox_xyxy': [45, 50, 60, 99]}, {'bbox_xyxy': [0, 20, 45, 50]}]
        result = classify(self.zone, hits, 100, 100)
        self.assertEqual(result['state'], 'position_unknown')
        self.assertEqual(result['counts']['unknown'], 2)
        self.assertIsNone(result['people'][1]['ground_proxy_xy'])
        hits.append({'bbox_xyxy': [25, 20, 45, 50]})
        self.assertEqual(classify(self.zone, hits, 100, 100)['state'], 'inside_detected')

    def test_no_detections_is_not_clearance(self):
        self.assertEqual(classify(self.zone, [], 100, 100)['state'], 'no_detection')

    def test_mismatched_source_emits_no_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            media, zone = Path(tmp)/'source.jpg', Path(tmp)/'zone.json'
            media.write_bytes(b'actual')
            zone.write_text(json.dumps({'source_sha256': hashlib.sha256(b'other').hexdigest(),
                                        'polygon_xy': self.zone}))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = main(['--input', str(media), '--zone', str(zone), '--model', 'unused'])
            self.assertEqual(code, 2)
            self.assertEqual(out.getvalue(), '')
            self.assertIn('source SHA-256 mismatch', err.getvalue())


if __name__ == '__main__':
    unittest.main()
