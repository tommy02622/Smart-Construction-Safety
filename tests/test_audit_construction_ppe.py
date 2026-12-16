import hashlib
from io import BytesIO
import json
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from src.audit_construction_ppe import MANIFEST, audit, boxes, zip_pairs


class ConstructionPPEAudit(unittest.TestCase):
    def fixture(self, *, changed=False, dangling=False, wrong_count=False, traversal=False):
        gray = np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1))
        ok, image = cv2.imencode('.png', gray)
        self.assertTrue(ok)
        data = image.tobytes()
        raw = BytesIO()
        manifest = []
        with ZipFile(raw, 'w') as z:
            for split in ('train', 'val'):
                z.writestr(f'construction-ppe/images/{split}/photo.png', data)
                if not dangling or split != 'val':
                    z.writestr(f'construction-ppe/labels/{split}/photo.txt',
                               '0 .5 .5 .025 .025\n2 .5 .5 .25 .25\n')
                h = '0' * 64 if changed else hashlib.sha256(data).hexdigest()
                manifest.append(dict(split=split, file='photo.png', sha256=h,
                                     annotations=1 if wrong_count else 2, width=64, height=64))
            if traversal:
                z.writestr('construction-ppe/../outside.txt', 'no')
            z.writestr(MANIFEST, '\n'.join(json.dumps(x) for x in manifest))
        return ZipFile(raw)

    def test_count_and_warn_same_image_across_split(self):
        with self.fixture() as f:
            result = audit(f)
        self.assertEqual(result['manifest_image_hash_and_annotation_count_matches'], 2)
        self.assertEqual(result['splits']['val']['boxes']['vest'], 1)
        self.assertEqual(result['splits']['val']['small_box_area_at_640']['helmet'], 1)
        self.assertEqual(result['splits']['val']['small_box_area_at_640']['vest'], 0)
        self.assertEqual(result['cross_split_identical_pairs'], 1)
        self.assertEqual(result['manifest_dimension_mismatches'], 0)
        self.assertFalse(result['scene_disjointness_verified'])
        self.assertFalse(result['has_external_test'])

    def test_rejects_unsafe_members_or_unpaired_labels(self):
        for option, error in [('traversal', 'unsafe'), ('dangling', 'pairing')]:
            with self.subTest(option=option), self.fixture(**{option: True}) as f:
                with self.assertRaisesRegex(ValueError, error):
                    zip_pairs(f)

    def test_verifies_manifest_hash_and_count(self):
        for option, error in [('changed', 'differs from manifest'), ('wrong_count', 'box count')]:
            with self.subTest(option=option), self.fixture(**{option: True}) as f:
                with self.assertRaisesRegex(ValueError, error):
                    audit(f)

    def test_parses_known_ids_and_rejects_invalid_coordinates(self):
        self.assertEqual(boxes(b'11 .5 .5 .5 .4\n'), [(11, .5, .4)])
        for line in (b'0.0 .5 .5 .5 .4', b'12 .5 .5 .5 .4', b'0 nan .5 .5 .4',
                     b'0 .1 .5 .5 .4', b'2 .5 .5 0 1', b'5 .3 .4'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                boxes(line)
