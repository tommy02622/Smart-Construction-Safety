import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from src.replay_structural_images import evaluate_manifest, freeze


class StructuralReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frame = np.zeros((4, 4, 3), np.uint8)
        self.cv2 = Mock(IMREAD_COLOR=1)
        self.cv2.imdecode.return_value = self.frame
        self.images = []
        for name, review, box in (
            ('open', 'boxes', [[0, 0, .8, .8]]),
            ('closed', 'boxes', []),
            ('unknown_extent', 'present_only', None),
        ):
            image = self.root / (name + '.png')
            contents = name.encode()
            image.write_bytes(contents)
            row = dict(id=name, file=image.name, scene=name, review=review,
                       sha256=hashlib.sha256(contents).hexdigest())
            if box is not None:
                row['boxes'] = box
            self.images.append(row)
        self.manifest = dict(images=self.images, class_id=15, score=.25, iou=.50)

    def test_exhaustive_labels_have_separate_scope_from_presence_only(self):
        single = dict(class_id=15, xyxy=[0, 0, .8, .8], score=.8)
        novel = dict(class_id=14, xyxy=[0, 0, .8, .8], score=.8)
        predict = Mock(side_effect=[[single], [novel], [single]])
        report = evaluate_manifest(self.manifest, self.root, self.cv2, predict)
        self.assertEqual(report['scored_images'], 2)
        self.assertEqual((report['metrics']['tp'], report['metrics']['fp']), (1, 0))
        self.assertEqual(report['metrics']['support'], 1)
        self.assertEqual(report['presence_only_images'], 1)
        self.assertTrue(report['images']['unknown_extent']['target_output_present'])
        self.assertNotIn('metrics', report['images']['unknown_extent'])

    def test_same_filename_with_new_bytes_is_rejected(self):
        (self.root / 'open.png').write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            evaluate_manifest(self.manifest, self.root, self.cv2, Mock())

    def test_duplicates_and_unsafe_paths_fail(self):
        copy_row = copy.deepcopy(self.images[0])
        copy_row.update(id='different', file='different.png')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            freeze(self.images + [copy_row])
        copy_row.update(file='../different.png')
        with self.assertRaisesRegex(ValueError, 'filename'):
            freeze(self.images + [copy_row])

    def test_unreviewed_geometry_never_becomes_negative(self):
        row = self.images[-1]
        row['boxes'] = []
        with self.assertRaisesRegex(ValueError, 'present_only'):
            freeze(self.images)

    def test_symlink_escape_is_rejected_before_image_read(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        outside = Path(tmp.name) / 'open.png'
        outside.write_bytes(b'open')
        (self.root / 'open.png').unlink()
        (self.root / 'open.png').symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            evaluate_manifest(self.manifest, self.root, self.cv2, Mock())

    def as_region(self, index, expectation):
        row = self.images[index]
        row.pop('boxes', None)
        row.update(review='region', roi=[.25, .25, .75, .75], expected=expectation)
        return row

    def test_region_only_never_reports_box_precision_or_recall(self):
        first, second = self.as_region(0, 'present'), self.as_region(1, 'absent')
        self.manifest['images'] = [first, second]
        inner = dict(class_id=15, xyxy=[.3, .3, .5, .5], score=.8)
        outer = dict(class_id=15, xyxy=[0, 0, 1, 1], score=.8)
        wrong = dict(class_id=14, xyxy=[.3, .3, .5, .5], score=.9)
        low = dict(class_id=15, xyxy=[.3, .3, .5, .5], score=.24)
        report = evaluate_manifest(self.manifest, self.root, self.cv2, Mock(side_effect=[
            [inner], [outer, wrong, low],
        ]))
        self.assertEqual(report['schema_version'], 2)
        self.assertIsNone(report['metrics'])
        self.assertEqual(report['scored_images'], 0)
        self.assertEqual(report['presence_only_images'], 0)
        self.assertEqual(report['regional_probes'], {
            'present': dict(expected=1, matching=1), 'absent': dict(expected=1, matching=1),
        })
        self.assertEqual(report['images']['closed']['probe']['localized_count'], 0)

    def test_mixed_manifest_keeps_boxes_and_regional_misses_separate(self):
        self.as_region(2, 'present')
        single = dict(class_id=15, xyxy=[0, 0, .8, .8], score=.8)
        report = evaluate_manifest(self.manifest, self.root, self.cv2,
                                   Mock(side_effect=[[single], [], []]))
        self.assertEqual(report['metrics']['tp'], 1)
        self.assertEqual(report['metrics']['fn'], 0)
        self.assertEqual(report['regional_probes']['present'], dict(expected=1, matching=0))

    def test_region_requires_explicit_expected_state_and_valid_coordinates(self):
        row = self.as_region(0, 'unknown')
        with self.assertRaisesRegex(ValueError, 'present/absent'):
            freeze([row])
        row.update(expected='present', roi=[.25, .25, .20, .75])
        with self.assertRaisesRegex(ValueError, 'normalized box'):
            freeze([row])

    def test_region_fields_cannot_be_ignored_on_box_entry(self):
        row = self.images[0]
        row['roi'] = [.2, .2, .8, .8]
        with self.assertRaisesRegex(ValueError, 'only valid for region'):
            freeze([row])
