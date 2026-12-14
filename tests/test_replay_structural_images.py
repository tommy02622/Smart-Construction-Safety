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
