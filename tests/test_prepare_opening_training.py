import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np

from src.prepare_opening_training import (ARGUS_TEST_ONLY, ARGUS_VISUAL, emit, exclude_frozen_derivatives,
                                          FROZEN, FROZEN_VISUAL, prepare)


class OpeningPackTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = {'schema_version': 1, 'images': []}
        rng = np.random.default_rng(81)
        for split, site in [('train', 'yard-a'), ('train', 'yard-b'), ('val', 'yard-c'), ('test', 'yard-d')]:
            for positive in (True, False):
                key = f'{site}-{int(positive)}'
                path = self.root/(key+'.png')
                gray = rng.integers(0, 256, (48, 48), dtype=np.uint8)
                self.assertTrue(cv.imwrite(str(path), gray))
                self.manifest['images'].append(dict(
                    id=key, file=path.name, site=site, asset=key, split=split,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    license='synthetic-original', credit='procedural QA fixture',
                    training_use_confirmed=True, fully_reviewed=True, rights_basis='generated during test',
                    boxes=[[.25, .125, .75, .625]] if positive else []))

    def test_groups_and_exports_with_blank_negatives(self):
        groups, report = prepare(self.manifest, self.root, synthetic_smoke=True)
        self.assertEqual(report['counts']['train'], dict(sites=2, images=4, positive=2, negative=2, positive_sites=2, boxes=2))
        self.assertEqual(report['class_map']['archived_id'], 15)
        target = self.root/'pack'
        emit(groups, report, target)
        self.assertEqual((target/'labels/train/yard-a-1.txt').read_text(),
                         '0 0.50000000 0.37500000 0.50000000 0.50000000\n')
        self.assertEqual((target/'labels/test/yard-d-0.txt').read_text(), '')
        self.assertTrue(json.loads((target/'audit.json').read_text())['synthetic_smoke'])
        with self.assertRaisesRegex(ValueError, 'new directory'):
            emit(groups, report, target)

    def test_blocks_site_split_leak(self):
        self.manifest['images'][0]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'leakage'):
            prepare(self.manifest, self.root, synthetic_smoke=True)

    def test_blocks_same_asset_renamed_to_other_site(self):
        self.manifest['images'][-1]['asset'] = self.manifest['images'][0]['asset']
        with self.assertRaisesRegex(ValueError, 'leakage'):
            prepare(self.manifest, self.root, synthetic_smoke=True)

    def test_blocks_reencoded_duplicate_across_splits(self):
        first, last = self.manifest['images'][0], self.manifest['images'][-1]
        duplicate = self.root/last['file']
        self.assertTrue(cv.imwrite(str(duplicate), cv.imread(str(self.root/first['file']), cv.IMREAD_GRAYSCALE),
                                  [cv.IMWRITE_PNG_COMPRESSION, 9]))
        last['sha256'] = hashlib.sha256(duplicate.read_bytes()).hexdigest()
        self.assertNotEqual(last['sha256'], first['sha256'])
        with self.assertRaisesRegex(ValueError, 'near-duplicate'):
            prepare(self.manifest, self.root, synthetic_smoke=True)

    def test_protects_frozen_holdout(self):
        self.assertEqual(len(FROZEN), 7)
        self.manifest['images'][0]['sha256'] = sorted(FROZEN)[0]
        with self.assertRaisesRegex(ValueError, 'frozen-holdout'):
            prepare(self.manifest, self.root, synthetic_smoke=True)

    def test_argus_holdout_cannot_appear_in_train_or_validation_or_fake_site(self):
        for split in ('train', 'val', 'test'):
            with self.subTest(split=split):
                row = self.manifest['images'][0]
                row['sha256'] = sorted(ARGUS_TEST_ONLY)[0]
                row['split'], row['site'] = split, 'invented-argus-site'
                with self.assertRaisesRegex(ValueError, 'single reserved test group'):
                    prepare(self.manifest, self.root, synthetic_smoke=True)

    def test_reencoded_frozen_sources_remain_forbidden(self):
        self.assertEqual(len(FROZEN_VISUAL), len(FROZEN))
        for fingerprint in FROZEN_VISUAL:
            for delta in (0, 1, 7):
                with self.subTest(fingerprint=fingerprint, delta=delta):
                    with self.assertRaisesRegex(ValueError, 'existing frozen'):
                        exclude_frozen_derivatives('0' * 64, fingerprint ^ delta)

    def test_argus_near_duplicates_require_exact_reserved_original(self):
        self.assertEqual(len(ARGUS_VISUAL), len(ARGUS_TEST_ONLY))
        for fingerprint in ARGUS_VISUAL:
            with self.assertRaisesRegex(ValueError, 'ARGus holdout derivative'):
                exclude_frozen_derivatives('0' * 64, fingerprint ^ 1)
        # Exact originals remain eligible only via the existing site/split guard.
        for digest, fingerprint in zip(sorted(ARGUS_TEST_ONLY), ARGUS_VISUAL, strict=True):
            exclude_frozen_derivatives(digest, fingerprint)

    def test_real_manifest_enforces_visual_guard_even_in_intake_only(self):
        from unittest.mock import patch
        row = self.manifest['images'][0]
        row.update(license='owner-authorized')
        only = dict(schema_version=1, images=[row])
        with patch('src.prepare_opening_training.checked_media',
                   return_value=(self.root / row['file'], '.png', FROZEN_VISUAL[0])):
            with self.assertRaisesRegex(ValueError, 'existing frozen'):
                prepare(only, self.root, intake_only=True)

    def test_no_synthetic_or_unverified_inputs_in_real_packet(self):
        with self.assertRaisesRegex(ValueError, 'synthetic'):
            prepare(self.manifest, self.root)
        self.manifest['images'][0]['training_use_confirmed'] = False
        with self.assertRaisesRegex(ValueError, 'rights'):
            prepare(self.manifest, self.root, synthetic_smoke=True)
        self.manifest['images'][0]['training_use_confirmed'] = True
        self.manifest['images'][0]['fully_reviewed'] = False
        with self.assertRaisesRegex(ValueError, 'review every image'):
            prepare(self.manifest, self.root, synthetic_smoke=True)

    def test_copy_detects_change_and_leaves_no_pack(self):
        groups, report = prepare(self.manifest, self.root, synthetic_smoke=True)
        groups['train'][0]['source'].write_bytes(b'changed')
        output = self.root/'pack'
        with self.assertRaisesRegex(ValueError, 'changed during'):
            emit(groups, report, output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob('.opening-pack-*')), [])


    def test_one_positive_site_cannot_pass_training_gate(self):
        self.manifest['images'][2]['boxes'] = []
        # Extra background-only sites must not satisfy positive scene diversity.
        with self.assertRaisesRegex(ValueError, 'insufficient reviewed positive sites'):
            prepare(self.manifest, self.root, synthetic_smoke=True)
        groups, report = prepare(self.manifest, self.root, synthetic_smoke=True, intake_only=True)
        self.assertFalse(report['ready_for_pack'])
        self.assertEqual(report['missing'], {'train': {'positive_sites': 1, 'negative_images': 0}})
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            emit(groups, report, self.root/'pack')
        self.assertFalse((self.root/'pack').exists())

    def test_intake_mode_keeps_rights_and_empty_partition_guards(self):
        self.manifest['images'] = self.manifest['images'][:4]
        _, report = prepare(self.manifest, self.root, synthetic_smoke=True, intake_only=True)
        self.assertEqual(report['missing']['test'], {'positive_sites': 1, 'negative_images': 1})
        self.manifest['images'][0]['training_use_confirmed'] = False
        with self.assertRaisesRegex(ValueError, 'rights'):
            prepare(self.manifest, self.root, synthetic_smoke=True, intake_only=True)
