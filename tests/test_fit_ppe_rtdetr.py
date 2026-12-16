import random
import unittest

from src.fit_ppe_rtdetr import select_train


class PPEFitSplitTests(unittest.TestCase):
    def test_frozen_sampling_does_not_depend_on_archive_order(self):
        pairs = [('train', f'img{i:02}') for i in range(25)] + [('val', 'validation')]
        mixed = pairs.copy()
        random.Random(7).shuffle(mixed)
        self.assertEqual(select_train(mixed, 12), select_train(pairs, 12))
        self.assertEqual(len(set(select_train(mixed, 12))), 12)
        self.assertNotIn('validation', select_train(mixed, 25))

    def test_insufficient_train_does_not_eat_validation_split(self):
        with self.assertRaisesRegex(ValueError, 'not enough train'):
            select_train([('train', 'one'), ('val', 'two')], 2)
