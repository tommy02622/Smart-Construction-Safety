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

    def test_joint_experiment_extends_frozen_train_prefix_only(self):
        pairs = [('train', f'train-{i:03}') for i in range(800)]
        pairs.extend(('val', f'val-{i:03}') for i in range(200))
        head = select_train(pairs, 160)
        joint = select_train(pairs, 400)
        self.assertEqual(joint[:160], head)
        self.assertEqual(len(set(joint)), 400)
        self.assertTrue(all(stem.startswith('train-') for stem in joint))

    def test_insufficient_train_does_not_eat_validation_split(self):
        with self.assertRaisesRegex(ValueError, 'not enough train'):
            select_train([('train', 'one'), ('val', 'two')], 2)
