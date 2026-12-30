import unittest

import numpy as np

from .phase16_duration import block_info, config, decision, schedules, score
from .phase12_fixed_placement import window_lr


class DurationTest(unittest.TestCase):
    def test_plans(self):
        labels = np.repeat(np.arange(10), 4750)
        for smoke, width, tasks in [(False, 432, 5), (True, 8, 2)]:
            plans = schedules(config(smoke), labels, list(range(len(labels))))
            for kind in ('joint', 'er'):
                a, b = plans[kind+'6'], plans[kind+'12']
                self.assertEqual(a.shape, (tasks, width, 128))
                self.assertEqual(b.shape, (tasks*2, width, 128))
                np.testing.assert_array_equal(a, b[:tasks] if kind == 'joint' else b[::2])
            for i, block in enumerate(plans['er12']):
                self.assertTrue((labels[block]//2 == i//2).all())

    def test_lr(self):
        args = config(False)
        self.assertEqual(block_info('er12', 3, 5), (1, 432, 864, True))
        self.assertEqual(block_info('er12', 4, 5), (2, 0, 864, False))
        self.assertEqual(block_info('joint12', 5, 5), (5, 2160, 4320, True))
        for s in range(32):
            self.assertEqual(window_lr(args, s, 432), window_lr(args, s, 864))
        self.assertGreater(window_lr(args, 431, 864), window_lr(args, 431, 432))

    def test_decision(self):
        base = dict(global_pct=40, old_pct=30, newest_pct=80)
        ends = dict(er6=base, er12=dict(global_pct=42, old_pct=32.75, newest_pct=79),
                    joint6=dict(global_pct=88), joint12=dict(global_pct=90))
        d = decision(ends)
        self.assertTrue(d['replicate_er'] and d['joint_gain'])
        self.assertFalse(d['joint_above_90'])
        ends['er12']['newest_pct'] = 78
        self.assertFalse(decision(ends)['replicate_er'])

    def test_competition(self):
        m = score([.2, .8], [.7, .9], [[1, 1, 8, 0], [1, 0, 9, 0]])
        self.assertEqual(m['cross_task_errors'], 9)
        self.assertEqual(m['global_pct'], 50)
        with self.assertRaises(ValueError):
            score([.8], [.9], [[1, 1, 8, 0]])
