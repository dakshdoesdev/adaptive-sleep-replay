from itertools import product
from statistics import mean
import random
import unittest

import torch

from . import phase17_coverage as p


class Sampling(unittest.TestCase):
    def test_exact_replacement_expectations(self):
        for n in range(1, 5):
            for m in range(6):
                rows = [p.exposure(x, range(n)) for x in product(range(n), repeat=m)]
                u, v = p.moments(n, m)[0]
                self.assertAlmostEqual(mean(x[0] for x in rows), u)
                self.assertAlmostEqual(mean(x[2] for x in rows), v)

    def test_cycles_and_wrap(self):
        for n in (1, 3, 16, 50):
            for m in (0, 1, n-1, n, n+1, 64, 128):
                ids = list(p.cycle_positions(n, m, 'abc'))
                for j in range(0, m, n):
                    chunk = ids[j:j+n]
                    self.assertEqual(len(set(chunk)), len(chunk))
                u, _, var, gap = p.exposure(ids, range(n))
                distinct, variance = p.moments(n, m)[1]
                self.assertEqual(u, distinct)
                self.assertAlmostEqual(var, variance)
                self.assertEqual(gap, int(bool(m % n)))

    def test_matched_label_slices_and_rng(self):
        memory = p.BalancedMemory(500, 978)
        memory.slots = {i: list(torch.arange(i*50, (i+1)*50)) for i in range(8)}
        old = random.getstate(), torch.get_rng_state()
        for t in range(1, 5):
            for b in (0, 1, 107):
                a, y = p.draw(memory, 'replacement', t, b)
                z, w = p.draw(memory, 'cycle', t, b)
                self.assertTrue(torch.equal(y, w))
                self.assertTrue(torch.equal(z//50, y))
                self.assertFalse(torch.equal(a, z))
                self.assertTrue(torch.equal(z, p.draw(memory, 'cycle', t, b)[0]))
                stats = p.coverage('cycle', p.old_pool(memory, t), [(z.tolist(), w.tolist())])
                self.assertEqual(stats['unique128'], min(100*t, 128))
                self.assertEqual(stats['unique32'], 32)
        self.assertEqual(old[0], random.getstate())
        self.assertTrue(torch.equal(old[1], torch.get_rng_state()))

    def test_window_reset_and_changed_slots(self):
        m = p.BalancedMemory(500, 978)
        m.slots = {k: [torch.tensor(k)] for k in (0, 1)}
        self.assertEqual(set(p.draw(m, 'cycle', 1, 0)[0].tolist()), {0, 1})
        m.slots[0][0] = torch.tensor(2)
        self.assertEqual(set(p.draw(m, 'cycle', 1, 1)[0].tolist()), {1, 2})
        with self.assertRaises(ValueError):
            p.exposure([0], [1, 2])
        with self.assertRaises(ValueError):
            p.coverage('cycle', {0: (1, 2)}, [([1, 1], [0, 0])])

    def test_flag_and_safeguards(self):
        def record(xs):
            return dict(by_task=xs, metrics=dict(global_pct=sum(xs)*20,
                        old_pct=sum(xs[:4])*25, newest_pct=xs[-1]*100,
                        masked_pct=90, cross_task_errors=0))
        def flag(xs):
            return p.decision(record([.5]*5), record(xs))['replicate']
        self.assertTrue(flag([.48, .48, .55, .55, .49]))
        for xs in ([.5]*5, [.5]*4+[.6], [.6]*4+[.48],
                   [.47]+[.6]*4, [.6, .47]+[.6]*3, [.502]*5):
            self.assertFalse(flag(xs))
