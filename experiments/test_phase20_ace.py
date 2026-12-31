"""Synthetic CPU checks. Run under the registered Phase 20 guard."""
import hashlib
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from .phase10_training import BalancedMemory
from .phase12_fixed_placement import hash_tensor
from . import phase20_guard as guard
from . import phase20_protocol as p


def mask(*classes):
    return torch.tensor([c in classes for c in range(10)])


class ObjectiveTests(unittest.TestCase):
    def test_prefix_and_singleton(self):
        prev = mask(0, 1)
        c, u = p.supports(prev, torch.tensor([3, 3]))
        self.assertTrue(torch.equal(c, mask(3)))
        self.assertTrue(torch.equal(u, mask(0, 1, 3)))
        _, later = p.supports(u, torch.tensor([2]))
        self.assertTrue(later[2] and not u[2] and not prev[3])
        with self.assertRaises(ValueError):
            p.supports(u, torch.tensor([-1]))

    def test_no_replay_task_zero(self):
        z = torch.zeros(2, 10, requires_grad=True)
        for arm, expected in [('R', 0.69314718), ('E', 0.)]:
            loss, d = p.loss_and_bias(z, torch.ones(2, dtype=torch.long), 2,
                                      mask(1), mask(0, 1), 0, arm)
            self.assertAlmostEqual(loss.item(), expected)
            self.assertEqual(d['pair_bias'], 0.)
            if arm == 'E':
                self.assertEqual(torch.autograd.grad(loss, z)[0].abs().sum().item(), 0.)
        with self.assertRaises(ValueError):
            p.loss_and_bias(z, torch.tensor([1, 0]), 1, mask(1), mask(0, 1), 0, 'E')

    def test_restricted_reference_and_weighted_derivatives(self):
        # Deliberately non-contiguous observed classes, huge excluded logit.
        z = torch.arange(60).reshape(6, 10).float()/7
        z[:, 9] = 1000.
        z.requires_grad_()
        y = torch.tensor([5, 4, 4, 0, 3, 5])
        for arm in 'RE':
            wake = [4, 5] if arm == 'E' else [0, 3, 4, 5]
            replay = [0, 3, 4, 5]
            loss, d = p.loss_and_bias(z, y, 3, mask(4, 5), mask(*replay), 2, arm)
            def ce(inputs, target, cols):
                return F.cross_entropy(inputs[:, cols],
                                       torch.tensor([cols.index(i) for i in target.tolist()]))
            ref = (ce(z[:3], y[:3], wake) + 2*ce(z[3:], y[3:], replay))/3
            torch.testing.assert_close(loss, ref)
            grad = torch.autograd.grad(loss, z)[0]
            torch.testing.assert_close(grad, torch.autograd.grad(ref, z)[0])
            self.assertEqual(float(grad[:, 6:].abs().sum()), 0.)
            for key, rows in [('wake_bias', grad[:3]), ('replay_bias', grad[3:]),
                              ('pair_bias', grad)]:
                self.assertAlmostEqual(d[key], float(rows[:, 4:6].sum()), places=6)
            self.assertLess(d['identity_error'], 1e-12)
            self.assertAlmostEqual(d['current_fraction'], 1/3)
            if arm == 'E':
                self.assertAlmostEqual(d['wake_bias'], 0.)
                self.assertEqual(float(grad[:3, :4].abs().sum()), 0.)

    def test_replay_can_reverse_bias(self):
        for target, expected in [(0, .25), (2, -.25)]:
            _, d = p.loss_and_bias(torch.zeros(3, 10), torch.tensor([2, 3, target]), 2,
                                   mask(2, 3), mask(0, 1, 2, 3), 1, 'E')
            self.assertEqual(d['replay_bias'], expected)
            self.assertEqual(d['pair_bias'], expected)
        with self.assertRaises(ValueError):
            p.loss_and_bias(torch.zeros(2, 10), torch.tensor([2, 4]), 1,
                            mask(2), mask(0, 1, 2), 1, 'R')


class StreamTests(unittest.TestCase):
    def test_writes_include_immediate_eviction(self):
        h = hashlib.sha256()
        slots = p._TrackedSlots([], 3, h)
        slots.append(40)
        slots[0] = 41
        self.assertEqual(h.digest(), hashlib.sha256(b'3,0,-1,40\n3,0,40,41\n').digest())

    def test_snapshot_and_independent_reconstruction(self):
        args = SimpleNamespace(seed=91, tasks=2)
        memory = BalancedMemory(500, args.seed)
        ids = torch.arange(2048)
        plan = ids.reshape(2, 8, 128)
        y = 2*(ids//1024) + ids%2
        observed = mask()
        rows = []
        with self.assertRaises(ValueError):
            p.snapshot_draw(memory.slots, args.seed, 0, 0)
        for t, steps in enumerate(plan):
            h = {k:hashlib.sha256() for k in ('wake_ids', 'wake_labels', 'supports',
                 'labels', 'replay_ids', 'writes', 'admissions')}
            unique = set()
            for w, window in enumerate(steps.reshape(2, 4, 128)):
                if t:
                    rid, labels = p.snapshot_draw(memory.slots, args.seed, t, w)
                    self.assertTrue(torch.equal(labels, y[rid]))
                    self.assertEqual(int((labels >= 2).sum()), 64*w)
                    self.assertTrue(bool((rid < 1024 + 512*w).all()))
                    hash_tensor(h['replay_ids'], rid)
                    hash_tensor(h['labels'], labels)
                for ix in window:
                    c, observed = p.supports(observed, y[ix])
                    hash_tensor(h['wake_ids'], ix)
                    hash_tensor(h['wake_labels'], y[ix])
                    hash_tensor(h['supports'], torch.stack([c, observed]))
                p.commit_window(memory, window.flatten(), y[window.flatten()], unique, h)
            rows.append(dict(hashes={k:v.hexdigest() for k,v in h.items()},
                             slots=p.fingerprint(memory.slots), current_replay=64*t,
                             older_replay=192*t, singletons=0))
        self.assertEqual(memory.size(), 200)
        p.reconstruct(args, plan, y, rows)
        for key in rows[-1]['hashes']:
            saved = rows[-1]['hashes'][key]
            rows[-1]['hashes'][key] = 'bad'
            with self.assertRaises(ValueError):
                p.reconstruct(args, plan, y, rows)
            rows[-1]['hashes'][key] = saved


class DecisionTests(unittest.TestCase):
    def rows(self):
        rows = []
        for seed in p.ORDERS:
            d = dict.fromkeys(p.SCALARS, 0)
            d.update(global_pct=1., old_pct=1.5, newest_pct=-1., masked_pct=-1., old_to_new=-1)
            d.update({key:[-2., -2., 5., 5., -1.] for key in p.VECTORS})
            rows.append(dict(seed=seed, delta=d))
        return rows

    def test_order_and_incomplete(self):
        self.assertEqual(list(p.ORDERS.items()), [(91,'RE'), (92,'ER'), (93,'RE'), (94,'ER')])
        self.assertEqual(guard.SEEDS, tuple(p.ORDERS))
        self.assertEqual(guard.SMOKE, p.SMOKE)
        rows = self.rows()
        for i in (1, 2, 3):
            self.assertFalse(p.decision(rows[:i])['advance'])
        with self.assertRaises(ValueError):
            p.decision(rows[::-1])

    def test_thresholds_and_independent_mechanism(self):
        rows = self.rows()
        self.assertTrue(p.decision(rows)['advance'])
        self.assertTrue(p.decision(rows)['protection'])
        for row in rows[:2]:
            row['delta']['old_to_new'] = 0
        self.assertTrue(p.decision(rows)['advance'])
        self.assertFalse(p.decision(rows)['protection'])
        for key, value in [('global_pct', .99), ('old_pct', -4.5),
                           ('newest_pct', -1.1), ('masked_pct', -1.01)]:
            r = self.rows()
            r[0]['delta'][key] = value
            self.assertFalse(p.decision(r)['advance'])
        for key in ('global_pct', 'old_pct'):
            r = self.rows()
            for row, val in zip(r, [0, 0, 2, 2]):
                row['delta'][key] = val
            self.assertFalse(p.decision(r)['advance'])
        for j in (0, 1):
            r = self.rows()
            r[0]['delta']['pairs'][j] = -2.01
            self.assertFalse(p.decision(r)['advance'])
        for row, val in zip(rows, [-3, 1, 1, 1]):
            row['delta']['newest_pct'] = val
        self.assertTrue(p.decision(rows)['advance'])
        rows[0]['delta']['newest_pct'] = -3.01
        self.assertFalse(p.decision(rows)['advance'])

    def test_confusion_directions(self):
        self.assertEqual(p.confusion([[1,2,3,4,5,6], [6,5,4,3,2,1], [1,1,2,2,3,3]]),
                         dict(old_to_new=14, new_to_old=6, old_to_other_old=18))

    def test_safety_boundaries(self):
        r = dict(ac=1, available_kib=4194304, full=.19, temperature=36.,
                 used_mib=4, utilization=0, pids=[])
        guard.safety(r)
        for change in [dict(ac=0), dict(available_kib=4194303), dict(full=.2),
                       dict(temperature=85), dict(used_mib=3584), dict(pids=[1])]:
            with self.assertRaises(RuntimeError):
                guard.safety(dict(r, **change))
        guard.safety(dict(r, pids=[2], full=.99), 2)
        for change in [dict(full=1.), dict(pids=[2, 3]), dict(used_mib=3584)]:
            with self.assertRaises(RuntimeError):
                guard.safety(dict(r, **change), 2)
