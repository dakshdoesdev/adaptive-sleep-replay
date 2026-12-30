import unittest
from . import phase17_replication as r


class Replication(unittest.TestCase):
    def test_order(self):
        self.assertEqual([r.order(s)[0] for s in (*r.SEEDS, r.SMOKE)],
                         ['replacement','cycle','replacement','cycle','cycle'])
        for seed in (78, 83, 978):
            with self.assertRaises(ValueError):
                r.order(seed)

    def test_decision(self):
        rows = [dict(seed=s, global_pct=1, old_pct=1, newest_pct=n, masked_pct=0,
                     cross_task_errors=0, pairs=[-2,-2,3,3,n], masked_pairs=[0]*5,
                     wrong_pairs=[0]*5) for s,n in zip(r.SEEDS, [-3,-1,0,0])]
        self.assertTrue(r.gate(rows)['advance'])
        for i in (1,2,3):
            self.assertFalse(r.gate(rows[:i])['advance'])
        for bad in [[], rows[1:], rows[::-1], rows*2, rows[:2]*2]:
            with self.assertRaises(ValueError):
                r.gate(bad)
        for key, v in [('global_pct', .99), ('old_pct', -3), ('newest_pct', -3.2),
                       ('pairs', [-2.2,-2,3,3,0]), ('pairs', [-2,-2.2,3,3,0])]:
            self.assertFalse(r.gate([dict(rows[0], **{key:v})]+rows[1:])['advance'])
        for key in ('global_pct', 'old_pct'):
            bad = [dict(row, **{key:x}) for row,x in zip(rows, (0,0,3,3))]
            self.assertFalse(r.gate(bad)['advance'])

    def test_uncertainty(self):
        self.assertNotIn('sd', r.describe([1]))
        self.assertEqual(r.describe([1,2,3])['sd'], 1)
        self.assertAlmostEqual(r.describe([1,2,3])['t95'][1], 4.4841377, places=6)
