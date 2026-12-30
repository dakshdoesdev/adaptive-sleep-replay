import unittest
import torch

from .pair_competition import measure


class PairCompetitionTest(unittest.TestCase):
    def test_ties(self):
        r = measure(torch.zeros(4, 4), torch.arange(4))
        self.assertEqual([r[k] for k in ('correct', 'masked', 'cross', 'masked_rescues',
                                         'both_wrong_cross', 'conflicts')], [1, 2, 2, 1, 1, 0])

    def test_contradiction(self):
        z = torch.tensor([[1., 0., 3., 0.], [2., 0., 1., 0.], [1., 0., 5., 0.]])
        y = torch.tensor([0, 2, 0])
        r = measure(z, y)
        self.assertEqual(r['conflicts'], 1)
        for shift in range(-6, 7):
            pred = (z+torch.tensor([shift, shift, 0, 0])).argmax(1)
            self.assertLessEqual(100*int((pred == y).sum())/len(y), r['static_upper_pct'])

    def test_numerical_stability(self):
        z = torch.tensor([[1000., -1000., 999., 999.]])
        r = measure(z, torch.tensor([0]))
        self.assertEqual(r['correct'], 1)
        self.assertGreater(r['group_ce'], 0)
        self.assertLess(r['residual'], 1e-10)
