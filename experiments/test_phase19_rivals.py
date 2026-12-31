"""Synthetic only. No archived data, forward passes, gradients or optimizer calls."""
import math
import unittest

import torch

from . import phase19_rivals as r


class RivalAnalysis(unittest.TestCase):
    def test_logit_formula_without_autograd(self):
        def loss(z, a):
            return math.log(sum(math.exp(x) for x in z))-z[0]+.02*sum((x-y)**2 for x,y in zip(z,a))
        for m in (-40.,-25.,-10.,0.,10.):
            a = [m,0.]+[1.]*8
            for t in (-2.,0.,3.):
                z = [t,0.]+[-1.]*8
                ce,pressure = r.direction(torch.tensor([z],dtype=torch.double),
                                          torch.tensor([a],dtype=torch.double),[0],[1])
                h = 1e-5
                scalar = lambda u: loss([t+u,-u]+z[2:],a)
                self.assertAlmostEqual((scalar(-h)-scalar(h))/(2*h),float(ce+pressure),8)
                if t == 0:
                    self.assertEqual(float(ce),1.)
                    self.assertAlmostEqual(float(ce+pressure),1.+.04*m,12)

    def test_fixed_rival_ties_and_exact_rates(self):
        y = torch.tensor([1,0,0,1])
        a = torch.zeros((4,10),dtype=torch.double)
        a[0,:3] = 1
        a[1,:3] = 1
        a[2,2] = 26
        a[3,1] = 2
        j,ties = r.rival(a,y)
        self.assertEqual(j.tolist(),[0,1,2,0])
        self.assertEqual(ties.tolist(),[True,True,False,True])
        d = a.roll(3,1)
        v = torch.eye(10,dtype=torch.double)
        z = {'A':v[y], 'D':v[torch.tensor([0,1,2,1])]}
        st = r.pair_stats({'A':a,'D':d},z,y)
        r.crosscheck({'A':a,'D':d},z,y,st)
        for tag in ('wrong','correct'):
            self.assertEqual(st['strata'][tag]['n'],2)
            self.assertEqual(st['strata'][tag]['A']['target_ties'],1)
        self.assertEqual(st['strata']['wrong']['A']['below'],1)
        self.assertEqual(st['strata']['wrong']['D']['hits'],2)
        self.assertEqual(st['contrasts']['rate'],.5)
        self.assertEqual(st['contrasts']['raw'],-1.)
        self.assertAlmostEqual(st['contrasts']['scaled'],-1/math.sqrt(.9))

    def test_no_imputation_and_zero_norm(self):
        a = torch.eye(10,dtype=torch.double)[:2]
        y = torch.tensor([0,0])
        rec = r.pair_stats({'A':a,'D':a},{'A':a,'D':torch.ones_like(a)},y)
        self.assertIsNone(rec['contrasts']['scaled'])
        self.assertEqual(rec['contrasts']['rate'],-1.)
        self.assertEqual(rec['strata']['wrong']['D']['zero_norm'],1)
        rec = r.pair_stats({'A':a,'D':a},{'A':a,'D':a},torch.tensor([0,1]))
        self.assertEqual(rec['strata']['wrong']['n'],0)
        self.assertTrue(all(x is None for x in rec['contrasts'].values()))

    def test_shift_scale(self):
        a = torch.eye(10,dtype=torch.double)[:2]
        z = torch.arange(20,dtype=torch.double).reshape(2,10)
        rec = r.pair_stats({'A':a,'D':a},{'A':z,'D':7*z+21},torch.tensor([0,0]))
        self.assertAlmostEqual(rec['contrasts']['scaled'],0.)
        self.assertEqual(rec['contrasts']['rate'],0.)

    def test_disjoint_alignment(self):
        self.assertEqual(r.alignment([50]+[0]*7,[250]+[0]*7),.875)
        self.assertEqual(r.alignment([50]+[0]*7,[0,250]+[0]*6),-.125)
        self.assertEqual(r.alignment(list(range(8)),[4]*8),0.)
        y = torch.arange(8).repeat_interleave(50)
        held = torch.arange(10).repeat_interleave(250)
        eye = torch.eye(10)
        z = eye[held]
        d = z.clone()
        d[:25] = eye[3]
        targets = eye[y]
        targets[:10] = eye[3]
        rows = r.class_rows(targets,dict(A=z,D=d),y,held)
        self.assertEqual(rows[0]['rivals'],list(range(2,10)))
        self.assertAlmostEqual(rows[0]['score'],.875*.2*.1)
        self.assertTrue(all(v['score']==0 for v in rows[1:]))

    def test_decision_seed_units(self):
        rows = []
        for s in r.SEEDS:
            dev = {k:dict.fromkeys(('newest_first','newest_earlier','global_pct','masked_pct',
                                    'wrong_pair','within_error'),0) for k in 'AD'}
            dev['D']['newest_first'] = 1
            rows.append(dict(seed=s,classes=[dict(score=.2) for _ in range(8)],development=dev,
                             pairs=[dict(contrasts=dict(rate=.1,scaled=-.2,raw=.1)) for _ in range(4)]))
        with self.assertRaises(ValueError):
            r.decision(rows[:3])
        self.assertTrue(r.decision(rows)['wrong_rival'])
        rows[0]['pairs'][0]['contrasts']['rate'] = 0
        rows[1]['pairs'][0]['contrasts']['rate'] = 0
        self.assertFalse(r.decision(rows)['wrong_rival'])
        rows[2]['pairs'][0]['contrasts']['rate'] = None
        self.assertIsNone(r.decision(rows)['wrong_rival'])
        self.assertTrue(r.decision(rows)['development_alignment'])
        self.assertTrue(r.decision(rows)['newest_to_first'])
