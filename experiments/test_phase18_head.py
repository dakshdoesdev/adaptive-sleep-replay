"""Synthetic CPU checks, no CIFAR files or official test examples."""
import copy
import math
import unittest

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from . import phase18_head as study
from . import phase18_projection as p


class CountProducts(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += int(func == torch.ops.aten.mm.default)
        return func(*args, **(kwargs or {}))


class Projection(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(919)
        torch.set_num_threads(2)

    def test_autograd_finite_difference_and_bound(self):
        x = torch.randn(32, 11, dtype=torch.double)
        x[:, -1] = 1
        w = torch.randn(10, 11, dtype=torch.double, requires_grad=True)
        y = torch.arange(32) % 8
        z, b, h = p.references(x, w, y)
        L = lambda t:p.losses(x @ t.T, y).mean(0)
        values = L(w)
        self.assertAlmostEqual((values[0]+values[2]-values[1]).item(), 0, places=12)
        d = torch.randn_like(w)
        d /= d.norm()
        finite = (L(w+1e-5*d)-L(w-1e-5*d))/2e-5
        for i, ref in enumerate((h, b, b-h)):
            actual, = torch.autograd.grad(values[i], w, retain_graph=True)
            torch.testing.assert_close(actual, ref, rtol=1e-11, atol=1e-12)
            self.assertAlmostEqual(finite[i].item(), p.dot(d,ref).item(), places=8)
        for scale in (1e-3, .1, 1, 10):
            step = d*scale
            rem = abs(L(w-step)[0]-values[0]+p.dot(h, step))
            bound = (x @ step.T).square().sum(1).mean()/4
            self.assertLessEqual(rem.item(), bound.item()+1e-13)

    def test_binding_counterexample(self):
        w = torch.zeros(4, 1, dtype=torch.double)
        x, y = torch.ones(1, 1, dtype=w.dtype), torch.tensor([0])
        _, _, h = p.references(x, w, y)
        d = torch.tensor([[0.],[0.],[1.],[-1.]], dtype=w.dtype)
        g = d-h
        weights, stats = p.evaluate(x, y, w, w-g)
        self.assertTrue(torch.equal(weights['C'], w-d))
        self.assertEqual(stats['pre_dot_C'].item(), -.25)
        self.assertEqual(stats['C_group_dot'].item(), 0)
        self.assertAlmostEqual(stats['C_delta_G'].item(), math.log((1+math.cosh(1))/2))
        self.assertTrue(stats['C_group_feasible_rise'])

    def test_zero_inactive_and_rounded_candidate(self):
        w = torch.tensor([1e8, 2., -4.])
        star = torch.tensor([1., 0., -3.])
        for v in (torch.zeros_like(w), w-star, torch.tensor([0., 1., 2.])):
            post, active, _ = p.candidate(w, star, v)
            self.assertFalse(active)
            self.assertTrue(torch.equal(post, star))
        w = torch.randn(10,513)
        star = w+torch.randn_like(w)*.017
        ref = star-w+.001*torch.randn_like(w)
        post, active, _ = p.candidate(w,star,ref)
        self.assertTrue(active)
        g = w.double()-star.double()
        expected = star.double() + (ref.double()*g).sum()/ref.double().square().sum()*ref.double()
        self.assertTrue(torch.equal(expected.float(), post))
        self.assertLessEqual(abs(p.dot(ref, w.double()-post.double())),
                             ref.double().norm()*(expected-post.double()).norm()+1e-12)

    def test_six_products_even_for_inactive(self):
        x, w = torch.randn(32,513), torch.randn(10,513)
        for star in (w, w+torch.randn_like(w)):
            with CountProducts() as counts:
                weights, metrics = p.evaluate(x, torch.arange(32)%8, w, star)
            self.assertEqual(counts.count, 6)
            self.assertTrue(torch.equal(weights['A'], star))
            self.assertTrue(all(torch.isfinite(t) for t in metrics.values()))

    def test_optimizer_displacement_sham_and_bn(self):
        # Build a previous momentum buffer so raw gradient and actual step can disagree.
        model = nn.Module()
        model.bn = nn.BatchNorm1d(8)
        model.fc = nn.Linear(8, 10)
        plain = copy.deepcopy(model)
        opts = [torch.optim.SGD(m.parameters(), .04, momentum=.9, weight_decay=.0005,
                                nesterov=True) for m in (plain, model)]
        watch = p.Monitor(model)
        for _ in range(3):
            x = torch.randn(160,8)
            y = torch.arange(160)%10
            for m, opt in zip((plain,model),opts):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(m.fc(m.bn(x)), y)
                loss.backward()
                before = p.snapshot(m.fc)
                opt.step()
            star = p.snapshot(plain.fc)
            self.assertTrue(torch.equal(star,p.snapshot(model.fc)))
            features = watch.features
            watch.features = None
            p.apply_head(model.fc, before, features, y[-32:], 'A')
            self.assertTrue(all(torch.equal(t,plain.state_dict()[k]) for k,t in model.state_dict().items()))
        self.assertEqual(watch.calls, 3)
        self.assertEqual(int(model.bn.num_batches_tracked), 3)
        raw = torch.cat((model.fc.weight.grad, model.fc.bias.grad[:,None]),1)
        self.assertFalse(torch.allclose(before-star, .04*raw))
        for name in 'BC':
            with torch.no_grad():
                model.fc.load_state_dict(plain.fc.state_dict())
            snap = copy.deepcopy(opts[1].state_dict())
            stats = p.apply_head(model.fc, before, features, y[-32:], name)
            for k,v in opts[1].state_dict()['state'].items():
                self.assertTrue(torch.equal(v['momentum_buffer'],snap['state'][k]['momentum_buffer']))
            self.assertTrue(torch.equal(model.bn.weight,plain.bn.weight))
            self.assertEqual(int(model.bn.num_batches_tracked), 3)
            self.assertEqual(stats['copy_error'].item(), 0)
            self.assertAlmostEqual(stats['proposed_norm'].item(),
                                   (before.double()-star.double()).norm().item())
        watch.hook.remove()

    def test_gate_and_order(self):
        self.assertEqual(list(study.ORDERS.items()), [(83,'ABC'),(84,'BCA'),(85,'CAB'),(86,'CBA')])
        ok = dict(global_pct=1,old_pct=-1,newest_pct=-1,old_G=-1e-12,local_G=-1e-12,
                  masked_pct=0,cross_task_errors=0)
        rows = [dict(seed=s,A=ok.copy(),B=ok.copy()) for s in study.ORDERS]
        self.assertTrue(study.decision(rows)['advance'])
        for i in range(1,4):
            self.assertFalse(study.decision(rows[:i])['advance'])
        with self.assertRaises(ValueError):
            study.decision(rows[::-1])
        for arm in 'AB':
            for key,v in [('local_G',0),('old_G',0),('global_pct',.99),
                          ('old_pct',-1.01),('newest_pct',-1.01)]:
                bad = copy.deepcopy(rows)
                for row in bad:
                    row[arm][key] = v
                self.assertFalse(study.decision(bad)['advance'])
            bad = copy.deepcopy(rows)
            for row,v in zip(bad,[2,2,0,0]):
                row[arm]['global_pct'] = v
            self.assertFalse(study.decision(bad)['advance'])
