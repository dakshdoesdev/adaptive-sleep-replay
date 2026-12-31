import copy
from pathlib import Path
import tempfile
import unittest

import torch

from .phase10_balance import training_loss
from .phase10_training import BalancedMemory
from .phase19_logits import observed, stamp
from .phase19_metrics import (Targets, residents, objective, measures, endpoints,
                              decision, ADVANTAGES, ORDERS)


class HistoricalTargets(unittest.TestCase):
    def test_duplicates_eviction_and_order(self):
        mem = BalancedMemory(10, 87)
        bank, seen = Targets(), set()
        ids = torch.tensor([3,3,4])
        z = torch.arange(30).float().reshape(3,10)
        bank.admit(mem, ids, torch.tensor([0,0,1]), seen, z, 0)
        z.zero_()
        self.assertEqual(bank.fetch([4,3,4])[:,0].tolist(), [20,0,20])
        self.assertEqual(bank.positions, {3:0,4:2})
        mem.rng[0].randrange = lambda n: 0
        bank.admit(mem, torch.tensor([3,5,6,6]), torch.zeros(4,dtype=torch.long),
                   seen, torch.arange(40).float().reshape(4,10), 3)
        self.assertEqual(residents(mem), [6,4])
        self.assertEqual(bank.positions, {6:5,4:2})
        self.assertEqual(bank.rows[6][0], 20)
        bank.admit(mem, torch.tensor([3,6]), torch.zeros(2,dtype=torch.long),
                   seen, torch.ones(2,10), 7)
        self.assertEqual(bank.rows[6][0], 20)
        with self.assertRaises(KeyError):
            bank.fetch([3])

    def test_checkpoint_and_corruption(self):
        bank = Targets()
        bank.rows[5] = torch.ones(10)
        bank.positions[5] = 13
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.pt'
            sha = bank.save(path)
            self.assertEqual(bank.stamp([5]), Targets.load(path,sha).stamp([5]))
            path.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                Targets.load(path,sha)

    def test_task_zero(self):
        y = torch.arange(10)
        z = torch.eye(10)
        loss,mse = objective(z,y,10,0,None,torch.tensor(.2))
        self.assertIsNone(mse)
        self.assertTrue(torch.equal(loss, torch.nn.functional.cross_entropy(z,y)))
        with self.assertRaises(ValueError):
            objective(z,y,10,0,z,torch.tensor(.2))

    def test_sham_model_and_momentum(self):
        torch.manual_seed(33)
        a = torch.nn.Sequential(torch.nn.BatchNorm1d(4),torch.nn.Linear(4,10))
        b = copy.deepcopy(a)
        opts = [torch.optim.SGD(m.parameters(),lr=.08,momentum=.9,nesterov=True,
                                weight_decay=.0005) for m in (a,b)]
        for i in range(1,5):
            x,y,t = torch.randn(160,4),torch.arange(160)%10,torch.randn(32,10)
            for opt in opts:
                opt.zero_grad()
            original = training_loss(a(x),y[:128],y[128:],i,'class_balanced',4)
            sham,_ = objective(b(x), y, 128, i, t, torch.tensor(0.))
            self.assertTrue(torch.equal(original,sham))
            original.backward()
            sham.backward()
            for opt in opts:
                opt.step()
            for key,value in a.state_dict().items():
                self.assertTrue(torch.equal(value, b.state_dict()[key]))
            for u,v in zip(*(o.state.values() for o in opts)):
                self.assertTrue(torch.equal(u['momentum_buffer'],v['momentum_buffer']))

    def test_weight_and_derivative(self):
        z = torch.linspace(-2,3,1600).reshape(160,10).requires_grad_()
        y = torch.arange(160)%10
        target = torch.ones(32,10)
        base = training_loss(z,y[:128],y[128:],3,'class_balanced',4)
        loss,mse = objective(z,y,128,3,target,torch.tensor(.2))
        self.assertAlmostEqual((loss-base).item(),.15*mse.item(),6)
        grad = torch.autograd.grad(loss-base,z)[0]
        self.assertEqual(grad[:128].abs().sum(),0)
        torch.testing.assert_close(grad[128:],.3*(z[128:]-target)/320)
        with self.assertRaises(ValueError):
            objective(z,y,128,3,target.requires_grad_(),torch.tensor(.2))

    def test_bound_and_centering(self):
        torch.manual_seed(7)
        y = torch.arange(400)%8
        a = torch.randn(400,10,dtype=torch.double)
        z = torch.randn_like(a)
        diff = z-a
        bound = 2**.5 * (diff-diff.mean(1,keepdim=True)).norm(dim=1)
        for other in (lambda v:v[:,8:].amax(1), lambda v:v[torch.arange(400),y^1]):
            change = diff[torch.arange(400),y]-other(z)+other(a)
            self.assertTrue((change.abs() <= bound+1e-12).all())
        m = measures(z,y,4,a)
        self.assertAlmostEqual(m['distance'],float(bound.square().mean()/2))
        shifted = measures(a+9,y,4,a)
        self.assertAlmostEqual(shifted['distance'],0)
        self.assertAlmostEqual(shifted['raw_mse'],81)
        self.assertEqual(shifted['errors'],int((a.argmax(1)>=8).sum()))

    def test_population_audit(self):
        self.assertEqual([observed(5,i) for i in range(5)],[[0],[1],[2],[3],[0,1,2,3]])
        self.assertNotEqual(stamp([1,2]),stamp([2,1]))
        t = dict(metrics={},by_task=[.5],evaluation=dict(confusion={}),
                 resident=[dict(id='first')])
        u = dict(t,resident=[dict(id='other')])
        with self.assertRaisesRegex(ValueError,'population'):
            endpoints([t,u])

    def test_gate_and_selector(self):
        self.assertEqual(list(ORDERS.items()),[(87,'AD'),(88,'DA'),(89,'AD'),(90,'DA')])
        delta = dict.fromkeys(ADVANTAGES,1.)
        delta.update(global_pct=1.,old_pct=.05,newest_pct=-1.,masked_pct=-1.,pairs=[1.]*5)
        rows = [dict(seed=i,delta=copy.deepcopy(delta)) for i in ORDERS]
        for n in range(1,4):
            self.assertEqual(decision(rows[:n])['status'],'pending')
            self.assertFalse(decision(rows[:n])['advance'])
        with self.assertRaises(ValueError):
            decision(rows[1:])
        self.assertTrue(decision(rows)['advance'])
        for key in ADVANTAGES:
            altered = copy.deepcopy(rows)
            altered[0]['delta'][key] = 0
            altered[1]['delta'][key] = 0
            self.assertFalse(decision(altered)['advance'])
            altered[0]['delta'][key] = -3
            altered[1]['delta'][key] = 1
            self.assertFalse(decision(altered)['advance'])
        for k,v in [('global_pct',.9),('old_pct',0),('newest_pct',-1.1),('masked_pct',-1.1)]:
            self.assertFalse(decision([dict(r,delta=dict(delta,**{k:v})) for r in rows])['advance'])
