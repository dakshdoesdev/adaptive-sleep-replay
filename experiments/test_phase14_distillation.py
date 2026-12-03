from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from unittest.mock import patch

import torch

from .phase10_balance import fit as historical_fit
from .phase10_training import BalancedMemory, make_schedules
from .phase14_distillation import SEEDS, TargetMemory, run, target_loss
from .test_phase12_fixed_placement import tiny_model


class DistillationTest(unittest.TestCase):
    def test_registered_full_recipe_is_unchanged(self):
        def fake_arm(args, mode, *unused):
            return dict(mode=mode, initialization_sha256="same", stream_hashes={},
                        budgets=dict(wake=276480,replay=55296,updates=2160,
                                     train_forward_calls=2160), tasks=[dict(memory_images=500)])
        with tempfile.TemporaryDirectory() as tmp, patch(
            "experiments.phase14_distillation.make_schedules", return_value=([],None)
        ), patch("experiments.phase14_distillation.train_arm", side_effect=fake_arm):
            self.assertEqual(SEEDS,(62,63,64,65))
            for index, seed in enumerate(SEEDS):
                report=run(seed,index,Path(tmp)/str(seed),torch.device("cuda"),False,False,
                           None,torch.tensor([]),[],[[] for _ in range(10)])
                self.assertEqual(report["config"],dict(seed=seed,tasks=5,epochs=6,
                    steps_per_epoch=0,batch_size=128,replay_per_wake=32,buffer_size=500,
                    window=4,lr=.08,warmup=32,no_amp=False))
                self.assertEqual(report["order"][0],("balanced","full","seen","centered")[index])

    def test_centering_removes_only_seen_group_mean_penalty(self):
        x = torch.tensor([[3., 1., 200., 300.], [2., 1., 0., 9.]], requires_grad=True)
        z = torch.tensor([[2., 0., -200., -300.], [1., 2., 0., 9.]], requires_grad=True)
        widths = torch.tensor([2, 3])
        centered = target_loss(x, z, widths, "centered")
        seen = target_loss(x, z, widths, "seen")
        self.assertAlmostEqual(float(centered.detach()), 1/3, places=6)
        self.assertAlmostEqual(float(seen.detach()-centered.detach()), .5, places=6)
        self.assertGreater(target_loss(x, z, widths, "full").item(), 1.)
        centered.backward()
        self.assertIsNone(z.grad)
        self.assertTrue(torch.allclose(x.grad.sum(dim=1), torch.zeros(2)))
        self.assertEqual(x.grad[0,2:].tolist(), [0.,0.])
        self.assertEqual(x.grad[1,-1].item(), 0.)

    def test_reservoir_draw_matches_current_baseline_and_targets_align(self):
        xs = torch.arange(60).reshape(60, 1)
        ys = torch.arange(6).repeat_interleave(10)
        ids = list(range(60))
        scores = xs.float().repeat(1,10)
        old, new = BalancedMemory(50, 72), TargetMemory(50, 72)
        so, sn = set(), set()
        old.admit(ids, xs, ys, so)
        new.admit_targets(ids, xs, ys, sn, scores, 6)
        old.admit(ids, xs, ys, so)
        new.admit_targets(ids, xs, ys, sn, -scores, 6)
        for band in range(8):
            x, y = old.draw(24, 3, band, torch.device("cpu"))
            ids2, x2, y2, z, widths = new.draw_window(24, 3, band)
            self.assertTrue(torch.equal(x, x2) and torch.equal(y,y2))
            self.assertEqual(ids2, tuple(x.flatten().tolist()))
            self.assertTrue(torch.equal(z[:,0], x[:,0].float()))
            self.assertTrue(torch.all(widths == 6))

    def test_four_arm_cpu_smoke(self):
        torch.set_num_threads(2)
        n=30
        ys=torch.arange(10).repeat_interleave(n)
        xs=torch.randint(256,(len(ys),3,32,32),dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(7))
        held=[[c*n+j for j in range(6)] for c in range(10)]
        train=[c*n+j for c in range(10) for j in range(6,n)]
        with tempfile.TemporaryDirectory() as tmp, patch(
            "experiments.phase12_fixed_placement.build_model", side_effect=tiny_model
        ):
            report=run(916,0,Path(tmp)/"run",torch.device("cpu"),True,True,xs,ys,train,held)
            self.assertTrue(report["complete"])
            self.assertTrue(report["smoke_only"])
            self.assertFalse(report["official_test_loaded"])
            self.assertEqual(len(report["arms"]),4)
            self.assertEqual(report["config"]["lr"],.008)
            self.assertEqual(report["config"]["batch_size"],4)
            self.assertEqual(report["config"]["replay_per_wake"],1)
            for arm in report["arms"].values():
                self.assertEqual(arm["budgets"],dict(wake=48,replay=8,updates=12,
                                                   train_forward_calls=12))
            args=SimpleNamespace(**report["config"], no_aug=False, probe_size=16,
                                 match_probe=False)
            schedules, _=make_schedules(args,ys.numpy(),train)
            outcome=[np.asarray(held[2*t]+held[2*t+1]) for t in range(3)]
            with patch("experiments.phase10_balance.build_model", side_effect=tiny_model):
                historical=historical_fit(args,"class_balanced",xs,ys,schedules,outcome,
                                          torch.device("cpu"))
            self.assertEqual([t["class_il_by_task"] for t in historical["tasks"]],
                             [t["class_il_by_task"] for t in report["arms"]["balanced"]["tasks"]])


if __name__ == "__main__":
    unittest.main()
