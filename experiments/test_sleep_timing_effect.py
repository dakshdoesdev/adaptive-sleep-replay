import copy
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from experiments.replay_utility import step
from experiments.sleep_timing_effect import ce_parts, main, paired_timing, path_advantage, sleep_advantage


class SleepTimingEffectTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_loss_contrast_preserves_both_effect_signs(self):
        now, delayed = {"old_loss": 1., "current_loss": 3.}, {"old_loss": 2., "current_loss": 2.}
        self.assertEqual(sleep_advantage(now, delayed, .5),
                         {"old_loss_advantage": 1., "current_loss_cost": 1., "net": .5})
        self.assertEqual(sleep_advantage(now, delayed, 2.)["net"], -1.)
        self.assertEqual(sleep_advantage(delayed, now, 2.)["net"], 1.)
        self.assertEqual(sleep_advantage(now, delayed, 0.)["net"], 1.)

    def test_ce_decomposition_matches_unmasked_ce(self):
        logits = torch.tensor([[2., -3., 8., 1., 5.], [-1., 1., -2., 1., 4.]])
        labels = torch.tensor([2, 3])
        within, between = ce_parts(logits, labels, 2, 4)
        torch.testing.assert_close(within + between, nn.functional.cross_entropy(logits, labels))
        self.assertGreater(float(between), 0.)

    def test_path_is_normalized_and_not_the_endpoint(self):
        now = [{"old_loss": x, "current_loss": 1.} for x in (1., 1., 1.)]
        delayed = [{"old_loss": x, "current_loss": 1.} for x in (3., 2., 1.)]
        self.assertEqual(path_advantage(now, delayed, 1.)["net"], 1.)
        self.assertEqual(sleep_advantage(now[-1], delayed[-1], 1.)["net"], 0.)
        with self.assertRaises(ValueError):
            path_advantage(now, delayed[:-1], 1.)

    def test_sgd_quadratic_reordering_has_curvature_effect(self):
        # Quadratic losses make the second-order formula exact for two updates.
        theta = np.array([.6, -.4])
        hw, hr = np.array([[2., .7], [.7, 3.]]), np.array([[1., 0.], [0., 2.]])
        gw = lambda x: hw @ x + np.array([1., -1.])
        gr = lambda x: hr @ x + np.array([-.5, .7])
        alpha, eta = .07, .08
        after_replay = theta - alpha * gr(theta)
        after_wake = theta - eta * gw(theta)
        now = after_replay - eta * gw(after_replay)
        delayed = after_wake - alpha * gr(after_wake)
        expected = alpha * eta * (hw @ gr(theta) - hr @ gw(theta))
        np.testing.assert_allclose(now - delayed, expected, atol=1e-15)
        self.assertGreater(np.linalg.norm(expected), 0.)

    def test_paired_rng_and_master_state_stay_fixed(self):
        model = nn.Sequential(nn.Linear(3, 8), nn.BatchNorm1d(8),
                              nn.Dropout(), nn.Linear(8, 10))
        optim = torch.optim.SGD(model.parameters(), lr=.02, momentum=.4)
        wake = torch.randn(4, 3), torch.tensor([2, 3, 2, 3])
        replay = torch.randn(4, 3), torch.tensor([0, 1, 0, 1])
        old_hold = torch.randn(4, 3), replay[1]
        cur_hold = torch.randn(4, 3), wake[1]
        step(model, optim, wake, 1)
        mbefore, obefore = copy.deepcopy(model.state_dict()), copy.deepcopy(optim.state_dict())
        gbefore = [p.grad.detach().clone() for p in model.parameters()]
        rbefore, pybefore, npbefore = (torch.get_rng_state().clone(), random.getstate(),
                                      np.random.get_state()[1].copy())
        def evaluate(delay):
            return paired_timing(model, optim, replay, (wake, wake), 1, old_hold, cur_hold,
                                 delay=delay, penalty=1., replay_seed=967)
        identical = evaluate(0)
        self.assertEqual(identical["arms"]["now"], identical["arms"]["delayed"])
        self.assertEqual(identical["endpoint"]["net"], 0.)
        first = evaluate(2)
        self.assertEqual(first, evaluate(2))
        self.assertGreater(abs(first["endpoint"]["net"]), 1e-10)
        self.assertEqual(first["arms"]["now"]["replay_after_future_wakes"], 0)
        self.assertEqual(first["arms"]["delayed"]["replay_after_future_wakes"], 2)
        for a in first["arms"].values():
            self.assertEqual((a["wake_steps"], a["wake_examples"],
                              a["replay_steps"], a["replay_examples"]), (2, 8, 1, 4))
        self.assertTrue(torch.equal(rbefore, torch.get_rng_state()))
        self.assertEqual(pybefore, random.getstate())
        np.testing.assert_array_equal(npbefore, np.random.get_state()[1])
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in mbefore.items()))
        self.assertTrue(all(torch.equal(g, p.grad) for g, p in zip(gbefore, model.parameters())))
        self.assertEqual(obefore["param_groups"], optim.state_dict()["param_groups"])
        for i, v in obefore["state"].items():
            self.assertTrue(torch.equal(v["momentum_buffer"], optim.state_dict()["state"][i]["momentum_buffer"]))

    def test_cli_has_equal_dose_and_precomputed_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "audit"
            s = main(["--synthetic", "--arch", "mlp", "--tasks", "3", "--steps-per-task", "10",
                      "--batch-size", "8", "--candidate-every", "1", "--checkpoints", "3",
                      "--delay", "2", "--horizon", "3", "--quota", "2", "--buffer-size", "80",
                      "--replay-size", "8", "--diagnostic-per-class", "4", "--out", str(out)])
            self.assertTrue(s["smoke_only"])
            self.assertFalse(s["official_test_loaded"])
            self.assertEqual(s["counts"], {"master_wakes": 30, "master_replays": 4, "pairs": 6,
                                           "branch_replay_steps_per_arm": 6, "branch_wake_steps_per_arm": 18})
            rows = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 6)
            for r in rows:
                self.assertIn(r["task_step"], s["checkpoints_precomputed"][str(r["task"])])
                self.assertEqual(len(r["replay_sha256"]), 64)
                self.assertEqual(len(r["effect"]["arms"]["now"]["trace"]), 4)
                for readout in ("endpoint", "path_average"):
                    effect = r["effect"][readout]
                    self.assertAlmostEqual(effect["net"], effect["net_within_group_ce"]
                                           + effect["net_between_group_ce"], places=5)


if __name__ == "__main__":
    unittest.main()
