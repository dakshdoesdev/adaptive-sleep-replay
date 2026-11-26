"""CPU-only regression and scientific-invariant tests for experiments/forgetting_prediction.py."""
from __future__ import annotations

import copy
import json
import math
import random
import subprocess
import tempfile
import unittest
import unittest.mock
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import forgetting_prediction as fp


class MixedModeNet(nn.Module):
    """Tiny net with BatchNorm, Dropout, and Linear head for state/RNG invariant tests."""

    def __init__(self, in_dim: int = 6, hidden: int = 8, num_classes: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn(self.fc1(x)))
        return self.fc2(self.drop(h))


def _snapshot_rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _assert_rng_equal(testcase: unittest.TestCase, before, after) -> None:
    py_a, np_a, th_a = before
    py_b, np_b, th_b = after
    testcase.assertEqual(py_a, py_b)
    testcase.assertEqual(np_a[0], np_b[0])
    np.testing.assert_array_equal(np_a[1], np_b[1])
    testcase.assertEqual(np_a[2:], np_b[2:])
    torch.testing.assert_close(th_a, th_b, rtol=0.0, atol=0.0)


def _clone_model_and_sgd(model: nn.Module, optimizer: torch.optim.SGD):
    cloned = copy.deepcopy(model)
    cloned_opt = torch.optim.SGD(cloned.parameters(), **optimizer.defaults)
    cloned_opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return cloned, cloned_opt


class ForgettingPredictionTests(unittest.TestCase):
    def test_preserve_rng_and_evaluation_restore_mixed_modes_and_on_exception(self):
        model = MixedModeNet()
        model.fc1.train(True)
        model.bn.train(False)
        model.drop.train(True)
        model.fc2.train(False)
        expected_modes = {name: mod.training for name, mod in model.named_modules()}

        baseline_rng = _snapshot_rng()
        with fp.preserve_rng(), fp.evaluation(model):
            self.assertTrue(all(not mod.training for mod in model.modules()))
            random.random()
            np.random.rand(3)
            torch.randn(4)
        for name, mod in model.named_modules():
            self.assertEqual(mod.training, expected_modes[name])
        _assert_rng_equal(self, baseline_rng, _snapshot_rng())

        with self.assertRaises(RuntimeError), fp.preserve_rng(), fp.evaluation(model):
            self.assertFalse(model.drop.training)
            torch.randn(2)
            raise RuntimeError("boom")
        for name, mod in model.named_modules():
            self.assertEqual(mod.training, expected_modes[name])
        _assert_rng_equal(self, baseline_rng, _snapshot_rng())

    def test_diagnose_update_matches_wake_step_params_bn_optimizer_and_rng_with_momentum(self):
        fp.set_seed(11)
        model_a = MixedModeNet()
        opt_a = torch.optim.SGD(model_a.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)

        warmup_x = torch.randn(8, 6)
        warmup_y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
        fp.wake_step(model_a, opt_a, (warmup_x, warmup_y), task=0, ace=True, seen_max=-1)

        model_b, opt_b = _clone_model_and_sgd(model_a, opt_a)

        batch = (torch.randn(6, 6), torch.tensor([2, 3, 2, 3, 2, 3]))
        probe = (torch.randn(4, 6), torch.tensor([0, 1, 0, 1]))
        diagnostic = (torch.randn(6, 6), torch.tensor([0, 1, 0, 1, 0, 1]))
        with fp.evaluation(model_a), torch.no_grad():
            reference = model_a(probe[0]).detach().clone()

        pre_rng = _snapshot_rng()
        diag = fp.diagnose_update(
            model_a, opt_a, batch, probe, diagnostic, reference, task=1, ace=True, seen_max=1, ema=0.5
        )
        post_rng_a = _snapshot_rng()

        random.setstate(pre_rng[0])
        np.random.set_state(pre_rng[1])
        torch.set_rng_state(pre_rng[2])
        wake = fp.wake_step(model_b, opt_b, batch, task=1, ace=True, seen_max=1)
        post_rng_b = _snapshot_rng()

        for pa, pb in zip(model_a.parameters(), model_b.parameters()):
            torch.testing.assert_close(pa, pb, rtol=0.0, atol=0.0)
        for (na, ba), (nb, bb) in zip(model_a.named_buffers(), model_b.named_buffers()):
            self.assertEqual(na, nb)
            torch.testing.assert_close(ba, bb, rtol=0.0, atol=0.0)
        self.assertEqual(len(opt_a.state), len(opt_b.state))
        for sa, sb in zip(opt_a.state.values(), opt_b.state.values()):
            torch.testing.assert_close(sa["momentum_buffer"], sb["momentum_buffer"], rtol=0.0, atol=0.0)
        _assert_rng_equal(self, post_rng_a, post_rng_b)

        self.assertAlmostEqual(diag["scores"]["wake_loss"], wake["loss"], places=7)
        self.assertAlmostEqual(diag["scores"]["pud_gradient_norm"], wake["gradient_norm"], places=7)
        self.assertEqual(diag["seen_max"], wake["seen_max"])
        self.assertIn("damage", diag["target"])
        self.assertIn("damage_including_bn", diag["target"])

    def test_taylor_direction_sign_on_tiny_linear_net(self):
        # Single linear layer without bias or momentum: first-order Taylor predicts damage sign.
        net = nn.Sequential(nn.Linear(4, 2, bias=False))
        with torch.no_grad():
            net[0].weight.zero_()
        opt = torch.optim.SGD(net.parameters(), lr=1e-4, momentum=0.0, weight_decay=0.0)

        probe = (torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.tensor([0]))
        ref = torch.tensor([[1.0, 0.0]])

        # Conflicting wake batch: same feature direction, opposite label -> hurts probe loss.
        conflict_batch = (torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.tensor([1]))
        res_conflict = fp.diagnose_update(
            net, opt, conflict_batch, probe, probe, ref, task=1, ace=False, seen_max=1
        )
        self.assertGreater(res_conflict["scores"]["head_interference"], 0.99)
        self.assertGreater(res_conflict["scores"]["full_interference"], 0.99)
        self.assertGreater(res_conflict["scores"]["full_sgd_predicted_damage"], 0.0)
        self.assertGreater(res_conflict["scores"]["full_actual_update_predicted_damage"], 0.0)
        self.assertGreater(res_conflict["target"]["damage"], 0.0)
        self.assertAlmostEqual(
            res_conflict["target"]["damage"],
            res_conflict["scores"]["full_actual_update_predicted_damage"],
            places=6,
        )

        # Aligned wake batch: same feature and label -> reduces probe loss.
        aligned_batch = (torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.tensor([0]))
        res_aligned = fp.diagnose_update(
            net, opt, aligned_batch, probe, probe, ref, task=1, ace=False, seen_max=1
        )
        self.assertLess(res_aligned["scores"]["head_interference"], -0.99)
        self.assertLess(res_aligned["scores"]["full_interference"], -0.99)
        self.assertLess(res_aligned["scores"]["full_sgd_predicted_damage"], 0.0)
        self.assertLess(res_aligned["scores"]["full_actual_update_predicted_damage"], 0.0)
        self.assertLess(res_aligned["target"]["damage"], 0.0)
        self.assertAlmostEqual(
            res_aligned["target"]["damage"],
            res_aligned["scores"]["full_actual_update_predicted_damage"],
            places=6,
        )

    def test_actual_update_norm_matches_lr_grad_without_momentum_and_differs_with_momentum(self):
        x = torch.tensor([[1.0, 0.5, -0.5, 0.2], [-0.4, 1.2, 0.3, -0.8]])
        y = torch.tensor([0, 1])
        probe = (x.clone(), y.clone())
        ref = torch.ones(2, 2)

        # Plain SGD (momentum=0, wd=0): ||Delta theta|| == lr * ||g||
        net_sgd = nn.Sequential(nn.Linear(4, 2))
        opt_sgd = torch.optim.SGD(net_sgd.parameters(), lr=0.05, momentum=0.0, weight_decay=0.0)
        res_sgd = fp.diagnose_update(
            net_sgd, opt_sgd, (x, y), probe, probe, ref, task=1, ace=False, seen_max=1
        )
        self.assertAlmostEqual(
            res_sgd["scores"]["optimizer_update_norm"],
            0.05 * res_sgd["scores"]["pud_gradient_norm"],
            places=6,
        )
        self.assertAlmostEqual(
            res_sgd["scores"]["full_actual_update_predicted_damage"],
            res_sgd["scores"]["full_sgd_predicted_damage"],
            places=6,
        )

        # Momentum SGD after orthogonal warmup step: ||Delta theta|| != lr * ||g||
        net_mom = nn.Sequential(nn.Linear(4, 2))
        opt_mom = torch.optim.SGD(net_mom.parameters(), lr=0.05, momentum=0.9, weight_decay=0.0)
        fp.wake_step(net_mom, opt_mom, (x, y), task=0, ace=False)
        res_mom = fp.diagnose_update(
            net_mom, opt_mom, (x, torch.tensor([1, 0])), probe, probe, ref, task=1, ace=False, seen_max=1
        )
        self.assertNotAlmostEqual(
            res_mom["scores"]["optimizer_update_norm"],
            0.05 * res_mom["scores"]["pud_gradient_norm"],
            places=3,
        )
        self.assertNotAlmostEqual(
            res_mom["scores"]["full_actual_update_predicted_damage"],
            res_mom["scores"]["full_sgd_predicted_damage"],
            places=4,
        )

    def test_counterfactual_preserves_master_and_runs_equal_future_batches_with_preserved_rng(self):
        fp.set_seed(21)
        model = MixedModeNet()
        opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        fp.wake_step(model, opt, (torch.randn(6, 6), torch.tensor([0, 1, 0, 1, 0, 1])), task=0, ace=True)

        master_params = [p.detach().clone() for p in model.parameters()]
        master_buffers = {n: b.detach().clone() for n, b in model.named_buffers()}
        master_opt_state = copy.deepcopy(opt.state_dict())
        master_modes = {n: m.training for n, m in model.named_modules()}
        future = [
            (torch.randn(5, 6), torch.tensor([2, 3, 2, 3, 2])),
            (torch.randn(4, 6), torch.tensor([3, 2, 3, 2])),
        ]
        replay = (torch.randn(4, 6), torch.tensor([0, 1, 0, 1]))
        old_diag = (torch.randn(4, 6), torch.tensor([0, 1, 0, 1]))
        new_diag = (torch.randn(4, 6), torch.tensor([2, 3, 2, 3]))
        pre_rng = _snapshot_rng()

        res = fp.counterfactual(model, opt, future, replay, old_diag, new_diag, task=1, ace=True, seen_max=1)

        # Master model, optimizer, modes, and RNG remain intact.
        for p, mp in zip(model.parameters(), master_params):
            torch.testing.assert_close(p, mp, rtol=0.0, atol=0.0)
        for n, b in model.named_buffers():
            torch.testing.assert_close(b, master_buffers[n], rtol=0.0, atol=0.0)
        for n, m in model.named_modules():
            self.assertEqual(m.training, master_modes[n])
        self.assertEqual(len(opt.state_dict()["state"]), len(master_opt_state["state"]))
        for k, val in opt.state_dict()["state"].items():
            torch.testing.assert_close(
                val["momentum_buffer"],
                master_opt_state["state"][k]["momentum_buffer"],
                rtol=0.0,
                atol=0.0,
            )
        _assert_rng_equal(self, pre_rng, _snapshot_rng())

        # Verify replay branch does not shift dropout RNG seen by future wake batches.
        orig_wake = fp.wake_step
        calls = []

        def spy_wake(m, o, b, t, ace=True, seen_max=-1, keep_grads=False):
            calls.append((ace, torch.rand(1).item()))
            if not ace:
                # Consume arbitrary RNG inside replay branch; preserve_rng must shield future.
                torch.randn(17)
                random.random()
                np.random.rand(5)
                return {"loss": 0.0, "gradient_norm": 0.0, "grads": None, "seen_max": seen_max}
            return orig_wake(m, o, b, t, ace=ace, seen_max=seen_max, keep_grads=keep_grads)

        with unittest.mock.patch.object(fp, "wake_step", side_effect=spy_wake):
            noop_res = fp.counterfactual(model, opt, future, replay, old_diag, new_diag, task=1, ace=True, seen_max=1)
        # Calls: [False future0, False future1, True replay (ace=False), True future0, True future1]
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[0], calls[3])
        self.assertEqual(calls[1], calls[4])
        self.assertAlmostEqual(noop_res["old_loss_benefit"], 0.0, places=7)
        self.assertAlmostEqual(noop_res["new_loss_cost"], 0.0, places=7)

        self.assertEqual(res["future_steps"], 2)
        self.assertEqual(res["future_examples_per_arm"], 9)
        self.assertEqual(res["extra_replay_examples"], 4)
        self.assertEqual(res["arms"]["False"]["replay_seconds"], 0.0)
        self.assertGreaterEqual(res["arms"]["True"]["replay_seconds"], 0.0)
        self.assertAlmostEqual(
            res["old_loss_benefit"],
            res["arms"]["False"]["old_loss"] - res["arms"]["True"]["old_loss"],
            places=8,
        )
        self.assertAlmostEqual(
            res["new_loss_cost"],
            res["arms"]["True"]["new_loss"] - res["arms"]["False"]["new_loss"],
            places=8,
        )

    def test_make_data_synthetic_split_disjoint_and_validates_size(self):
        args = Namespace(synthetic=True, seed=42, diagnostic_per_class=16, data_dir=".")
        dataset, targets, train, diagnostic = fp.make_data(args)
        self.assertEqual(len(dataset), 640)
        self.assertEqual(len(diagnostic), 160)
        self.assertEqual(len(train), 480)
        self.assertTrue(set(train).isdisjoint(diagnostic))
        self.assertEqual(set(train) | set(diagnostic), set(range(len(dataset))))
        for c in range(10):
            self.assertEqual(int((targets[diagnostic] == c).sum()), 16)
            self.assertEqual(int((targets[train] == c).sum()), 48)

        bad_args = Namespace(synthetic=True, seed=42, diagnostic_per_class=64, data_dir=".")
        with self.assertRaises(ValueError):
            fp.make_data(bad_args)

    def test_score_metrics_tie_aware_ap_and_missing_constant_handling(self):
        # Tied scores: [0.9, 0.5, 0.5, 0.1] with P=2 -> AP = 0.5*(1/1) + 0.5*(2/3) = 5/6
        scores = [0.9, 0.5, 0.5, 0.1]
        targets_a = [1.0, 0.0, 1.0, 0.0]
        targets_b = [1.0, 1.0, 0.0, 0.0]
        m_a = fp.score_metrics(scores, targets_a, threshold=0.5)
        m_b = fp.score_metrics(scores, targets_b, threshold=0.5)
        self.assertAlmostEqual(m_a["average_precision"], 5.0 / 6.0, places=7)
        self.assertAlmostEqual(m_b["average_precision"], 5.0 / 6.0, places=7)

        # Missing/non-finite entries filtered cleanly; valid 0.0 targets preserved.
        m_filt = fp.score_metrics(
            [None, float("nan"), 0.9, 0.5, 0.5, 0.1, 0.2],
            [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, float("inf")],
            threshold=0.5,
        )
        self.assertEqual(m_filt["n"], 4)
        self.assertAlmostEqual(m_filt["average_precision"], 5.0 / 6.0, places=7)

        # Empty / insufficient / constant edge cases return None rather than fabricated metrics.
        empty = fp.score_metrics([None, float("nan")], [1.0, 2.0], threshold=0.5)
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["spearman"])
        self.assertIsNone(empty["average_precision"])
        self.assertEqual(empty["reason"], "no_finite_pairs")

        const_scores = fp.score_metrics([1.0, 1.0, 1.0], [0.0, 1.0, 2.0], threshold=0.5)
        self.assertIsNone(const_scores["spearman"])
        self.assertIsNotNone(const_scores["average_precision"])
        self.assertEqual(const_scores["reason"], "constant_or_insufficient_data")

        all_neg = fp.score_metrics([0.1, 0.2, 0.3], [0.0, 0.0, 0.0], threshold=0.5)
        self.assertIsNone(all_neg["spearman"])
        self.assertIsNone(all_neg["average_precision"])

    def test_summarize_lag_never_crosses_tasks_or_seeds(self):
        # Within-task scores and damage are positively correlated (+1); cross-task/seed spikes must be ignored.
        def rec(seed, task, sig, dmg, wl=1.0):
            return {
                "seed": seed,
                "task": task,
                "scores": {"wake_loss": wl, "sig": sig},
                "target": {"damage": dmg},
            }

        records = [
            rec(42, 1, 1.0, 0.1),
            rec(42, 1, 2.0, 0.2),
            rec(42, 1, 3.0, 0.3),
            rec(42, 1, 100.0, 0.4),   # last of (42, 1): would pair negatively with (42, 2) if leaked
            rec(42, 2, 1.0, -50.0),   # first of (42, 2)
            rec(42, 2, 2.0, 0.2),
            rec(42, 2, 3.0, 0.3),
            rec(42, 2, 100.0, 0.4),   # last of (42, 2): would pair negatively with (43, 2) if leaked
            rec(43, 2, 1.0, -50.0),
            rec(43, 2, 2.0, 0.2),
            rec(43, 2, 3.0, 0.3),
        ]
        summary = fp.summarize(records, threshold=0.25)
        lead0 = summary["metrics"]["sig/lead_0_check"]
        lead1 = summary["metrics"]["sig/lead_1_check"]
        self.assertEqual(lead0["n"], 11)
        # 11 records across 3 (seed, task) groups -> 11 - 3 = 8 within-group lead-1 pairs.
        self.assertEqual(lead1["n"], 8)
        self.assertGreater(lead1["spearman"], 0.99)

    def test_windows_lookahead_no_dropped_batches(self):
        batches = [("b", i) for i in range(5)]
        out = list(fp.windows(iter(batches), horizon=2))
        self.assertEqual([cur for cur, _ in out], batches)
        self.assertEqual(
            [fut for _, fut in out],
            [
                (("b", 1), ("b", 2)),
                (("b", 2), ("b", 3)),
                (("b", 3), ("b", 4)),
                (("b", 4),),
                (),
            ],
        )
        self.assertEqual(list(fp.windows([], horizon=2)), [])
        self.assertEqual(list(fp.windows([("only",)], horizon=2)), [(("only",), ())])

    def test_synthetic_end_to_end_cpu_run_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run1"
            args = fp.parse_args([
                "--synthetic",
                "--arch", "mlp",
                "--device", "cpu",
                "--task-limit", "2",
                "--steps-per-task", "3",
                "--batch-size", "16",
                "--diagnostic-per-class", "4",
                "--probe-size", "4",
                "--buffer-size", "32",
                "--check-every", "1",
                "--branch-every", "1",
                "--branch-horizon", "1",
                "--out", str(out_dir),
            ])
            summary = fp.run(args)
            self.assertEqual(summary["status"], "COMPLETED")
            self.assertFalse(summary["test_set_accessed"])
            # Task 1 has 3 batches; horizon=1 means steps 1 and 2 get full future=(1,), step 3 gets ().
            lines = (out_dir / "records.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(lines), 3)
            recs = [json.loads(line) for line in lines]
            self.assertIn("counterfactual", recs[0])
            self.assertIn("counterfactual", recs[1])
            self.assertNotIn("counterfactual", recs[2])
            saved_summary = json.loads((out_dir / "summary.json").read_text())
            self.assertEqual(saved_summary["status"], "COMPLETED")
            self.assertIn("metrics_including_bn", saved_summary)
            self.assertIn("counts", saved_summary)
            self.assertIn("metrics_including_bn", saved_summary["by_task"]["1"])
            self.assertTrue(math.isfinite(saved_summary["elapsed_seconds"]))

            with self.assertRaises(FileExistsError):
                fp.run(args)

    def test_branch_schedule_uses_task_step_across_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "task_step_branch"
            args = fp.parse_args([
                "--synthetic",
                "--arch", "mlp",
                "--device", "cpu",
                "--task-limit", "3",
                "--steps-per-task", "10",
                "--batch-size", "4",
                "--diagnostic-per-class", "4",
                "--probe-size", "4",
                "--buffer-size", "32",
                "--check-every", "4",
                "--branch-every", "8",
                "--branch-horizon", "1",
                "--out", str(out_dir),
            ])
            summary = fp.run(args)
            self.assertEqual(summary["status"], "COMPLETED")
            recs = [json.loads(line) for line in (out_dir / "records.jsonl").read_text().splitlines()]
            observed = [(r["task"], r["task_step"], "counterfactual" in r) for r in recs]
            self.assertEqual(
                observed,
                [(1, 4, False), (1, 8, True), (2, 4, False), (2, 8, True)],
            )

    def test_summarize_lead1_controls_target_step_wake_loss(self):
        def rec(task_step, wl, sig, dmg):
            return {
                "seed": 42,
                "task": 1,
                "task_step": task_step,
                "scores": {"wake_loss": wl, "sig": sig},
                "target": {"damage": dmg},
            }

        # sig[i] predicts damage[i+1] solely because both equal target wake_loss[i+1],
        # while source wake_loss[i] is descending (unaligned with target damage[i+1]).
        records = [
            rec(1, 100.0, 10.0, 0.0),
            rec(2, 10.0, 20.0, 10.0),
            rec(3, 20.0, 30.0, 20.0),
            rec(4, 30.0, 40.0, 30.0),
            rec(5, 40.0, 99.0, 40.0),
        ]
        summary = fp.summarize(records, threshold=25.0)
        lead1 = summary["metrics"]["sig/lead_1_check"]
        self.assertEqual(lead1["n"], 4)
        self.assertAlmostEqual(lead1["spearman"], 1.0, places=7)
        # Controlling for b["scores"]["wake_loss"] removes 100% of variance (std==0 -> None).
        self.assertIsNone(lead1["partial_spearman_controlling_wake_loss"])

    def test_run_graceful_without_git_repository(self):
        for exc in (subprocess.CalledProcessError(128, ["git"]), FileNotFoundError("no git")):
            with self.subTest(exc=type(exc).__name__), tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "no_git"
                args = fp.parse_args([
                    "--synthetic",
                    "--arch", "mlp",
                    "--device", "cpu",
                    "--task-limit", "2",
                    "--steps-per-task", "3",
                    "--batch-size", "16",
                    "--diagnostic-per-class", "4",
                    "--probe-size", "4",
                    "--buffer-size", "32",
                    "--check-every", "1",
                    "--branch-every", "1",
                    "--branch-horizon", "1",
                    "--out", str(out_dir),
                ])
                with unittest.mock.patch.object(fp.subprocess, "check_output", side_effect=exc):
                    summary = fp.run(args)
                self.assertEqual(summary["status"], "COMPLETED")
                self.assertIsNone(summary["git_head"])
                saved = json.loads((out_dir / "summary.json").read_text())
                self.assertIsNone(saved["git_head"])

    def test_summarize_alternate_target_and_missing_target_returns_null(self):
        records = [
            {
                "seed": 42,
                "task": 1,
                "scores": {"wake_loss": 1.0, "sig": float(i)},
                "target": {
                    "damage": 0.1 * i,
                    "damage_including_bn": 0.5 - 0.1 * i,
                },
            }
            for i in range(1, 6)
        ]
        base = fp.summarize(records, threshold=0.25)
        alt = fp.summarize(records, threshold=0.25, target="damage_including_bn")
        self.assertAlmostEqual(base["metrics"]["sig/lead_0_check"]["spearman"], 1.0, places=7)
        self.assertAlmostEqual(alt["metrics"]["sig/lead_0_check"]["spearman"], -1.0, places=7)
        self.assertNotEqual(
            base["metrics"]["sig/lead_0_check"]["average_precision"],
            alt["metrics"]["sig/lead_0_check"]["average_precision"],
        )

        # Missing target key or None target values must return n=0 and None metrics.
        missing = fp.summarize(records, threshold=0.25, target="nonexistent_target")
        m_missing = missing["metrics"]["sig/lead_0_check"]
        self.assertEqual(m_missing["n"], 0)
        self.assertIsNone(m_missing["spearman"])
        self.assertIsNone(m_missing["average_precision"])
        self.assertEqual(m_missing["reason"], "no_finite_pairs")

        none_targets = fp.score_metrics([0.1, 0.2, 0.3], [None, None, None], threshold=0.0)
        self.assertEqual(none_targets["n"], 0)
        self.assertIsNone(none_targets["spearman"])
        self.assertIsNone(none_targets["average_precision"])
        self.assertEqual(none_targets["reason"], "no_finite_pairs")


if __name__ == "__main__":
    unittest.main()
