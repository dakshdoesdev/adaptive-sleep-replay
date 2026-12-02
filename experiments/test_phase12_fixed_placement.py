import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments.phase12_fixed_placement import budget_checks, main, placement_slot, window_lr


def fake_cifar(_):
    gen = torch.Generator().manual_seed(888)
    xs = torch.randint(255, (80, 3, 32, 32), dtype=torch.uint8, generator=gen)
    ys = torch.arange(10).repeat_interleave(8)
    held = [[8*c, 8*c+1] for c in range(10)]
    train = [8*c+j for c in range(10) for j in range(2, 8)]
    return xs, ys, train, held


def tiny_model(*unused):
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4),
                         nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 10))


class FixedPlacementTest(unittest.TestCase):
    def test_early_and_late_share_exact_window_learning_rate(self):
        args = SimpleNamespace(window=4, warmup=32, lr=.08)
        early, late = (placement_slot(m, args.window) for m in ("early", "late"))
        self.assertEqual((early, late), (0, 3))
        rates = [window_lr(args, i, 64) for i in range(64)]
        self.assertEqual(rates[::4], rates[3::4])
        self.assertGreater(len(set(rates)), 2)
        with self.assertRaises(ValueError):
            placement_slot("early", 1)

    def test_cpu_protocol_matches_augmented_wake_and_replay_not_slots(self):
        with tempfile.TemporaryDirectory() as d, \
                patch("experiments.phase12_fixed_placement.partitions", side_effect=fake_cifar), \
                patch("experiments.phase12_fixed_placement.build_model", side_effect=tiny_model):
            out = Path(d) / "run"
            report = main(["--data-dir", "not-used", "--out", str(out), "--device", "cpu", "--seed", "43",
                           "--tasks", "3", "--epochs", "2", "--batch-size", "2", "--steps-per-epoch",
                           "4", "--window", "4", "--replay-per-wake", "1", "--buffer-size", "40",
                           "--verify-transformed-batches"])
            self.assertTrue(report["complete"])
            self.assertTrue(report["smoke_only"])
            self.assertFalse(report["official_test_loaded"])
            self.assertEqual(report["arm_execution_order"], ("late", "early"))
            self.assertTrue(all(report["budget_checks"].values()))
            self.assertTrue((out / "summary.json").exists())
            self.assertFalse((out / "summary.partial").exists())
            early, late = (report["arms"][m] for m in ("early", "late"))
            for arm in (early, late):
                self.assertEqual((arm["wake_steps"], arm["replay_steps"], arm["wake_examples"],
                                  arm["replay_examples"], arm["optimizer_steps"]), (24, 4, 48, 16, 24))
            self.assertEqual([t["chosen_slots"] for t in early["tasks"]], [[], [0, 4], [0, 4]])
            self.assertEqual([t["chosen_slots"] for t in late["tasks"]], [[], [3, 7], [3, 7]])
            for k in ("replay_raw_content_sha256", "transformed_wake_sha256",
                      "transformed_replay_sha256", "replay_lr_sha256"):
                self.assertEqual(early["tasks"][-1][k], late["tasks"][-1][k])
                self.assertNotEqual(early["tasks"][-1][k], early["tasks"][0][k])
            self.assertNotEqual(early["final_state_sha256"], late["final_state_sha256"])
            changed = copy.deepcopy(late)
            changed["tasks"][1]["replay_raw_content_sha256"] = "bad"
            self.assertFalse(budget_checks(early, changed, 4)["task_replay_raw_content_sha256"])
            changed["tasks"][1]["chosen_slots"] = early["tasks"][1]["chosen_slots"]
            self.assertFalse(budget_checks(early, changed, 4)["early_and_late_offsets"])
            self.assertEqual(json.loads((out/"summary.json").read_text())["early_minus_late"],
                             report["early_minus_late"])


if __name__ == "__main__":
    unittest.main()
