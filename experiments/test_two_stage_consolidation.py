#!/usr/bin/env python3
"""test_two_stage_consolidation.py — Unit Tests for Two-Stage Gated Consolidation Engine.

Daksh Verma (BCA AI, Chitkara University)
Repository: adaptive-sleep-replay
"""

import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F

from compare_two_stage_consolidation import (
    ReservoirBuffer,
    _get_final_params,
    build_model,
    compute_metrics,
    final_layer_grad_cosine,
    measure_forward_flops,
)


class TwoStageConsolidationUnitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cpu")
        self.model = build_model("mlp", "mnist", num_classes=10).to(self.device)

    def test_reservoir_buffer_capacity_and_logits(self):
        buf = ReservoirBuffer(capacity=50, device=self.device)
        x = torch.randn(100, 1, 28, 28)
        y = torch.randint(0, 10, (100,))
        logits = torch.randn(100, 10)

        buf.add(x, y, logits)
        self.assertEqual(len(buf), 50)
        self.assertEqual(buf.seen, 100)

        sx, sy, sl = buf.sample(16)
        self.assertEqual(sx.size(), (16, 1, 28, 28))
        self.assertEqual(sy.size(), (16,))
        self.assertIsNotNone(sl)
        self.assertEqual(sl.size(), (16, 10))

    def test_final_layer_grad_cosine(self):
        x = torch.randn(16, 1, 28, 28)
        y = torch.randint(0, 10, (16,))
        mx = torch.randn(16, 1, 28, 28)
        my = torch.randint(0, 10, (16,))

        la = F.cross_entropy(self.model(x), y)
        lb = F.cross_entropy(self.model(mx), my)

        cos_sim = final_layer_grad_cosine(self.model, la, lb)
        self.assertIsInstance(cos_sim, float)
        self.assertTrue(-1.0001 <= cos_sim <= 1.0001)

    def test_measure_forward_flops(self):
        sample_x = torch.randn(1, 1, 28, 28)
        flops = measure_forward_flops(self.model, sample_x)
        self.assertGreater(flops, 1000)

    def test_compute_metrics_shapes_and_values(self):
        # 5x5 accuracy matrix where T1 suffers forgetting
        acc_mat = np_mat = torch.tensor([
            [0.95, 0.00, 0.00, 0.00, 0.00],
            [0.80, 0.92, 0.00, 0.00, 0.00],
            [0.60, 0.75, 0.90, 0.00, 0.00],
            [0.40, 0.60, 0.80, 0.88, 0.00],
            [0.20, 0.50, 0.70, 0.82, 0.94],
        ]).numpy()

        m = compute_metrics(acc_mat)
        self.assertIn("final_average_accuracy", m)
        self.assertIn("average_forgetting", m)
        # Expected final avg acc: mean of [0.20, 0.50, 0.70, 0.82, 0.94] = 0.632
        self.assertAlmostEqual(m["final_average_accuracy"], 0.632, places=3)
        # Task 0 forgetting: max(0.95) - 0.20 = 0.75
        self.assertGreater(m["average_forgetting"], 0.0)


if __name__ == "__main__":
    unittest.main()
