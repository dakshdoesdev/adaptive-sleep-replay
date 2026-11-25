#!/usr/bin/env python3
"""test_phase07_triggers.py — Comprehensive Unit Tests for Phase 07 Triggers & Consolidation Invariants.

Daksh Verma (BCA AI, Chitkara University)
Repository: adaptive-sleep-replay
Phase 07: QA, Unit Test & Publication-Grade Invariant Verification.
"""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from phase07_triggers import (
        ParameterUpdateDynamicsTrigger,
        apply_ace_wake_mask,
        calculate_cached_logit_drift,
        compute_ace_wake_loss,
        compute_exact_flops,
        compute_unmasked_sleep_loss,
        evaluate_logit_drift_trigger,
        flush_momentum_buffer,
        verify_flop_invariants,
    )
except ImportError:
    from experiments.phase07_triggers import (
        ParameterUpdateDynamicsTrigger,
        apply_ace_wake_mask,
        calculate_cached_logit_drift,
        compute_ace_wake_loss,
        compute_exact_flops,
        compute_unmasked_sleep_loss,
        evaluate_logit_drift_trigger,
        flush_momentum_buffer,
        verify_flop_invariants,
    )

try:
    from compare_two_stage_consolidation import build_model, measure_forward_flops
except ImportError:
    from experiments.compare_two_stage_consolidation import build_model, measure_forward_flops


class ParameterUpdateDynamicsTriggerTests(unittest.TestCase):
    """Unit tests for Parameter-Update Dynamics (EMA, Variance, Dynamic Thresholding)."""

    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_parameter_update_norm_single_and_sequence(self) -> None:
        p1 = torch.tensor([1.0, 2.0, 3.0])
        p2 = torch.tensor([4.0, 6.0, 8.0])
        # Delta: [3.0, 4.0, 5.0], norm = sqrt(9 + 16 + 25) = sqrt(50) = 7.0710678
        norm = ParameterUpdateDynamicsTrigger.compute_update_norm(p2, p1)
        self.assertAlmostEqual(norm, math.sqrt(50), places=5)

        # Self-difference is strictly 0.0
        zero_norm = ParameterUpdateDynamicsTrigger.compute_update_norm(p1, p1)
        self.assertAlmostEqual(zero_norm, 0.0)

        # Norm without prev_params is L2 norm of curr_params: sqrt(1+4+9)=sqrt(14)
        direct_norm = ParameterUpdateDynamicsTrigger.compute_update_norm(p1)
        self.assertAlmostEqual(direct_norm, math.sqrt(14), places=5)

    def test_parameter_update_norm_mismatched_shapes_raise_error(self) -> None:
        p1 = torch.zeros(4)
        p2 = torch.zeros(5)
        with self.assertRaises(ValueError):
            ParameterUpdateDynamicsTrigger.compute_update_norm(p1, p2)

        with self.assertRaises(ValueError):
            ParameterUpdateDynamicsTrigger.compute_update_norm([p1], [p1, p2])

    def test_moving_average_convergence(self) -> None:
        # Feed constant update magnitude = 0.5 for 50 steps
        trigger = ParameterUpdateDynamicsTrigger(ema_decay=0.8, min_warmup_steps=5)
        for _ in range(50):
            _, stats = trigger.update(0.5)

        # EMA should converge to 0.5 within numerical tolerance
        self.assertAlmostEqual(trigger.mean, 0.5, places=4)
        # Variance of a constant series must converge to 0.0
        self.assertAlmostEqual(trigger.var, 0.0, places=4)
        self.assertAlmostEqual(stats["std"], 0.0, places=4)

    def test_variance_and_std_non_negative(self) -> None:
        trigger = ParameterUpdateDynamicsTrigger(ema_decay=0.7, min_warmup_steps=0)
        magnitudes = [0.1, 0.5, 0.2, 0.8, 0.05, 0.9, 0.3]
        for mag in magnitudes:
            _, stats = trigger.update(mag)
            self.assertGreaterEqual(stats["var"], 0.0)
            self.assertGreaterEqual(stats["std"], 0.0)
            self.assertAlmostEqual(stats["std"], math.sqrt(stats["var"]), places=6)

    def test_thresholding_trigger_on_spike(self) -> None:
        # Establish stable baseline (mean ~0.1, low variance)
        trigger = ParameterUpdateDynamicsTrigger(
            ema_decay=0.8,
            std_threshold=2.0,
            min_warmup_steps=10,
            cooldown_steps=5,
        )
        for _ in range(20):
            fired, _ = trigger.update(0.10)
            self.assertFalse(fired)

        # Introduce a massive 15x spike: should trigger
        fired, stats = trigger.update(1.50)
        self.assertTrue(fired)
        self.assertEqual(stats["triggered"], 1.0)
        self.assertEqual(trigger.last_trigger_step, 21)

    def test_relative_thresholding_trigger(self) -> None:
        trigger = ParameterUpdateDynamicsTrigger(
            ema_decay=0.9,
            std_threshold=0.0,  # disable std check
            min_warmup_steps=5,
            rel_threshold=0.50,  # 50% relative increase
        )
        for _ in range(10):
            trigger.update(1.0)

        # Relative increase of 20% should not trigger (0.20 <= 0.50)
        fired, _ = trigger.update(1.20)
        self.assertFalse(fired)

        # Relative increase of 80% should trigger (0.80 > 0.50)
        fired, stats = trigger.update(1.80)
        self.assertTrue(fired)

    def test_warmup_suppresses_triggers(self) -> None:
        # Huge spike at step 2, but min_warmup_steps = 10 -> suppressed
        trigger = ParameterUpdateDynamicsTrigger(min_warmup_steps=10, std_threshold=1.0)
        fired, stats = trigger.update(1.0)
        self.assertFalse(fired)
        self.assertEqual(stats["in_warmup"], 1.0)

        fired, stats = trigger.update(100.0)
        self.assertFalse(fired)
        self.assertEqual(stats["in_warmup"], 1.0)

    def test_cooldown_suppresses_rapid_refiring(self) -> None:
        trigger = ParameterUpdateDynamicsTrigger(
            ema_decay=0.8,
            min_warmup_steps=3,
            cooldown_steps=4,
            std_threshold=1.5,
        )
        for _ in range(5):
            trigger.update(0.1)

        # Spike triggers at step 6
        fired_step6, _ = trigger.update(2.0)
        self.assertTrue(fired_step6)
        self.assertEqual(trigger.last_trigger_step, 6)

        # Steps 7, 8, 9, 10 must be blocked by cooldown even under spikes
        fired_step7, stats7 = trigger.update(2.0)
        self.assertFalse(fired_step7)
        self.assertEqual(stats7["in_cooldown"], 1.0)

        # Steps 8-10 receive normal updates
        for _ in range(8, 11):
            trigger.update(0.1)

        # Step 11: cooldown elapsed (11 - 6 = 5 > 4), should be allowed to trigger again on spike
        fired_step11, stats11 = trigger.update(3.0)
        self.assertTrue(fired_step11)
        self.assertEqual(stats11["in_cooldown"], 0.0)
        self.assertEqual(trigger.last_trigger_step, 11)

    def test_reset_restores_clean_state(self) -> None:
        trigger = ParameterUpdateDynamicsTrigger(min_warmup_steps=2)
        trigger.update(0.5)
        trigger.update(1.0)
        self.assertEqual(trigger.step_count, 2)
        self.assertGreater(trigger.mean, 0.0)

        trigger.reset()
        self.assertEqual(trigger.step_count, 0)
        self.assertIsNone(trigger.last_trigger_step)
        self.assertEqual(trigger.mean, 0.0)
        self.assertEqual(trigger.var, 0.0)

    def test_invalid_init_parameters(self) -> None:
        with self.assertRaises(ValueError):
            ParameterUpdateDynamicsTrigger(ema_decay=1.0)
        with self.assertRaises(ValueError):
            ParameterUpdateDynamicsTrigger(ema_decay=-0.1)
        with self.assertRaises(ValueError):
            ParameterUpdateDynamicsTrigger(std_threshold=-1.0)
        with self.assertRaises(ValueError):
            ParameterUpdateDynamicsTrigger(min_warmup_steps=-5)
        with self.assertRaises(ValueError):
            ParameterUpdateDynamicsTrigger(cooldown_steps=-1)


class CachedLogitDriftTests(unittest.TestCase):
    """Unit tests for Cached-Logit Drift Calculation & Thresholding."""

    def setUp(self) -> None:
        torch.manual_seed(42)
        self.cached_logits = torch.randn(8, 10)

    def test_zero_drift_for_identical_logits(self) -> None:
        for metric in ["mse", "rmse", "l1", "kl", "cosine"]:
            drift = calculate_cached_logit_drift(self.cached_logits, self.cached_logits, metric=metric)
            self.assertAlmostEqual(drift, 0.0, places=5)

    def test_monotonic_drift_with_increasing_perturbation(self) -> None:
        noise_small = torch.randn_like(self.cached_logits) * 0.1
        noise_medium = torch.randn_like(self.cached_logits) * 0.5
        noise_large = torch.randn_like(self.cached_logits) * 2.0

        d_small = calculate_cached_logit_drift(self.cached_logits + noise_small, self.cached_logits, metric="mse")
        d_med = calculate_cached_logit_drift(self.cached_logits + noise_medium, self.cached_logits, metric="mse")
        d_large = calculate_cached_logit_drift(self.cached_logits + noise_large, self.cached_logits, metric="mse")

        self.assertLess(d_small, d_med)
        self.assertLess(d_med, d_large)

    def test_kl_divergence_drift_and_temperature_scaling(self) -> None:
        # Non-uniform perturbation that alters relative class probabilities
        delta = torch.zeros_like(self.cached_logits)
        delta[:, 0] = 2.0  # boost class 0
        perturbed = self.cached_logits + delta

        # KL at T=1.0
        drift_t1 = calculate_cached_logit_drift(perturbed, self.cached_logits, metric="kl", temperature=1.0)
        # KL at T=2.0 (softer distribution reduces KL distance)
        drift_t2 = calculate_cached_logit_drift(perturbed, self.cached_logits, metric="kl", temperature=2.0)

        self.assertGreater(drift_t1, 0.0)
        self.assertGreater(drift_t2, 0.0)
        # Temperature smoothing brings distributions closer to uniform, reducing divergence
        self.assertLess(drift_t2, drift_t1)

        with self.assertRaises(ValueError):
            calculate_cached_logit_drift(perturbed, self.cached_logits, metric="kl", temperature=0.0)

    def test_cosine_drift_bounds(self) -> None:
        # Inverted logits -> cosine distance should be ~2.0
        inverted = -self.cached_logits
        cos_drift = calculate_cached_logit_drift(inverted, self.cached_logits, metric="cosine")
        self.assertAlmostEqual(cos_drift, 2.0, places=4)

        # Identical logits -> cosine distance is 0.0
        zero_cos = calculate_cached_logit_drift(self.cached_logits, self.cached_logits, metric="cosine")
        self.assertAlmostEqual(zero_cos, 0.0, places=5)

    def test_drift_trigger_decision(self) -> None:
        curr_logits = self.cached_logits + 0.3
        mse_drift = calculate_cached_logit_drift(curr_logits, self.cached_logits, metric="mse")

        # Threshold slightly above actual drift -> False
        triggered, d = evaluate_logit_drift_trigger(curr_logits, self.cached_logits, threshold=mse_drift + 0.05)
        self.assertFalse(triggered)
        self.assertAlmostEqual(d, mse_drift)

        # Threshold slightly below actual drift -> True
        triggered, d = evaluate_logit_drift_trigger(curr_logits, self.cached_logits, threshold=mse_drift - 0.01)
        self.assertTrue(triggered)
        self.assertAlmostEqual(d, mse_drift)

        with self.assertRaises(ValueError):
            evaluate_logit_drift_trigger(curr_logits, self.cached_logits, threshold=-0.1)

    def test_empty_or_mismatched_tensors(self) -> None:
        empty = torch.empty(0, 10)
        self.assertEqual(calculate_cached_logit_drift(empty, empty), 0.0)

        mismatched = torch.randn(8, 5)
        with self.assertRaises(ValueError):
            calculate_cached_logit_drift(self.cached_logits, mismatched)

        with self.assertRaises(ValueError):
            calculate_cached_logit_drift(self.cached_logits, self.cached_logits, metric="unsupported")


class TwoStageACEMaskingTests(unittest.TestCase):
    """Unit tests for Two-Stage ER-ACE Masking Logic & Momentum Flush."""

    def setUp(self) -> None:
        torch.manual_seed(42)
        self.num_classes = 10
        self.cpt = 2  # 5 tasks total: [0-1], [2-3], [4-5], [6-7], [8-9]

    def test_ace_wake_mask_values_and_invariants(self) -> None:
        logits = torch.randn(4, self.num_classes)
        task_id = 2  # Active classes: [4, 5]
        masked = apply_ace_wake_mask(logits, task_id=task_id, classes_per_task=self.cpt)

        # Active classes (4, 5) must retain original values
        self.assertTrue(torch.allclose(masked[:, 4:6], logits[:, 4:6]))

        # Past classes (0, 1, 2, 3) must be -inf
        self.assertTrue(torch.all(masked[:, :4] == float("-inf")))

        # Future classes (6, 7, 8, 9) must be -inf
        self.assertTrue(torch.all(masked[:, 6:] == float("-inf")))

    def test_ace_wake_gradient_isolation(self) -> None:
        """Core continual learning property: ACE wake masking prevents negative gradients on past classes."""
        fc = nn.Linear(8, self.num_classes, bias=True)
        x = torch.randn(4, 8)
        # Task 1 targets: classes 2 and 3
        y = torch.tensor([2, 3, 2, 3])

        logits = fc(x)
        loss = compute_ace_wake_loss(logits, y, task_id=1, classes_per_task=self.cpt)
        fc.zero_grad()
        loss.backward()

        grad_w = fc.weight.grad  # shape: (10, 8)
        self.assertIsNotNone(grad_w)

        # Gradients on current task classes (2, 3) must be non-zero
        self.assertGreater(grad_w[2:4].abs().sum().item(), 1e-6)

        # Gradients on unmasked past classes (0, 1) and future classes (4..9) must be EXACTLY 0.0
        self.assertEqual(grad_w[:2].abs().sum().item(), 0.0)
        self.assertEqual(grad_w[4:].abs().sum().item(), 0.0)

    def test_momentum_buffer_flush(self) -> None:
        """Verifies that flush_momentum_buffer zeros all SGD momentum state."""
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

        # Perform 3 optimization steps to accumulate momentum
        for _ in range(3):
            out = model(torch.randn(4, 8))
            loss = F.cross_entropy(out, torch.tensor([0, 1, 2, 3]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Check momentum buffers exist and are non-zero before flush
        has_non_zero_momentum = False
        for group in optimizer.param_groups:
            for p in group["params"]:
                buf = optimizer.state[p].get("momentum_buffer", None)
                if buf is not None and buf.abs().sum().item() > 0:
                    has_non_zero_momentum = True
        self.assertTrue(has_non_zero_momentum)

        # Flush momentum buffers
        flushed_count = flush_momentum_buffer(optimizer)
        self.assertGreater(flushed_count, 0)

        # Verify every buffer is now strictly 0.0
        for group in optimizer.param_groups:
            for p in group["params"]:
                buf = optimizer.state[p].get("momentum_buffer", None)
                if buf is not None:
                    self.assertEqual(buf.abs().sum().item(), 0.0)

    def test_sleep_burst_unmasked_gradient_propagation(self) -> None:
        """During sleep consolidation burst, all classes receive gradients."""
        model = nn.Linear(8, self.num_classes)
        wake_x = torch.randn(2, 8)
        wake_y = torch.tensor([4, 5])  # Task 2 classes
        buf_x = torch.randn(2, 8)
        buf_y = torch.tensor([0, 2])  # Past classes from Tasks 0 and 1

        loss = compute_unmasked_sleep_loss(model, wake_x, wake_y, buf_x, buf_y)
        model.zero_grad()
        loss.backward()

        grad_w = model.weight.grad
        # Both past classes (0, 2) and current classes (4, 5) must receive gradients
        self.assertGreater(grad_w[0].abs().sum().item(), 0.0)
        self.assertGreater(grad_w[2].abs().sum().item(), 0.0)
        self.assertGreater(grad_w[4].abs().sum().item(), 0.0)
        self.assertGreater(grad_w[5].abs().sum().item(), 0.0)

    def test_invalid_ace_parameters(self) -> None:
        logits = torch.randn(2, 10)
        with self.assertRaises(ValueError):
            apply_ace_wake_mask(logits, task_id=-1, classes_per_task=2)
        with self.assertRaises(ValueError):
            apply_ace_wake_mask(logits, task_id=0, classes_per_task=0)
        with self.assertRaises(ValueError):
            apply_ace_wake_mask(logits, task_id=5, classes_per_task=2)  # Range [10, 12) >= 10


class ExactFLOPCountingInvariantTests(unittest.TestCase):
    """Unit tests for Exact FLOP Counting (Forward = 1 FLOP unit, Backward = 2 FLOP units)."""

    def test_forward_and_backward_flop_ratio(self) -> None:
        fwd_flops = 1000.0
        res = compute_exact_flops(
            fwd_flops_per_sample=fwd_flops,
            train_fwd=100,
            train_bwd=100,
        )
        # Backward is exactly 2.0x forward: 100 * 1000 + 100 * 2000 = 300,000 FLOPs
        self.assertEqual(res["train_flops"], 300_000.0)
        self.assertEqual(res["total_flops"], 300_000.0)

    def test_flop_accounting_conservation(self) -> None:
        fwd_flops = 500.0
        res = compute_exact_flops(
            fwd_flops_per_sample=fwd_flops,
            train_fwd=50,
            train_bwd=50,
            probe_fwd=16,
            gcheck_fwd=32,
            gcheck_bwd=32,
            replay_fwd=64,
            replay_bwd=64,
        )
        # Check conservation law: Total = Train + Monitoring + Replay
        expected_train = 50 * 500.0 + 50 * 1000.0  # 75,000
        expected_mon = (16 + 32) * 500.0 + 32 * 1000.0  # 24,000 + 32,000 = 56,000
        expected_replay = 64 * 500.0 + 64 * 1000.0  # 32,000 + 64,000 = 96,000
        expected_total = expected_train + expected_mon + expected_replay  # 227,000

        self.assertAlmostEqual(res["train_flops"], expected_train)
        self.assertAlmostEqual(res["monitoring_flops"], expected_mon)
        self.assertAlmostEqual(res["replay_flops"], expected_replay)
        self.assertAlmostEqual(res["total_flops"], expected_total)
        self.assertTrue(verify_flop_invariants(res))

    def test_non_negativity_invariants(self) -> None:
        with self.assertRaises(ValueError):
            compute_exact_flops(fwd_flops_per_sample=-10.0, train_fwd=10, train_bwd=10)

        with self.assertRaises(ValueError):
            compute_exact_flops(fwd_flops_per_sample=100.0, train_fwd=-1, train_bwd=10)

        with self.assertRaises(ValueError):
            compute_exact_flops(fwd_flops_per_sample=100.0, train_fwd=10, train_bwd=10, probe_fwd=-5)

    def test_zero_overhead_when_monitoring_or_replay_inactive(self) -> None:
        res = compute_exact_flops(
            fwd_flops_per_sample=1000.0,
            train_fwd=10,
            train_bwd=10,
            probe_fwd=0,
            gcheck_fwd=0,
            gcheck_bwd=0,
            replay_fwd=0,
            replay_bwd=0,
        )
        self.assertEqual(res["monitoring_flops"], 0.0)
        self.assertEqual(res["replay_flops"], 0.0)
        self.assertEqual(res["total_flops"], res["train_flops"])
        self.assertTrue(verify_flop_invariants(res))

    def test_verify_flop_invariants_validator(self) -> None:
        valid_dict = {
            "train_flops": 100.0,
            "monitoring_flops": 20.0,
            "replay_flops": 30.0,
            "total_flops": 150.0,
        }
        self.assertTrue(verify_flop_invariants(valid_dict))

        # Broken sum
        invalid_sum = dict(valid_dict, total_flops=200.0)
        self.assertFalse(verify_flop_invariants(invalid_sum))

        # Negative value
        negative_dict = dict(valid_dict, replay_flops=-10.0, total_flops=110.0)
        self.assertFalse(verify_flop_invariants(negative_dict))

        # Monitoring exceeds total
        excessive_mon = dict(valid_dict, monitoring_flops=200.0, total_flops=150.0)
        self.assertFalse(verify_flop_invariants(excessive_mon))

        # Missing key raises KeyError
        with self.assertRaises(KeyError):
            verify_flop_invariants({"train_flops": 10.0})

    def test_integration_with_measure_forward_flops(self) -> None:
        """Integration test verifying FLOP counting consistency with the repo model architecture."""
        model = build_model("mlp", "mnist", num_classes=10)
        sample_x = torch.randn(1, 1, 28, 28)
        fwd_flops = measure_forward_flops(model, sample_x)

        self.assertGreater(fwd_flops, 1000.0)

        # Batch of 16
        flops_dict = compute_exact_flops(
            fwd_flops_per_sample=fwd_flops,
            train_fwd=16,
            train_bwd=16,
            probe_fwd=8,
            gcheck_fwd=16,
            gcheck_bwd=16,
        )
        self.assertTrue(verify_flop_invariants(flops_dict))
        self.assertGreater(flops_dict["monitoring_flops"], 0.0)
        self.assertLess(flops_dict["monitoring_flops"], flops_dict["total_flops"])


if __name__ == "__main__":
    unittest.main()
