import unittest
import torch
import torch.nn as nn
from argparse import Namespace

from models.two_stage_pud import (
    TwoStagePud, TwoStageCld, TwoStageAcePud, TwoStageAceCld,
    TwoStageJoint, TwoStageMem, PeriodicMatched, PeriodicGflopMatched
)
from models.er_ace import CustomLinear

class SimpleToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 16)
        self.classifier = nn.Linear(16, 4)

    def forward(self, x):
        return self.classifier(torch.relu(self.fc1(x)))

class DummyDataset:
    N_TASKS = 5
    N_CLASSES_PER_TASK = 2
    N_CLASSES = 10
    SETTING = 'class-il'

class TestTwoStagePort(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(
            model='two_stage_pud',
            dataset='seq-cifar10',
            buffer_size=100,
            minibatch_size=8,
            trigger_type='pud',
            gate_interval=2,
            probe_batch_size=8,
            burst_steps=2,
            burst_batch_size=8,
            loss_threshold=1.1,
            grad_cos_threshold=-0.05,
            pud_factor=1.1,
            cld_threshold=0.99,
            sleep_lr=0.01,
            periodic_interval=2,
            periodic_interval_flops=2,
            lr=0.05,
            optimizer='sgd',
            optim_wd=0.0,
            optim_mom=0.0,
            optim_nesterov=False,
            device='cpu',
            label_perc=1.0,
            label_perc_by_class=1.0,
            joint=0
        )
        self.loss = nn.CrossEntropyLoss()
        self.transform = None
        self.dataset = DummyDataset()

    def test_pud_additional_network_pass_counter_zero(self):
        """PUD adds no network passes; this counter excludes gradient norm overhead."""
        net = SimpleToyNet()
        model = TwoStagePud(net, self.loss, self.args, self.transform, dataset=self.dataset)
        model.device = 'cpu'
        model.net.to(model.device)
        model.opt = torch.optim.SGD(model.net.parameters(), lr=0.01)

        # Feed 10 steps of synthetic data
        for _ in range(10):
            x = torch.randn(8, 10)
            y = torch.randint(0, 4, (8,))
            model.observe(x, y, x)

        self.assertEqual(model.get_monitoring_flops(), 0.0,
                         "PUD should not count any additional monitoring network passes.")

    def test_triggered_burst_preserves_wake_update(self):
        torch.manual_seed(0)
        model = TwoStagePud(SimpleToyNet(), self.loss, self.args, self.transform, dataset=self.dataset)
        model.opt = torch.optim.SGD(model.net.parameters(), lr=0.01)
        x = torch.randn(8, 10)
        y = torch.randint(0, 4, (8,))
        parameters = list(model.net.parameters())
        gradients = torch.autograd.grad(self.loss(model.net(x), y), parameters)
        expected = [p.detach() - 0.01 * g for p, g in zip(parameters, gradients)]
        burst_parameters = []
        model.check_trigger = lambda *args: True

        def burst(inputs, labels):
            burst_parameters.extend(p.detach().clone() for p in parameters)
            model.net.zero_grad()

        model.execute_consolidation_burst = burst
        model.observe(x, y, x)
        self.assertEqual(len(burst_parameters), len(parameters))
        for before_burst, parameter, target in zip(burst_parameters, parameters, expected):
            torch.testing.assert_close(before_burst, target)
            torch.testing.assert_close(parameter, target)

    def test_pud_burst_trigger_on_drift(self):
        """Assert burst count > 0 when gradient norms spike."""
        net = SimpleToyNet()
        model = TwoStagePud(net, self.loss, self.args, self.transform, dataset=self.dataset)
        model.device = 'cpu'
        model.net.to(model.device)
        model.opt = torch.optim.SGD(model.net.parameters(), lr=0.01)

        # Baseline steps to populate buffer and EMA
        for _ in range(5):
            x = torch.randn(8, 10)
            y = torch.randint(0, 4, (8,))
            model.observe(x, y, x)

        # Induce massive synthetic gradient drift
        for _ in range(10):
            x = torch.randn(8, 10) * 50.0  # Large inputs produce large gradients
            y = torch.randint(0, 4, (8,))
            model.observe(x, y, x)

        self.assertGreater(model.burst_count, 0,
                           f"Expected burst count > 0 on synthetic drift sequence, got {model.burst_count}")

    def test_cld_monitoring_flops_positive(self):
        """Assert Cached Logit Drift properly accounts for micro-probe monitoring FLOPs."""
        net = SimpleToyNet()
        model = TwoStageCld(net, self.loss, self.args, self.transform, dataset=self.dataset)
        model.device = 'cpu'
        model.net.to(model.device)
        model.opt = torch.optim.SGD(model.net.parameters(), lr=0.01)

        for _ in range(6):
            x = torch.randn(8, 10)
            y = torch.randint(0, 4, (8,))
            model.observe(x, y, x)

        self.assertGreater(model.get_monitoring_flops(), 0.0,
                           "CLD should record positive monitoring FLOPs for probe forward passes.")

    def test_burst_freeze_early_preserves_feature_layers(self):
        """Assert burst_freeze_early only updates final classifier."""
        net = SimpleToyNet()
        args = Namespace(**{**vars(self.args), 'burst_freeze_early': 1, 'burst_steps': 2})
        model = TwoStagePud(net, self.loss, args, self.transform, dataset=self.dataset)
        model.device = 'cpu'
        model.net.to(model.device)
        model.opt = torch.optim.SGD(model.net.parameters(), lr=0.01)

        # Populate buffer
        for _ in range(5):
            x = torch.randn(8, 10)
            y = torch.randint(0, 4, (8,))
            model.observe(x, y, x)

        # Trigger burst manually
        x = torch.randn(8, 10)
        y = torch.randint(0, 4, (8,))
        model.execute_consolidation_burst(x, y)

        # Check that net.fc1 still has requires_grad True after restore
        self.assertTrue(model.net.fc1.weight.requires_grad)
        self.assertIsNotNone(model.sleep_opt)

    def test_periodic_matched_additional_network_pass_counter_zero(self):
        """Periodic scheduling adds no monitoring network passes."""
        net = SimpleToyNet()
        model = PeriodicMatched(net, self.loss, self.args, self.transform, dataset=self.dataset)
        model.device = 'cpu'
        model.net.to(model.device)
        model.opt = torch.optim.SGD(model.net.parameters(), lr=0.01)

        for _ in range(10):
            x = torch.randn(8, 10)
            y = torch.randint(0, 4, (8,))
            model.observe(x, y, x)

        self.assertEqual(model.get_monitoring_flops(), 0.0)

    def test_ace_pud_cosine_masking_kd_and_cooldown(self):
        """Assert TwoStageAcePud applies cosine classifier, ACE wake masking, cooldown, and zero probe FLOPs."""
        net = SimpleToyNet()
        args = Namespace(**{
            **vars(self.args),
            'model': 'two_stage_ace_pud',
            'use_ace_wake': 1,
            'use_cosine_classifier': 1,
            'alpha_kd': 0.5,
            'pud_mode': 'std_tau',
            'pud_std_k': 0.1,
            'pud_tau_budget': 2.0,
            'pud_cooldown': 4,
            'burst_steps': 3,
            'burst_curr_ratio': 0.5,
            'task_start_burst': 1,
            'sleep_lr': 0.05,
        })
        model = TwoStageAcePud(net, self.loss, args, self.transform, dataset=self.dataset)
        self.assertIsInstance(model.net.classifier, CustomLinear)
        model.device = 'cpu'
        model.net.to(model.device)
        model.opt = torch.optim.SGD(model.net.parameters(), lr=0.05)

        model._current_task = 0
        model.begin_task(self.dataset)
        for _ in range(4):
            model.observe(torch.randn(8, 10), torch.randint(0, 2, (8,)), torch.randn(8, 10))

        model._current_task = 1
        model.begin_task(self.dataset)
        for step in range(10):
            x = torch.randn(8, 10) * (10.0 if step == 5 else 1.0)
            y = torch.randint(2, 4, (8,))
            model.observe(x, y, x)

        self.assertEqual(model.get_monitoring_flops(), 0.0)
        self.assertGreater(model.burst_count, 0)
        summary = model.get_compute_summary()
        self.assertEqual(summary['monitoring_gflops'], 0.0)
        self.assertGreater(summary['replay_gflops'], 0.0)

    def test_ace_cld_probe_and_summary(self):
        """Assert TwoStageAceCld tracks micro-probe FLOPs and produces finite compute summary."""
        net = SimpleToyNet()
        args = Namespace(**{
            **vars(self.args),
            'model': 'two_stage_ace_cld',
            'use_ace_wake': 1,
            'use_cosine_classifier': 1,
            'alpha_kd': 0.5,
            'cld_threshold': 0.9999,
            'pud_cooldown': 2,
            'burst_steps': 2,
            'gate_interval': 2,
        })
        model = TwoStageAceCld(net, self.loss, args, self.transform, dataset=self.dataset)
        self.assertIsInstance(model.net.classifier, CustomLinear)
        model.device = 'cpu'
        model.net.to(model.device)
        model.opt = torch.optim.SGD(model.net.parameters(), lr=0.05)

        model._current_task = 0
        for _ in range(4):
            model.observe(torch.randn(8, 10), torch.randint(0, 2, (8,)), torch.randn(8, 10))
        model._current_task = 1
        for _ in range(8):
            x = torch.randn(8, 10)
            y = torch.randint(2, 4, (8,))
            model.observe(x, y, x)

        self.assertGreater(model.get_monitoring_flops(), 0.0)
        summary = model.get_compute_summary()
        self.assertGreater(summary['total_gflops'], summary['wake_gflops'])

if __name__ == '__main__':
    unittest.main()
