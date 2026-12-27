from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from .phase13_momentum import METRICS, SEEDS, decision, main
from .test_phase12_fixed_placement import tiny_model


def synthetic(_):
    g = torch.Generator().manual_seed(10)
    return (torch.randint(255, (800, 3, 32, 32), dtype=torch.uint8, generator=g),
            torch.arange(10).repeat_interleave(80),
            [80*c+j for c in range(10) for j in range(12, 80)],
            [[80*c+j for j in range(12)] for c in range(10)])


class MomentumDiagnosticTest(unittest.TestCase):
    def test_staged_cli(self):
        import json
        from . import phase13_momentum as runner
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                torch.cuda, 'is_available', return_value=True), patch.object(
                torch.cuda, 'get_device_name', return_value='mock'), patch.object(
                runner.p12, 'partitions', side_effect=synthetic), patch.object(
                runner.p12, 'make_schedules', return_value=([], None)), patch.object(
                runner.p12, 'fit', return_value={}), patch.object(
                runner, 'validate_counts'), patch.object(
                runner, 'matching', return_value={}), patch.object(
                runner, 'effects', return_value={
                    'early_minus_late_pp': {'reference': {METRICS[0]: -4}},
                    'interaction_pp': {METRICS[0]: 4}}):
            def run(name, *flags):
                path = Path(tmp) / name
                result = main(['--data-dir', 'unused', '--out', str(path), *flags])
                return result, json.loads((path / 'summary.json').read_text())

            full, summary = run('full')
            self.assertEqual(summary['seeds'], [54, 55, 56, 57])
            self.assertTrue(summary['decision']['prioritize_replication'])
            for i, seed in enumerate(SEEDS):
                [one], partial = run(str(seed), '--seed', str(seed))
                self.assertTrue(one.pop('partial_study'))
                self.assertEqual(one, full[i])
                self.assertEqual(one['order'], runner.LABELS[i:] + runner.LABELS[:i])
                self.assertTrue(partial['partial_study'])
                self.assertFalse(partial['complete'])
                self.assertFalse(partial['decision']['prioritize_replication'])

    def test_four_arm_smoke(self):
        with tempfile.TemporaryDirectory() as t, patch(
                'experiments.phase12_fixed_placement.partitions', side_effect=synthetic), patch(
                'experiments.phase12_fixed_placement.build_model', side_effect=tiny_model):
            [r] = main(['--device', 'cpu', '--smoke', '--data-dir', 'unused',
                        '--out', str(Path(t) / 'out')])
            self.assertTrue(r['complete'])
            self.assertTrue(r['smoke_only'])
            self.assertFalse(r['official_test_loaded'])
            self.assertEqual(len(r['arms']), 4)
            self.assertEqual(len(r['matching']), 6)
            self.assertTrue(all(all(v.values()) for v in r['matching'].values()))
            self.assertNotEqual(r['arms']['reference_early']['final_state_sha256'],
                                r['arms']['plain_early']['final_state_sha256'])

    def test_decision_requires_reference_and_all_seeds(self):
        k = METRICS[0]

        def reports(ref, interaction):
            return [{'config': {'seed': s}, 'effects': {
                'early_minus_late_pp': {'reference': {k: v}},
                'interaction_pp': {k: i}}} for s, v, i in zip(SEEDS, ref, interaction)]

        yes = reports([-2] * 4, [2] * 4)
        self.assertTrue(decision(yes)['prioritize_replication'])
        self.assertFalse(decision(yes[:3])['prioritize_replication'])
        self.assertFalse(decision(reports([-1] * 4, [3] * 4))['prioritize_replication'])
        self.assertFalse(decision(reports([-3] * 4, [5, 5, 0, 0]))['prioritize_replication'])


if __name__ == '__main__':
    unittest.main()
