import json
import tempfile
import unittest
from pathlib import Path

from scripts.generate_pareto_artifacts import load_results, generate_report, paired_tests


class ResultIntegrityTests(unittest.TestCase):
    def test_failed_and_nonfinite_results_are_excluded_but_zero_is_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            for seed, status, accuracy in [(42, 'COMPLETED', 0.0),
                                           (43, 'FAILED', 90.0),
                                           (44, 'COMPLETED', float('nan'))]:
                Path(directory, f'{seed}.json').write_text(json.dumps({
                    'method': 'er', 'seed': seed, 'status': status,
                    'final_acc': accuracy, 'elapsed': 1.0}))
            results = load_results([directory])
            self.assertEqual(list(results['er']), [42])
            self.assertEqual(results['er'][42]['accuracy'], 0.0)

    def test_conflicting_duplicates_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, accuracy in [('a', 1.0), ('b', 2.0)]:
                Path(directory, name + '.json').write_text(json.dumps({
                    'method': 'er', 'seed': 42, 'status': 'COMPLETED',
                    'final_acc': accuracy}))
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                load_results([directory])

    def test_empty_input_cannot_generate_results(self):
        with self.assertRaisesRegex(ValueError, 'No valid'):
            generate_report({})

    def test_identical_duplicates_are_counted_once(self):
        with tempfile.TemporaryDirectory() as directory:
            data = {'method': 'er', 'seed': 42, 'status': 'COMPLETED',
                    'final_accuracy': 12.5}
            for name in ['a', 'b']:
                Path(directory, name + '.json').write_text(json.dumps(data))
            self.assertEqual(len(load_results([directory])['er']), 1)

    def test_pairing_uses_only_common_seeds_and_holm_is_conservative(self):
        records = lambda values: {s: {'accuracy': x} for s, x in values.items()}
        results = {'er': records({42: 10, 43: 11, 44: 12}),
                   'derpp': records({42: 9, 43: 8}),
                   'two_stage_pud': records({42: 12, 43: 15})}
        tests = paired_tests(results, [42, 43, 44])
        self.assertEqual(len(tests), 2)
        for test in tests:
            self.assertEqual(test['seeds'], [42, 43])
            self.assertGreaterEqual(test['p_holm_four_contrasts'], test['p_unadjusted'])
            self.assertLessEqual(test['p_holm_four_contrasts'], 1.0)


if __name__ == '__main__':
    unittest.main()
