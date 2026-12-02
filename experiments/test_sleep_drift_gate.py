import json
from pathlib import Path
import tempfile
import unittest

from experiments.sleep_drift_features import distinct_holdouts, eligible_choices, feature_values, main
from experiments.sleep_risk_gate import conformal_offset, evaluate


def trajectory(seed):
    return [{"seed": seed, "features": {"progress": n / 10, "task_stage": 1, "wake_since_replay": 2,
                                        "no_replay_yet_global": 0, "old_total_ce": 2.0,
                                        "old_total_drift": 0.0, "within_old_drift": x,
                                        "old_group_competition_drift": -x},
             "effect": {"endpoint": {"net": x}}}
            for n, x in enumerate((-2., -1., 1., 2.))]


class SleepDriftGateTest(unittest.TestCase):
    def test_past_only_delta_and_eligibility(self):
        s = feature_values((4, 1., 2.), (1.5, 1.), 8, 17, 2, 45, 41)
        self.assertEqual(s["old_total_ce"], 2.5)
        self.assertEqual(s["within_old_drift"], .5)
        self.assertEqual(s["old_group_competition_drift"], -1.)
        self.assertEqual(s["old_total_drift"], -.5)
        self.assertEqual(s["probe_lag"], 4)
        self.assertEqual(s["wake_since_replay"], 4)
        with self.assertRaises(ValueError):
            feature_values((8, 1., 2.), (1.5, 1.), 8, 17, 2, 45, 41)
        self.assertEqual(eligible_choices([0, 2, 4, 6, 8, 10], 4, 10, 2, 42, 1), [2, 4])

    def test_probe_indices_disjoint_from_outcomes(self):
        self.assertEqual(distinct_holdouts([[0, 1, 2], [3, 4, 5]], 2, 1, 2),
                         ((0, 3), (1, 2, 4, 5)))
        with self.assertRaises(ValueError):
            distinct_holdouts([[0, 0, 2], [3, 4, 5]], 2, 1, 2)

    def test_conservative_seed_gate_and_no_leakage(self):
        self.assertIsNone(conformal_offset([1.] * 8, .1))
        self.assertEqual(conformal_offset(list(range(9)), .1), 8.)
        self.assertEqual(conformal_offset([-1.] * 9, .1), 0.)
        fit, test = {1: trajectory(1), 2: trajectory(2)}, {15: trajectory(15)}
        with self.assertRaises(ValueError):
            evaluate(fit, {2: trajectory(2)}, test)
        small = evaluate(fit, {3: trajectory(3)}, test)
        self.assertTrue(all(m["by_test_seed"][15]["early"] == 0 for m in small["models"].values()))
        result = evaluate(fit, {s: trajectory(s) for s in range(3, 12)}, test)
        branch = result["models"]["decomposed_drift"]["by_test_seed"][15]
        self.assertEqual(branch["early"], 2)
        self.assertEqual(branch["early_realized_below_threshold"], 0)
        self.assertTrue(branch["all_covered_by_lower_bound"])
        self.assertGreater(branch["mean_realized_utility_vs_delay"], 0.)

    def test_synthetic_probe_audit_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "audit"
            summary = main(["--synthetic", "--arch", "mlp", "--device", "cpu", "--tasks", "2",
                            "--steps-per-task", "9", "--batch-size", "8", "--candidate-every", "1",
                            "--checkpoints", "2", "--horizon", "3", "--delay", "2", "--quota", "2",
                            "--buffer-size", "80", "--replay-size", "8", "--probe-n", "3",
                            "--outcome-n", "4", "--out", str(out)])
            self.assertEqual(summary["counts"], {"wake_updates": 18, "master_replay_updates": 2,
                                                 "probe_calls": 5, "probe_examples": 30, "pairs": 2})
            self.assertFalse(summary["official_test_loaded"])
            rows = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
            for row in rows:
                self.assertEqual(row["features"]["probe_lag"], 1)
                self.assertEqual(row["features"]["task_stage"], 1)
                # At task position 2 the earlier periodic replay ran at 1.
                if row["task_step"] == 2:
                    self.assertEqual(row["features"]["wake_since_replay"], 1)
                    self.assertEqual(row["features"]["no_replay_yet_global"], 0)
                self.assertAlmostEqual(row["features"]["old_total_drift"],
                                       row["features"]["within_old_drift"]
                                       + row["features"]["old_group_competition_drift"])
                a, b = row["effect"]["arms"].values()
                self.assertEqual(a["wake_steps"], b["wake_steps"])
                self.assertEqual(a["replay_examples"], b["replay_examples"])


if __name__ == "__main__":
    unittest.main()
