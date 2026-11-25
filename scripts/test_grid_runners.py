"""CPU-only regression checks for completion and resume integrity."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import run_phase8_grid as shard, run_remote_grid as remote
else:
    import run_phase8_grid as shard
    import run_remote_grid as remote


FINAL = "Accuracy for 5 task(s): \t [Class-IL]: 61.4 % \t [Task-IL]: 90.0 %\n"


class GridRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.old_cwd)

    def test_failed_master_result_is_retried(self):
        Path("master.json").write_text(json.dumps({"er": {"42": {
            "method": "er", "seed": 42, "status": "FAILED"}}}))
        argv = ["runner", "--methods", "er", "--seeds", "42", "--output_json", "master.json"]
        proc = subprocess.CompletedProcess([], 0, "", FINAL)
        with patch("sys.argv", argv), patch.object(remote.subprocess, "run", return_value=proc) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(remote.main(), 0)
        run.assert_called_once()
        result = json.loads(Path("master.json").read_text())["er"]["42"]
        self.assertEqual(result["final_accuracy"], 61.4)

    def test_final_task_required(self):
        Path("log").write_text("Accuracy for 4 task(s): [Class-IL]: 98.0 %\n")
        self.assertEqual(shard.extract_metrics("log"), (None, None))

    def test_cache_requires_success_numeric_accuracy_and_matching_identity(self):
        identity = {"command": ["--n_epochs", "50"], "source_sha256": "abc"}
        data = {"method": "er", "seed": 42, "status": "COMPLETED", "final_accuracy": 0.0,
                "run_identity": identity}
        self.assertTrue(remote.valid_result(data, "er", 42, identity))
        for change in ({"status": "FAILED"}, {"final_accuracy": None}, {"final_accuracy": float("nan")},
                       {"final_accuracy": True}, {"seed": 43}, {"run_identity": {}},
                       {"run_identity": {**identity, "command": ["--n_epochs", "10"]}}):
            self.assertFalse(remote.valid_result({**data, **change}, "er", 42, identity))

    def test_source_change_invalidates_identity(self):
        source = Path("vendor/mammoth/models/model.py")
        source.parent.mkdir(parents=True)
        source.write_text("first\n")
        before = remote.source_fingerprint(Path.cwd())
        source.write_text("second\n")
        self.assertNotEqual(before, remote.source_fingerprint(Path.cwd()))

    def test_parser_ignores_intermediate_future_and_epoch_evaluation(self):
        text = FINAL + "Accuracy (epoch 3) for 5 task(s): [Class-IL]: 99.0 %\n" + "Future " + FINAL
        self.assertEqual(remote.final_accuracy(text), 61.4)
        self.assertIsNone(remote.final_accuracy(FINAL.replace("61.4", "nan")))
        self.assertIsNone(remote.final_accuracy(FINAL.replace("61.4", "101")))

    def test_child_failure_and_missing_final_metric_fail_grid(self):
        for proc in (subprocess.CompletedProcess([], 1, "", "boom"),
                     subprocess.CompletedProcess([], 0, "", "Accuracy for 4 task(s): [Class-IL]: 80 %")):
            with self.subTest(proc=proc), patch("sys.argv", ["runner", "--methods", "er", "--seeds", "42"]), patch.object(remote.subprocess, "run", return_value=proc), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(remote.main(), 1)
            result = json.loads(Path("artifacts/phase_08_checkpoints/er_seed42.json").read_text())
            self.assertEqual(result["status"], "FAILED")

    def test_ledger_alone_does_not_skip_run(self):
        Path("phase_08_results_bundle").mkdir()
        Path(shard.DONE_FILE).write_text('["er", 42]\n')
        self.assertEqual(shard.load_completed_ledger(), set())

    def test_matching_prior_metrics_are_copied_but_stale_metrics_are_rejected(self):
        prior = Path("prior/results/er_s42/metrics.json")
        prior.parent.mkdir(parents=True)
        identity = remote.run_identity(remote.build_command("er", 42), "abc")
        data = {"method": "er", "seed": 42, "status": "COMPLETED", "final_accuracy": 51.0,
                "run_identity": identity}
        prior.write_text(json.dumps(data))
        with patch.object(shard.glob, "glob", return_value=[str(prior)]):
            self.assertEqual(shard.load_completed_ledger([("er", 42)], "stale"), set())
            self.assertEqual(shard.load_completed_ledger([("er", 42)], "abc"), {("er", 42)})
        copied = Path(shard.RESULTS_DIR) / "er_s42/metrics.json"
        self.assertEqual(json.loads(copied.read_text()), data)

    def test_verified_checkpoint_is_reused_and_persisted_to_master(self):
        argv = ["runner", "--methods", "er", "--seeds", "42", "--output_json", "master.json"]
        identity = remote.run_identity(remote.build_command("er", 42), "abc")
        checkpoint = Path("artifacts/phase_08_checkpoints/er_seed42.json")
        checkpoint.parent.mkdir(parents=True)
        data = {"method": "er", "seed": 42, "status": "COMPLETED", "final_accuracy": 0.0,
                "run_identity": identity}
        checkpoint.write_text(json.dumps(data))
        with patch("sys.argv", argv), patch.object(remote, "source_fingerprint", return_value="abc"), patch.object(remote.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(remote.main(), 0)
        run.assert_not_called()
        self.assertEqual(json.loads(Path("master.json").read_text())["er"]["42"], data)

    def test_invalid_shard_fails(self):
        for shard_id, nshards in ((0, 0), (-1, 2), (2, 2)):
            with self.assertRaises(ValueError):
                shard.my_shard([("er", 42)], shard_id, nshards)

    def test_shard_records_child_failure_and_returns_nonzero(self):
        with patch("sys.argv", ["runner", "1", "0", "1"]), patch.object(shard, "__file__", str(Path.cwd() / "scripts/run_phase8_grid.py")), patch.object(shard, "METHODS", ["er"]), patch.object(shard, "SEEDS", [42]), patch.object(shard.subprocess, "call", return_value=1) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(shard.main(), 1)
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(json.loads(Path(shard.RESULTS_DIR, "er_s42/metrics.json").read_text())["status"], "FAILED")
        self.assertFalse(Path(shard.DONE_FILE).exists())

    def test_command_omits_buffer_for_sgd(self):
        self.assertNotIn("--buffer_size", remote.build_command("sgd", 42))
        self.assertIn("--buffer_size", remote.build_command("er", 42))


if __name__ == "__main__":
    unittest.main()
