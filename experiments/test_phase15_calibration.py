import unittest
import torch

from .phase15_calibration import ARMS, TrainingOnly, batches, config, endpoints, layout


class CalibrationTests(unittest.TestCase):
    def test_order_and_dose(self):
        wake, old = torch.arange(512), torch.arange(512, 640)
        def payload(ids):
            return ids.reshape(-1, 1, 1, 1), ids
        for name in ARMS:
            replay = name != 'joint'
            got = list(batches(name, payload(wake), payload(old) if replay else None))
            self.assertTrue(torch.equal(torch.cat([y[:n] for _, y, n in got]), wake))
            if replay:
                self.assertTrue(torch.equal(torch.cat([y[n:] for _, y, n in got]), old))
            self.assertEqual(len(got), 5 if name in ('mixed', 'dedicated') else 4)
        self.assertEqual([r for _, r in layout('mixed', True)], [26, 26, 26, 25, 25])
        self.assertEqual(layout('dedicated', True), [(128, 0)]*4+[(0, 128)])

    def test_budget(self):
        self.assertEqual(TrainingOnly.test_list, [])
        self.assertEqual((config(False).seed, config(True).seed), (72, 972))
        for name in ARMS:
            steps = sum(len(layout(name, name != 'joint' and t > 0))*108 for t in range(5))
            self.assertEqual(steps, 2592 if name in ('mixed', 'dedicated') else 2160)

    def test_flags_require_old_and_new(self):
        def row(old, new):
            return dict(tasks=[dict(by_task=[old]*4+[new], masked=[.9]*5, hist=[[50]*10]*5)])
        arms = {k: row(.4, .6) for k in ARMS}
        arms.update(er2000=row(.4, .8), dedicated=row(.5, .58))
        r = endpoints(arms)
        self.assertFalse(r['memory_flag'])
        self.assertFalse(r['grouping_flag'])
        self.assertTrue(r['schedule_first'])
        arms.update(er2000=row(.425, .6), dedicated=row(.42, .59))
        r = endpoints(arms)
        self.assertTrue(r['memory_flag'])
        self.assertTrue(r['grouping_flag'])

    def test_train_only_cli_manifest(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from types import SimpleNamespace
        import numpy as np
        from . import phase15_calibration as runner

        stub = SimpleNamespace(data=np.zeros((50000, 1, 1, 3), dtype=np.uint8),
                               targets=np.repeat(np.arange(10), 5000).tolist())
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                runner, 'TrainingOnly', return_value=stub) as load, patch.object(
                torch.cuda, 'is_available', return_value=True), patch.object(
                torch.cuda, 'get_device_name', return_value='mock'), patch.object(
                runner, 'run_arm', side_effect=StopIteration):
            out = Path(tmp)/'dev'
            with self.assertRaises(StopIteration):
                runner.main(['--data-dir', 'dummy', '--out', str(out)])
            load.assert_called_once_with('dummy', train=True, download=False)
            self.assertTrue((out/'manifest.json').is_file())
