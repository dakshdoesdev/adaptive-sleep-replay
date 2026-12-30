import contextlib
import io
import unittest

from . import phase16_replication as rep


class Staging(unittest.TestCase):
    def test_selector(self):
        cmd = ['--data-dir', 'unused', '--out', 'unused']
        self.assertEqual(rep.ARMS, ('er6', 'er12'))
        for s in (74, 75, 76, 77):
            opt = rep.options(cmd+['--seed', str(s)])
            self.assertEqual(vars(rep.settings(opt.seed)), dict(vars(rep.base.config(False)), seed=s))
        self.assertEqual(vars(rep.settings(974)), dict(vars(rep.base.config(True)), seed=974))
        for flags in ([], ['--seed','73'], ['--seed','78'], ['--seed','74','--smoke']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rep.options(cmd+flags)

    def test_gate(self):
        rows = [dict(seed=s, global_pct=2, old_pct=2, newest_pct=2, masked_pct=0,
                     cross_task_errors=0, pairs=[2]*5) for s in rep.SEEDS]
        self.assertTrue(rep.gate(rows)['advance'])
        for n in (1, 2, 3):
            self.assertFalse(rep.gate(rows[:n])['advance'])
        for bad in (rows[::-1], rows+rows[:1], rows[:2]*2):
            with self.assertRaises(ValueError):
                rep.gate(bad)
        for key, value in [('newest_pct', -3.1), ('global_pct', 1), ('old_pct', -6)]:
            self.assertFalse(rep.gate([dict(rows[0], **{key: value})]+rows[1:])['advance'])
        for j in (0, 1):
            rows[0]['pairs'][j] = -15
            self.assertFalse(rep.gate(rows)['advance'])
            rows[0]['pairs'][j] = 2
