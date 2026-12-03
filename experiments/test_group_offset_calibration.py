import unittest

from .group_offset_calibration import assess, compare, fit_offset


def biased(prefix, old_bias):
    rows = []
    for y in range(10):
        logits = [-3. + (old_bias if k < 8 else 0) for k in range(10)]
        logits[y] += 2.
        rows.append((f"{prefix}-{y}", y, logits))
    return rows


class GroupOffsetTest(unittest.TestCase):
    def test_recovers_simple_old_group_bias_on_separate_examples(self):
        report = compare(biased("cal", 3.), biased("dev", 3.))
        self.assertGreater(report["new_logit_offset"], 1.)
        self.assertEqual(report["raw"]["class_il"], .8)
        self.assertEqual(report["corrected"]["class_il"], 1.)
        self.assertEqual(report["corrected"]["old"], report["raw"]["old"])

    def test_fixes_bias_in_opposite_direction_without_class_ids_at_prediction(self):
        report = compare(biased("cal", -3.), biased("dev", -3.))
        self.assertLess(report["new_logit_offset"], -1.)
        self.assertEqual(report["corrected"]["class_il"], 1.)

    def test_fit_ignores_development_fold(self):
        correct = biased("dev", 3.)
        changed = biased("dev", -3.)
        self.assertEqual(compare(biased("cal", 3.), correct)["new_logit_offset"],
                         compare(biased("cal", 3.), changed)["new_logit_offset"])

    def test_rejects_overlap_nonfinite_incomplete_and_duplicates(self):
        rows = biased("cal", 3.)
        with self.assertRaisesRegex(ValueError, "overlap"):
            compare(rows, rows)
        with self.assertRaisesRegex(ValueError, "every class"):
            fit_offset(rows[:-1])
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_offset(rows[:-1] + [("bad", 9, [float("nan")]*10)])
        with self.assertRaisesRegex(ValueError, "unique"):
            fit_offset(rows + rows[:1])

    def test_common_shift_does_not_change_within_group_winners(self):
        rows = biased("dev", 3.)
        self.assertEqual(assess(rows, -10)["old"], 1.)
        self.assertEqual(assess(rows, 10)["new"], 1.)
