# What to try after Phase 12

## Evidence: placement changes which group wins

Recomputed from the reported ten-way prediction histograms at tasks 1–4,
zero-indexed, on each of the two original development seeds. All true-task
rows had 500 images. Show early minus late, in percentage points. An
increase in new→old means a larger fraction of new images was assigned any
old label; old→new uses the inverse numerator and the old images as denominator.

| Seed | Task | Δ new→old | Δ old→new |
|---:|---:|---:|---:|
| 52 | 1 | +21.80 | −65.80 |
| 52 | 2 | +14.20 | −25.90 |
| 52 | 3 | +1.80 | +1.93 |
| 52 | 4 | +21.40 | −18.05 |
| 53 | 1 | +2.60 | −18.40 |
| 53 | 2 | +2.20 | −3.40 |
| 53 | 3 | +6.20 | −9.07 |
| 53 | 4 | +10.40 | −11.90 |

All eight checkpoints moved new examples toward old predictions, while
seven moved old examples away from new predictions. This is a direction
check on **two trajectories**, not eight independent replications.
The histograms cannot establish whether a constant shift is sufficient or
recover per-example confidence. They do not distinguish optimizer effects,
normalization, or a training-loss cause.

## Ranked methods

1. **Frozen classifier group-offset diagnostic first.** Compare the same
   continuously trained class-balanced model with and without one common
   offset added to the two newest logits at its final checkpoint. It
   directly separates an adjustable group preference from changes to the
   representation. It changes neither the best training recipe nor replay
   timing. It is a final-only, known training-boundary diagnostic, not a
   deployable adaptive sleep scheduler. [BiC](https://openaccess.thecvf.com/content_CVPR_2019/html/Wu_Large_Scale_Incremental_Learning_CVPR_2019_paper.html)
   is prior art for learned correction; BiC uses an affine correction
   trained on a separate validation set. Here the scale is fixed and the
   fit uses existing replay memory.
2. **GSA as the first training-method benchmark.** Its distinct within-
   and cross-task terms target the boundary the audit implicates. Reproduce
   [the published method](https://openaccess.thecvf.com/content/CVPR2023/html/Guo_Dealing_With_Cross-Task_Class_Discrimination_in_Online_Continual_Learning_CVPR_2023_paper.html)
   before testing an ASR-specific variant, and include all auxiliary work
   in budget accounting. Phase 10D's failed gate used a related
   decomposition as a *predictor of when to replay*; it did not implement
   GSA as a training loss. If a simple offset fails, a training-time
   change becomes more informative. No novelty claim.
3. **DER++ as an external replay baseline.** [DER++](https://proceedings.neurips.cc/paper_files/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html)
   combines replay labels and stored earlier logits. Useful to benchmark
   retention, but not the cleanest first probe of group preference. Match
   training exposures where possible and separately disclose the replay
   logit bytes and any extra forwards.
4. **A targeted BN experiment, not a replacement for the above.**
   [Continual Normalization](https://arxiv.org/abs/2203.16102) motivates a
   normalization control, but the Phase 12 mixed forward means replacing
   or restoring BN wholesale changes both groups. Freeze a separate
   intervention with its own controls. Phase 13A momentum remains a separate
   mechanistic test. Do not start with another threshold or a joint
   timing/sample/strength sweep.

## Proposed first comparison (not a CIFAR result)

- Four new development seeds 58–61 in the existing six-epoch ResNet-18,
  five-task setup, with the same class-balanced continuous training and
  500-image buffer. One training job per seed, two evaluations of the same
  final weights. Fit the offset on final-buffer logits (all ten classes,
  50 retained images per class), in evaluation mode, without augmentation.
  This is a buffer-trained calibrator, not a held-out calibration fold;
  flag the potential in-sample bias. Never fit on the evaluation holdout.
- Export identical ten-way development logits once. The paired predictions
  use the same logits and every class remains eligible. Neither rule sees
  the example's task ID. Use the same base training attention to the
  official-test boundary: do not load or inspect the official test.
- Add a scalar δ only to logit indices 8 and 9 for every example. Choose δ
  by minimizing class-balanced cross-entropy plus 0.01δ² over [−4, 4].
  Report additional cost honestly: 500 final buffer-example forwards,
  per-image inference offset, one retained scalar, and zero extra
  backward passes or retained images. Both comparison outputs can share
  export; an ordinary uncalibrated deployment wouldn't need that forward.
- Primary endpoint is paired change in held-out global Class-IL. Report
  per-seed old/new accuracy, both cross-group errors, and learned offset.
  For a follow-up require average global gain at least +2 points, a gain
  in at least three of four seeds, and no more than 1 point average loss
  in old accuracy. Do not choose an offset or threshold using the
  development predictions. If the gate fails, retain uncalibrated
  continuous replay as the strongest measured development reference.
- The saved Phase 12 summaries contain counts, not logits. Real
  calibration still requires final weights plus fresh forward exports,
  or fresh training. The CPU scorer is implemented and checked on
  synthetic folds, not evaluated on CIFAR. The command below expects
  training-only buffer and development exports with canonical distinct
  IDs; the caller verifies dataset lineage and equal sample counts.

```bash
python -m unittest experiments.test_group_offset_calibration
python -m experiments.group_offset_calibration --cal buffer.jsonl --dev train-holdout.jsonl
```

Each row is JSON with `id`, integer `label`, and ten finite `logits`;
use the same canonical index in both files so overlap detection works.
