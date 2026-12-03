# Phase 14: What should replay preserve?

**Development protocol frozen before any real Phase 14 training.** The
paper question is whether we can retain old-class discrimination without
locking the classifier's previous old-versus-new preference, at a fixed
image and training budget. This is a test of what the replay target stores
and penalizes, not another replay-timing threshold.

## Why this, and what prior work already does

Phase 12 early replay pushed new images toward old predicted classes at
all eight post-initial checkpoints of two development trajectories. That
motivates testing an auxiliary loss that doesn't directly constrain a
common shift of previously seen scores. It does not establish causation.
[DER++](https://arxiv.org/html/2004.07211) archives raw predictions,
[X-DER](https://arxiv.org/abs/2201.00766) refreshes old stored logits and
addresses future-class outputs, and [SS-IL](https://arxiv.org/abs/2003.13947)
uses within-task distillation and separated softmax. [Weight Alignment](https://openaccess.thecvf.com/content_CVPR_2020/html/Zhao_Maintaining_Discrimination_and_Fairness_in_Class_Incremental_Learning_CVPR_2020_paper.html)
already makes the discrimination-versus-cross-task-fairness distinction.
None of the general ideas is claimed as new. What we test is the isolated
effect of removing the stored group's mean under otherwise identical replay.

For an example, let e be the difference between current and archived logits
on the classes seen at archival time. Then mean(e²) = mean((e−mean(e))²)
+ mean(e)². Centering removes the last term; it does not constrain logits
of classes not yet seen at archival time. The auxiliary gradient sums to
zero across the retained group on each example, but shared network parameter
updates and the unchanged CE can still move its group score. There is no
promise that centering improves generalization.

## Four-arm development test

Use seeds 62, 63, 64, 65. Freeze five two-class tasks, canonical training-only
development split, scratch CIFAR ResNet-18, six epochs per task, incoming
batch 128, replay batch 32 on eligible steps, four-step draw windows, 500
unique retained images, same augmentation, SGD/Nesterov and LR schedule as
the continuous balanced reference. Cycle arm execution order by seed. Every arm
makes one training forward and one optimizer update per wake step. Expected
per arm: 276,480 fresh and 55,296 forwarded replay examples, 2,160 training
forwards/optimizer updates, no monitoring, no AMP skips. The historical
runner transforms a 128-item replay window and then slices it on each
eligible step, so count that preprocessing separately, not as 128
forwarded inputs.

All arms use identical class-balanced label CE. Replay uses the same examples
and label weights; the only loss change is an extra 0.2 times:

1. **Balanced:** no distillation.
2. **Full:** MSE on all 10 logits in the same replay forward, a DER++-inspired
   control, not canonical DER++ (no second independent replay batch here).
3. **Seen:** MSE only on logits of the classes known at archival time.
4. **Centered:** same seen scores, subtracting the per-example mean before
   comparing. The seen control separates centering from masking unseen logits.

Archive detached pre-update logits from the existing augmented wake forward
when a unique example is admitted to the class-balanced reservoir. Do not
refresh them. Physical cost includes the stored 10 FP32 scores per image
(20 KB for 500 images), IDs, width metadata, and tensor/container overhead.
The balanced arm carries sham score storage for matching; report a normal
balanced deployment without it separately. The model architecture and
test-time cost are unchanged. This test matches exposure and update counts,
not necessarily wall time or every FLOP. Reject a seed if any arm skips an
AMP step; an FP32 retry must rerun all arms of that seed from the beginning.

## Frozen decision

Primary development comparison: centered vs. seen in final global ten-way
accuracy; seed is the unit. Advance only if mean paired gain is at least
+2 percentage points, positive in at least three of four seeds, and mean
older-class accuracy drops by no more than 1 point. Additionally require
centered to average higher final accuracy than both balanced and full.
Report every arm and seed, the newest/older accuracies and forgetting, and
any failed or excluded run. No advance if fewer than four valid seeds.
This is a screen, not a significance claim. Do not tune on these outcomes
to rescue a negative result.

A paper-level win requires an independently frozen confirmation with more
fresh seeds, a second dataset, published baselines including canonical
DER++ or a clearly labeled budget-matched adaptation, and explicit update,
byte, forward, and inference accounting. Only claim accuracy superiority
over a named comparator on genuinely matched data and budgets if the paired
uncertainty interval excludes zero. Otherwise claim a resource advantage
only if it meets a separately preregistered accuracy non-inferiority margin
and measured lower cost. Keep the official test untouched until final
evaluation choices are frozen.

[Published comparison](split-cifar10-published-benchmarks.md): the 79.51%
S6MOD headline uses 1,000 images, and 75.03% at 500 builds on a collaborative
setup. [Smart Replay](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Smart_Replay_Adaptive_Scheduling_of_Memory_Rehearsal_for_Computational_Resource-Aware_CVPR_2026_paper.pdf)
changes replay ratio with a different compute budget and datasets; it is
not a same-setting CIFAR-10 score. Neither is a target we can claim to
beat by comparing raw numbers from our development split.

## Execution

```bash
python -m unittest experiments.test_phase14_distillation
python -m experiments.phase14_distillation --smoke --data-dir data --out artifacts/phase14_smoke
for seed in 62 63 64 65; do
  python -m experiments.phase14_distillation --seed "$seed" --data-dir data --out "artifacts/phase14_seed_${seed}" || break
done
```

Run real CUDA smoke before the development matrix. Run one GPU experiment
at a time; Phase 13A and this matrix must not contend. The new runner has
passed synthetic CPU objective, replay-alignment, and four-arm checks.
No real CIFAR result or paper-level claim yet.
