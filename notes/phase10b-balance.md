# Phase 10B: separating cross-task logit calibration from feature learning

The Phase 10 masked objective was not a published ER-ACE reproduction.
It achieved 0% global accuracy on the just-learned classes at every
transition despite reasonable aggregate accuracy in earlier tasks. Phase 10B
reruns precisely the same development seed, ResNet-18, repeated stream
batches, online 500-example reservoir and fixed wake/replay augmentations.
It changes the objective in explicit steps and reports both the genuine
task-agnostic Class-IL metric and an oracle stress diagnostic.

- **Legacy masked:** original Phase 10 continuous control, for reproduction.
- **Unmasked equal exposure:** remove only the past-class mask on current
  examples. Keep the same replay exposure weight (B_r/B_c), count and
  continuous schedule. The name refers to matched counts across treatments,
  not equal class weights.
- **Class-balanced continuous:** use unmasked CE on both groups. On
  zero-indexed task (t), classes seen so far share total loss weight
  equally in expectation: (L=(CE_{current}+t\,CE_{old})/(t+1)).
  Present classes come from the wake stream and old memory draws are
  class-balanced. For task 0, there is no replay.
- **Class-balanced timing:** periodic, random, or past-only old-loss trigger.
  Preserve the same old batch, augmentation and total replay count over a
  window. A replay event carries the whole window's old loss mass; grouping
  and gradient variance differ from continuous replay. All timing
  comparisons may sham-match old-memory probe counts. This is not a
  wall-time or exact FLOP claim.
- **Oracle diagnostic:** the same logits restricted to the example's two
  true task classes. This uses task identity and is strictly a diagnostic
  for separating within-task learning from global competition. It is never
  included in the main Class-IL result. Labels are checked against the task
  slice before scoring. The summary also records global predicted-label
  histograms for each actual task.

## Reproduction

```bash
python3 -m unittest experiments.test_phase10_training experiments.test_phase10_balance
python3 -m experiments.phase10_balance --data-dir /path/to/cifar10-cache \
  --out artifacts/phase_10b_dev42_two_epoch_m500 --epochs 2 \
  --batch-size 128 --replay-per-wake 32 --buffer-size 500 \
  --methods legacy_masked unmasked_equal_exposure class_balanced balanced_periodic --match-probe
python3 scripts/build_phase10b_kaggle.py
```

The Kaggle template mounts a canonical CIFAR-10 source, verifies embedded
source bytes, requires real CUDA and runs a short smoke before its configured
development matrix. No official CIFAR-10 test images are loaded or evaluated.
The local CUDA smoke exercised all six variants. These experiments do not
select a high-performing scheduler or establish superiority until a
stronger recipe is independently validated.

## Local GPU result: did the global classifier recover?

The five-task, full-development-split run completed on an RTX 3050,
seed 42. All four arms had 92,160 wake examples, 18,432 replay examples,
and 500 retained images, with no skipped AMP updates. The legacy
continuous rerun reproduced all Phase 10 class-IL checkpoints exactly.

| Recipe | Global Class-IL | Old tasks | Latest task | Oracle latest (diagnostic only) |
|---|---:|---:|---:|---:|
| Legacy masked continuous | 18.92% | 23.65% | 0.00% | 85.00% |
| Unmasked, same exposure weights | 13.56% | 1.05% | 63.60% | 64.00% |
| Class-balanced continuous | **35.96%** | 33.95% | 44.00% | 78.00% |
| Class-balanced periodic | 26.88% | 29.45% | 16.60% | 68.80% |

Legacy makes zero global predictions for either true latest-task class
on all 500 latest-task holdout examples, although its two-way head
discriminates them well under the oracle. Removing the mask alone swings
the error toward old classes instead. Class-balanced continuous improved
global accuracy 17.04 percentage points on the same exposure, but clustering
the same replay into windows remained worse at this horizon. A one-seed
development improvement is not an adaptive timing win. No method is
close to the 80–90% Class-IL target, and the 85% oracle score does not
count toward it.

The next calibration should extend the training horizon under the
500-image cap, verify whether continuous balanced replay improves on a
second seed, and keep the joint reference separate. Any proposal to deploy
timing adaptation must beat the fixed-schedule controls under the same
strong recipe and budget. Measure grouping independently of old-loss
trigger quality; the periodic arm changes grouping and replay-gradient
variance, not solely timing relative to continuous replay.
