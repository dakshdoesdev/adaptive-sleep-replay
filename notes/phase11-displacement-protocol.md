# Phase 11: does applied update distance improve replay-timing prediction?

**Frozen before running the four development trajectories.** The Phase 10D
component split did not beat the clocks and simple loss controls. This test
changes the measured predictor, not the dose, outcome or replay policy.

On each wake update record the *applied* change in the final classifier
parameters h, not learning-rate times an assumed gradient. Compare:

1. Clock: task fraction, task index, wake steps since actual last replay,
   and a no-prior-replay flag.
2. Clock + two displacement features:
   - Net wake-to-anchor distance:
     ||h_after_wake - h_after_last_replay|| / max(||h_after_last_replay||, 1e-12).
     Before any replay use stream initialization and flag it.
   - Wake-only within-task path:
     Σ_i ||h_after_wake,i - h_before_wake,i|| / max(||h_at_task_start||, 1e-12).
     Reset on task boundary and exclude replay increments.

Both feature sets are measured before any same-slot master replay. The
path term is related to [FOREVER](https://aclanthology.org/2026.acl-long.1144/).
FOREVER uses model time to schedule replay; here the use of head displacement
as a predictor of **equal-dose timing utility** is the question, not a
novelty claim. No CE feature-probe pass is required for these two features,
but snapshot, reduction, synchronization and storage are not free. Log them.

## Fixed experimental design

- Development seeds 48–51; Split-CIFAR-10 train-only reserved outcome
  partition, no official test; from-scratch ResNet-18, plain SGD LR .03.
- Five two-class tasks, 64 wake updates/task, batch 64; candidate grid every
  four, first grid slot excluded; six preselected forks per noninitial task,
  24 per seed; periodic reference, quota 12, 500 replay items, replay batch 32.
- Identical wake sequence and replay dose in the two branches. Delay 4,
  common horizon 8, λ=1; report endpoint old/current effects separately.
- Fit standardized ridge with penalty 1 on two seeds; cyclic next seed for
  calibration, one untouched whole seed per fold. AP and MAE are descriptive.
- **Primary feasibility gate**: mean within-seed Spearman improvement ≥.05,
  improvement on ≥3 of 4 held-out seeds, and mean displacement-model
  Spearman >0. This is a practical screen, not a significance claim.
- At α=.10, one calibration seed forces abstention. Do not deploy a policy,
  retune this screen, or claim class-IL/compute improvement from a pass.
  A failure ends this simple displacement line under this protocol; next
  isolate fixed-early versus fixed-delay policy differences on a stronger
  backbone, before adding more features.
