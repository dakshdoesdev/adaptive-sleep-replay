# Phase 12 preregistration: end-to-end effect of fixed replay placement

**Question:** After stronger class-balanced training, do static early and late
replay differ when wake sequence, replay examples and updates, and learning-rate
clocks match? Phase 10C/10D fork results on reference trajectories do not answer
this end-to-end question. This is a timing study, not a learned trigger, a new
accuracy comparison to prior papers, or a test of biological sleep.

## Locked paired design

- Data: five Split-CIFAR-10 two-class tasks, no task ID at inference. Use the same
  Phase 10 development split, canonical training data only. Primary outcome is
  final development class-incremental accuracy using global argmax over 10 logits.
  Final old and last-task accuracy, forgetting, per-task trajectory, and the
  task-masked result are secondary diagnostics. Do not touch the official test.
- Training: Phase 10B's unmasked class-balanced mixed wake/replay loss,
  CIFAR ResNet-18, six epochs per task, 128 current examples per step, full
  windows only, class-balanced 500-image reservoir of unique examples, same
  random crop and horizontal flip, SGD with momentum 0.9, Nesterov, weight
  decay (5\times10^{-4}), nominal LR .08, and the same LR curve anchors for
  both arms. No loss-dependent probes or triggers.
- Window width (W=4), aligned to each epoch. **Early** replays at zero-based
  offset **0**, **late** replays at **3**, starting in task 1 (task 0 has no
  older classes). One *mixed update* contains 128 replay examples in each
  eligible window (32 replay examples per wake step in total). The raw replay
  payload is precommitted at window start using task + window ID and is exactly
  the same in both arms. Replay augmentation also uses an independent seed
  per window; it does not consume wake augmentation RNG. Wake shuffling,
  wake augmentation, initial model, exposure count, optimizer call count,
  replay slots' total counts and memory stay matched. There is no extra
  replay-only optimizer update.
- Set LR for **each** wake in a window to its lower-midpoint schedule value
  (offset `floor((W-1)/2)=1`). Unlike the original per-step Phase 10
  schedule, this deliberate change prevents replay from being multiplied by
  different LR merely because it moves. Wake and replay LR streams are
  recorded and compared. Mixed-update ordering, wake minibatch paired with
  replay, momentum history and BatchNorm effects remain pathways of the
  treatment, not extra factors separately identified here. In a later separate
  ablation, use explicitly separate replay-only forwards before testing
  persistent BN running-buffer restoration without changing batch-statistic
  gradients. Restoring the entire buffer after a Phase 12 mixed update would
  also erase its wake-side buffer write, so it does not isolate replay BN.
  Do not change BN in these arms.
- At the preregistered full setting each arm has 2,160 wake/optimizer steps,
  276,480 wake examples, 432 replay events and 55,296 replay examples,
  with 500 final memory items and zero probe calls. Reject a pair if any
  budget/hash check fails or AMP skipped a step; if AMP overflows, rerun both
  from scratch without AMP and report the rerun. Runtime includes audit overhead
  and must not be used as an isolated compute-efficiency claim.

## Analysis plan

One seed is a pipeline/development sanity check only. Use several fresh whole
seeds under the locked config before claiming a stable direction. Commit
the precise confirmatory seeds before scheduling them (do not choose after
looking at outcomes). Alternate arm execution order deterministically by
seed parity; it is not a policy factor. Report one paired early-minus-late
difference per seed in points, all null/negative seeds, the paired mean, and a
seed-level uncertainty interval only when the run count supports it. Do not
treat windows, checkpoints, tasks, or image rows as independent replications.
If fixed timing does not produce a useful consistent effect, do not build a
more complicated threshold on the same development labels.

## Mechanics and execution

```bash
python3 -m unittest experiments.test_phase12_fixed_placement
python3 -m experiments.phase12_fixed_placement --data-dir data --device cuda \
  --seed 42 --tasks 5 --epochs 6 --batch-size 128 --window 4 \
  --replay-per-wake 32 --buffer-size 500 --lr .08 --warmup 32 \
  --out artifacts/phase_12_dev_seed42
```

A CPU fixture checks actual byte hashes of augmented replay/wake tensors,
step counts, nonidentical placement and final states using a small BN model.
Full runs verify raw replay membership, wake order and augmentation RNG
state, model initialization and LR streams. Use `--verify-transformed-batches`
to additionally hash every actual augmented tensor (it adds CPU transfers
on CUDA; do not use it for time comparisons). Summary artifacts are written
atomically per completed arm. No full result at implementation time.

## Locked overnight development cohort

Two fresh development seeds **52 and 53**, run sequentially after Phase 11
finishes and a separate tiny real CUDA smoke passes. Use the full default
six-epoch, 500-memory setup above with offsets 0 and 3 and with
`--verify-transformed-batches` off for the full run; the CUDA smoke checks
actual transformed hashes. Never choose or substitute a seed based on
its result. Primary effect per seed is final global Class-IL early minus
late in percentage points. A useful feasibility signal requires the same
nonzero effect direction on both seeds and absolute seed-mean difference
of at least 1 percentage point. This is not a statistical test, and a
failure does not establish equivalence. Do not add a learned trigger or
run an official test. Record any abort, mismatch, skipped update or rerun.
