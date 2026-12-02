# Phase 11: does measured head motion add timing information?

## Frozen screen

The split-drift predictor from Phase 10D did not beat simple clock features.
Phase 11 changes **only the side-channel feature family** while retaining
the identical matched-dose replay-now versus replay-after-four-wakes
endpoint, disjoint fixed train-derived heldout losses, task/update
configuration, candidate sampler, memory, and reference trajectory. There
is no extra feature forward, no fresh feature images, no gradient proxy,
and no change to the master or branches. Optimizer dynamics as a model-time
cue have antecedents, including FOREVER; head motion is not a novelty claim.

Both models use four clock features: normalized within-task position, task
index, actual wakes since the last global master replay, and a no-prior-
replay flag. The augmented model also includes:

1. After the current wake update and before any same-slot master replay,
   L2 distance from the head vector immediately after the last global replay,
   divided by that anchor's L2 norm (floor 1e-12). The head is its final
   affine layer, weights **and** bias. Until replay occurs the anchor is
   initialized head parameters, marked by the censoring flag.
2. Sum of actual per-wake L2 head displacements from the start of the
   current task through this update, divided by the task-start head norm
   with the same floor. Path length excludes replay motion; net anchor
   displacement resets only at actual master replay.

No heldout data enters feature computation, training, or replay memory.
The audited endpoint is signed old loss improvement minus current loss
cost (`λ=1`), using the same replay and future wakes in both branches.
Both receive one replay by the horizon `H=8`. Delayed slot `k=4`.
A partial runner result is not a scientific trajectory.

Four reserved **development** seeds 48–51, CUDA ResNet-18, five tasks
with 64 wake minibatches each, B64, initial grid slot excluded, grid stride
4, 6 score-blind forks per replay-eligible task, periodic reference quota
12 per task, 500 memory images, replay B32, 16 outcome examples per class,
plain SGD LR .03. There are 24 expected records per seed. No official
test images are loaded or assessed. No changes to Phase 10 data or
protocol after seeing the short-run outcomes.

Separate within each fold: hold out one entire test seed; use cyclic next
seed only for calibration and other two for ridge fitting (L2 1, scaling
fit-only). Primary advance gate: mean paired held-seed Spearman gain ≥.05,
gain positive on at least three of four seeds, and augmented mean Spearman
positive. Every fold must be defined; no dropping inconvenient seeds.
Report each fold and AP against signed positive net plus MAE descriptively.
This is a development screen, not statistical evidence of a deployable
scheduler. At risk α=.10 one calibration seed cannot produce a finite
offset, so a risk-gated policy **always delays** on all folds even if
ranking passes.

## Reproduce

```bash
python3 -m unittest experiments.test_sleep_displacement \
  experiments.test_sleep_drift_gate experiments.test_sleep_timing_effect

for seed in 48 49 50 51; do
  python3 -m experiments.sleep_displacement --data-dir /path/to/cifar10-cache \
    --device cuda --arch resnet18 --tasks 5 --steps-per-task 64 --batch-size 64 \
    --candidate-every 4 --checkpoints 6 --horizon 8 --delay 4 --quota 12 \
    --buffer-size 500 --replay-size 32 --outcome-n 16 --lr .03 \
    --utility-penalty 1 --seed "$seed" --out "artifacts/phase_11_screen/seed-$seed"
done
python3 -m experiments.sleep_displacement_gate \
  --records artifacts/phase_11_screen/seed-{48,49,50,51}/records.jsonl \
  --out artifacts/phase_11_screen/gate.json
```

CUDA mechanics smoke (two tasks ×16 wakes, 2 pairs, B8) ran on the laptop's
RTX 3050 with 32 recorded wake displacements and 4 post-replay anchor resets.
It records a 5,130-parameter head with zero extra image storage and no feature
forward. Timing separates measured host dispatch/synchronization blocks
(potentially including waits on earlier queued optimizer work) and CUDA event
spans; these are instrumentation timings, not measured end-to-end overhead
against an uninstrumented implementation. The smoke is not a discovery seed.
The synthetic test uses the exact same 10D paired trajectory as a control
and verifies all paired outcomes and replay fingerprints are unchanged
when the only modification is the side-channel feature calculation.
