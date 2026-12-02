# Phase 10: stronger training and replay calibration

The Phase 9B Kaggle pilot (about 28% final development Class-IL accuracy)
trained for roughly one nonaugmented pass per task at LR .03 and used only
1,536 replay samples for 47,360 wake samples. It was designed to isolate replay
timing, not as a competitive accuracy benchmark. Development results here use
ResNet-18 and the same fixed 250-image-per-class training holdout, evaluated
with one global ten-way argmax and no task label at inference. The official
test split is not loaded or scored. Changing training exposure, optimizer,
augmentation or replay quantity means a comparison to 9B is diagnostic, not
an isolated attribution to the scheduler.

## Calibration controls

- Two repeat passes per task initially, reflect-padding crop and horizontal
  flip, Nesterov SGD, momentum .9, weight decay 5e-4, warm-up and cosine decay.
  CUDA runs use FP16 and record GradScaler skips.
- **Joint reference** shuffles precisely the same multiset of current
  exposures. It learns from all classes throughout, uses no replay, and is
  **not** a continual-learning result or a guarantee of an upper bound.
- **Continuous ER-ACE-style reference:** asymmetric current-class mask and a
  replay slice every wake step. This is a controlled implementation,
  **not a reproduction** of the published ER-ACE training recipe.
- **Timing arms:** periodic midpoint, within-window random timing, and a
  causal old-memory CE trigger. They execute one replay at the available
  candidate in each four-step window, or at the last slot if not yet spent.
  The old-loss policy uses past probe history only; the two controls compute
  and ignore the same fixed old-memory probe when `--match-probe` is set.
- Every continual arm draws from a 500-example class-stratified reservoir
  updated online from seen unique stream examples. Precommitted replay
  examples and augmentation seeds are fixed by task and window independent
  of policy. Continuous slices the same augmented replay batch across the
  four wake steps. Timing policies have identical replay calls and probe
  work, but continuous has a different replay grouping/forward shape.
  Input-copy/augmentation work and synchronized wall time need not match.
  Image budget excludes metadata and transient minibatches.

## Run

```bash
python3 -m unittest experiments.test_phase10_training
python3 -m experiments.phase10_training --data-dir /path/to/cifar10-cache \
  --out artifacts/phase_10_dev42_two_epoch_m500 --epochs 2 \
  --batch-size 128 --replay-per-wake 32 --buffer-size 500 \
  --methods joint er_ace periodic random old_loss --match-probe
python3 scripts/build_phase10_kaggle.py
```

The generated notebook embeds five source files by digest and requires a real
GPU and a mounted canonical unpacked CIFAR-10 Python dataset. It runs a
short matched-work smoke before launching its configured development matrix.
No official test, model weights, data archives or private paths are written
to its result summaries.
