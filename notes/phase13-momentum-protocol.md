# Phase 13A: Does optimizer momentum change the replay-timing trade-off?

Frozen before any Phase 13 runs. This is a mechanism diagnostic, not a new controller. Phase 12 found that early replay improved older-class retention but lowered final newest-task accuracy on both development seeds. Test whether that timing contrast depends on the optimizer's momentum recipe before changing normalization, replay weight, or sample selection.

## Locked design

- Fresh development seeds **54, 55, 56, 57**. Reuse the Phase 12 training-only holdout; never load the official test split. Run all four arms per seed: early/late crossed with Phase 12 SGD (.9 momentum, Nesterov on) or plain SGD (zero momentum, Nesterov off). Both retain identical weight decay and learning rates, without per-optimizer retuning.
- Same ResNet-18, five Split-CIFAR-10 tasks, six epochs, 128 wake examples per batch, four-update windows, 32 replay examples per wake on average, 500 unique replay slots, LR .08 with 32 warmup steps, and default augmentation. The raw replay payload is shared; only its window offset (0 vs 3) varies within each recipe. BN, joint forward and replay loss weight stay unchanged.
- Across all four arms match initial state, wake order/augmentation RNG boundaries, raw replay hashes, wake/replay LR hashes, per-task budgets and final memory. Each arm has 2,160 optimizer/wake steps, 276,480 wake examples, 432 replay events, and 55,296 replay examples. No probes and no skipped updates. Counterbalance execution order through cyclic rotation of the four arm labels by seed. Train without AMP on CPU smoke; on GPU reject a seed if any arm skips an AMP update. If feasible rerun that entire seed once in FP32, otherwise report it incomplete.
- Prespecified CUDA or CPU mechanics smoke: seed 913, 2 tasks, 1 epoch, 8 wake steps per task, batch 16, replay-per-wake 4, buffer 100, warmup 4, 12 holdout images per class. Verify actual transformed batches in the smoke only. No smoke result counts toward the development decision.

## Analysis

Let d(m) be early minus late final newest-task accuracy (in points, shared classifier). Primary diagnostic per seed is I = d(0) - d(.9). Positive I is consistent with removing momentum reducing the early replay penalty. Report all four endpoints and both within-recipe differences per seed, the interaction and its unweighted mean. Record older-class accuracy, overall Class-IL, forgetting, and task-masked newest-class accuracy as descriptive diagnostics. The masked result can suggest cross-task competition but cannot replace shared-classifier performance.

Do not interpret a positive interaction as attenuation of the Phase 12 penalty unless the reference has mean d(.9) ≤ −2 points and d(.9) < 0 in at least three seeds. If that reference check passes, prioritize replication only when mean I ≥ 2 points and I > 0 in at least three seeds. Otherwise report the pattern without promotion. If a full seed is missing, do not declare either bar passed. No change of threshold or seed selection and no official test access.

This intervention changes the complete optimizer recipe, including Nesterov and training dynamics; it does not isolate replay-gradient carryover or prove that momentum caused the original observation. Follow-up alternatives, not part of this run: a separately controlled BN diagnostic and then replay-loss weighting with fixed examples. Prior work already studies [continual normalization](https://arxiv.org/abs/2203.16102) and [normalization recency bias](https://papers.nips.cc/paper_files/paper/2023/hash/50ca96a1a9ebe0b5e5688a504feb6107-Abstract-Conference.html); no novelty claim is made.

## Run

```bash
python -m experiments.phase13_momentum --data-dir data --device cuda --smoke --out artifacts/phase_13_smoke
python -m experiments.phase13_momentum --data-dir data --device cuda --out artifacts/phase_13_momentum
```

Use only available, bounded authorized GPU compute. Report unavailable compute or partial results separately.
