# Phase 9A: one-pass development evidence (2026-11-26)

This is one development seed and one wake-only trajectory, not a method benchmark or confirmatory experiment.

## Observed execution

- Hardware: NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.11.0+cu130.
- Complete Split-CIFAR-10 training partition: 49,840 wake examples and 1,560 optimizer steps across five tasks.
- 160 training examples reserved for diagnostics. The official test set was not loaded.
- 36 sampled diagnostic updates and 8 paired interventions, each followed by two identical future wake batches per arm.
- Whole experiment: 60.15 seconds, including diagnostic and branch instrumentation; this is not an uninstrumented training-time measurement.
- Peak torch GPU allocation including diagnostic copies: 485.7 MiB. CUDA context/driver memory is not included.
- Fixed seed 42; ordinary linear head; task-aware ACE-style wake masking; no main-trajectory replay.

## Descriptive same-update associations

Higher scores are oriented toward predicted damage. Parameter damage holds pre-wake buffers fixed; actual-state damage includes the wake BatchNorm update. Optimizer displacement and its directional approximation are post-wake measurements, not pre-update forecasts.

Positive-damage prevalence / uninformed AP reference: **0.639** for parameter damage and **0.528** including BN.

| Signal | Parameter damage Spearman | Parameter AP | Including-BN Spearman | Including-BN AP |
|---|---:|---:|---:|---:|
| wake_loss | -0.093 | 0.573 | 0.014 | 0.497 |
| pud_gradient_norm | -0.279 | 0.546 | -0.033 | 0.456 |
| pud_ema_ratio | -0.228 | 0.549 | 0.037 | 0.481 |
| optimizer_update_norm | -0.171 | 0.640 | -0.187 | 0.540 |
| cached_logit_drift | 0.172 | 0.719 | 0.121 | 0.538 |
| old_probe_loss | -0.191 | 0.570 | -0.167 | 0.519 |
| head_interference | -0.113 | 0.631 | -0.024 | 0.529 |
| full_interference | 0.315 | 0.834 | 0.226 | 0.555 |
| full_sgd_predicted_damage | 0.322 | 0.841 | 0.203 | 0.564 |
| full_actual_update_predicted_damage | 0.622 | 0.849 | 0.394 | 0.685 |

On this trajectory the expensive full-gradient reference was more informative about parameter damage than the raw gradient-norm and head-only signals. Its association weakened when BatchNorm changes were included. This is an exploratory observation, not proof of general superiority or a deployable low-cost trigger.

All 8 replay interventions reduced the held-out old-class loss over their two-step horizon. 3 also increased current-task diagnostic loss. Both outcomes, unequal replay compute, and branch timings are retained in the raw records. This does not establish a net Pareto benefit.

The distinction between explanation and prediction matters: for the next sampled check, 32 wake steps later within the same task, the post-wake displacement-based score had Spearman **0.042** and AP **0.637** over 32 pairs, against a positive-damage fraction of **0.656**. The stronger same-update association therefore does not establish a useful forecasting trigger. Per-task and lagged results must be inspected rather than selecting the best pooled column.

## Reproduction and provenance

```bash
python3 -m unittest experiments.test_forgetting_prediction
python3 experiments/forgetting_prediction.py --arch resnet18 --device cuda:0 \
  --steps-per-task 0 --check-every 32 --branch-every 128 --batch-size 32 \
  --diagnostic-per-class 16 --probe-size 32 --buffer-size 500 \
  --out artifacts/phase_09a_reproduction_new
```

The run was collected before the Phase 9A commit, on the recorded base Git HEAD with the new experiment file present. The SHA-256 entries in summary.json identify the exact executed experiment and reused helper; they must match the published files. Do not interpret the recorded base HEAD as already containing this experiment.

- [Protocol and scientific limits](../../notes/phase09a-forgetting-prediction.md)
- [Raw incremental records](records.jsonl)
- [Configs, hashes, metrics, split indices and costs](summary.json)

No official test-set scores, independent evaluation seeds, controller comparisons, measured FLOP advantage, or publication-readiness claim follow from this development run.
