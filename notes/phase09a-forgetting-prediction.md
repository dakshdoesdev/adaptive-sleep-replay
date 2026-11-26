# Phase 9A: do inexpensive signals predict harmful wake updates?

This is an **offline diagnostic experiment**, not an improved adaptive controller,
an ER-ACE reproduction, or a new accuracy/compute benchmark. It implements the
first stage of the research direction: separate harmful change from parameter
movement, then test whether a small replay intervention is useful.

## Implemented scope

- Split-CIFAR-10 from the **training split only**, with five two-class tasks.
- Existing Phase 5 torchvision ResNet-18 builder: CIFAR-sized convolution,
  ordinary linear head, no pretrained weights. It is not the Mammoth Phase 8
  backbone/configuration. An MLP and explicitly labelled synthetic data support
  mechanical smoke checks.
- One wake-only master trajectory, using either unmasked CE or an ACE-style wake
  mask (present labels plus as-yet-unseen classes). There is no continuous replay
  on that trajectory and no diagnostic-driven training decision.
- Seven requested signal families: incoming loss, wake-gradient norm/PUD ratio,
  actual optimizer displacement, cached-logit cosine drift, old-class probe loss,
  classifier-only interference, and full-gradient interference. Signed SGD and
  actual-displacement loss approximations are saved as additional diagnostics.
- Incremental `records.jsonl`, a source/config/split manifest in `summary.json`,
  precision-recall data, descriptive rank correlations, and paired branch outcomes.

The existing replay methods and their pre-existing working-tree changes are not
modified by this experiment. The current production CLD snapshot already uses a
fixed evaluation-mode probe/reference; claims that it still compares augmented
admission logits describe an earlier snapshot. Phase 9A honors `--probe-size`.

## Data separation and memory budget

For each class, a seeded permutation reserves `--diagnostic-per-class` training
examples. These indices never enter the wake loader, replay reservoir, signal
probe, or branch training. The official test set is never loaded.

Signals use a fixed old-class probe sampled from the reservoir at the beginning
of each task. Its reference logits are produced on those same normalized inputs
in evaluation mode at that point. The probe/reference stays fixed within that
task; it is not refreshed using diagnostic outcomes.

`--buffer-size` is a semantic example budget including the fixed signal probe.
The reservoir capacity is `buffer_size - probe_size`; up to `probe_size` fixed
probe examples may remain even after reservoir eviction. The independent
diagnostic split, model/optimizer copies, reference logits and temporary gradients
are **additional offline instrumentation**. This is not an equal-byte deployment
comparison. Tensor storage views and allocator caches also make example counts
different from measured physical memory.

## Timing and mathematical targets

All pre-update signals are captured before the optimizer step. Actual optimizer
displacement and its directional approximation are available **after** that step;
their same-update correlation is not a pre-update forecast. Lagged summaries use
the next sampled check within the same task, not the next task or necessarily the
next minibatch. Records contain the actual global and task step indices.

For plain SGD with learning rate eta, the first-order approximation is

`delta L_old ≈ -eta * dot(g_old, g_wake)`.

For momentum/weight-decay updates, the displacement-based approximation instead
uses `dot(g_old, theta_after - theta_before)`. Old-memory gradients and diagnostic
outcomes come from **different examples**. A good approximation on the memory
probe need not generalize to the diagnostic split; that is part of the experiment.

Two outcomes are retained:

1. `target.damage`: old diagnostic loss change with model buffers held at their
   pre-update values for the post-update evaluation. This isolates parameter
   effects and is the primary descriptive target.
2. `target.damage_including_bn`: loss change under the actual post-wake buffers,
   including the ordinary training-mode BatchNorm running-statistic update.

The instrumented step advances the master model and optimizer exactly once.
Gradient probes use `autograd.grad`, evaluation mode is restored per module,
temporary buffer substitution is restored in a `finally` block, and instrumentation
restores Python, NumPy, CPU and initialized CUDA RNG state.

CUDA timings synchronize the selected device. The shared probe forward, head-only
backward and full backward are timed separately. Whole diagnosed-step time and
additional diagnostic time include outcome evaluation and snapshots. PUD reductions
still cost arithmetic and synchronization; the regular wake-step timing includes
their reduction cost. No full-run FLOP or zero-overhead claim is made. GPU peak
allocated bytes include diagnostic copies, not just the learner.

## Paired replay/no-replay intervention

At selected checkpoints, two temporary learners start from the same **post-wake**
model, buffers and SGD optimizer state. One gets one extra unmasked CE replay step
on an independently sampled old-class reservoir minibatch (overlap with the signal
probe is possible, but the held-out diagnostic set is excluded). Both then receive exactly the same next
`--branch-horizon` wake batches from the current task. The main stream is not
advanced by branch training. Replay RNG consumption is isolated so future wake
draws match between arms; the entire branch restores the master's RNG state.

Both old-class and current-task diagnostic losses are measured afterward:

- `old_loss_benefit = old_loss_without_replay - old_loss_with_replay`;
- `new_loss_cost = new_loss_with_replay - new_loss_without_replay`.

Positive old benefit alone is insufficient: current-task harm and replay time must
also be examined. These branches deliberately have unequal compute. They estimate
a local intervention effect over a short horizon, not a compute-matched controller
advantage. Checkpoints near the end of a task are skipped when the full future
horizon is unavailable. Copies and paired branches are expensive oracle tools.
The replay arm uses the same SGD optimizer and training-mode BatchNorm as ordinary
interleaved replay, so momentum and BN changes are part of the intervention. It is
not a reproduction of the separate zero-momentum sleep optimizer in `two_stage_pud`.

## Analysis rules

`summary.json` provides pooled and per-task Spearman correlations, partial rank
correlations controlling for incoming loss, and tie-aware average precision with
precision-recall threshold points. Positive damage uses the recorded
`--damage-threshold`. Missing gradients/baselines, zero logit norms, constant data,
or single-class damage labels are represented explicitly rather than as invented
significance. Precision-recall curves use the usual grouped-threshold convention.
Lagged partial correlations control for the target update's incoming loss; that
future loss is a retrospective analysis covariate, not an online input. The lagged
target is the next sampled update's damage, not cumulative damage between checks.

The rows are temporally dependent and checkpoints are selected, so this runner
does not report inferential p-values, seed-level significance or causal claims
about deploying a controller. Development seed 42 is permitted. New confirmatory
seeds should remain unused until the later controller and analysis are frozen.

## Reproduction

Existing dependencies: PyTorch, torchvision, NumPy, SciPy. The reused model helper
can optionally import matplotlib; the experiment does not require plots.

```bash
python3 -m unittest experiments.test_forgetting_prediction

# Fast, explicitly synthetic mechanics check; never label this CIFAR-10 evidence.
python3 experiments/forgetting_prediction.py --synthetic --arch mlp --device cpu \
  --task-limit 3 --steps-per-task 8 --check-every 2 --branch-every 4 \
  --batch-size 8 --diagnostic-per-class 4 --probe-size 8 --buffer-size 64 \
  --out artifacts/phase_09a_synthetic_new

# Bounded real-data execution check, not a completed scientific study.
python3 experiments/forgetting_prediction.py --arch resnet18 --device cuda:0 \
  --task-limit 3 --steps-per-task 16 --check-every 4 --branch-every 8 \
  --batch-size 16 --diagnostic-per-class 4 --probe-size 16 --buffer-size 500 \
  --out artifacts/phase_09a_cifar10_new

# Longer development trajectory: zero means one complete pass through each task.
python3 experiments/forgetting_prediction.py --steps-per-task 0 \
  --out artifacts/phase_09a_full_dev_seed42
```

Use a new output directory for every run. Existing metrics are never silently
overwritten. Interrupted or failed runs retain available records and a status
manifest. No model checkpoints, training images, credentials or private notes
belong in the published evidence.

### Kaggle notebook

[`kaggle_phase09a_forgetting_prediction.ipynb`](../notebooks/kaggle_phase09a_forgetting_prediction.ipynb)
pins the published experiment, helper and tests to commit
`440eba5ca94620be6f6a88bab8970c6a20432908` and verifies each file's SHA-256 before
execution. Its default is 64 batches per task on GPU 0 if available, with a CPU
fallback and no multi-seed sweep. It runs the regression suite first and packages
the resulting records, summary, command and source revision for download, including
failure evidence. Set `STEPS_PER_TASK = 0` for a full one-pass development run.

Use Kaggle's **Code → Import Notebook → GitHub** route with this repository and
the notebook path above. This avoids uploading a local file through the browser
extension. Internet is needed for the pinned source and an uncached CIFAR-10
download. Check actual accelerator availability and account quota before a long run.

The [first hosted attempt](../artifacts/phase_09a_kaggle_failed_download_20261126/README.md)
passed all tests but failed the dataset integrity check before training. Its
failure manifest and command are retained rather than counted as a result.
The notebook bootstrap now downloads the canonical archive from the public
[Kaggle mirror](https://www.kaggle.com/datasets/pankrzysiu/cifar10-python), enforcing
torchvision's archive MD5 (`c58f30108f718f92721af3b95e74349a`) and extracted-file
checksums. The mirrored archive was independently streamed and hashed before the
retry. Dataset setup time is recorded separately in `source_revision.json`.
Setup failures are packaged and fail the notebook without starting training.
The diagnostic implementation remains pinned to the original tested commit.

## Literature and next gate

[MIR](https://proceedings.neurips.cc/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html)
motivates looking at the negative effects of an update on remembered examples.
[FOREVER](https://aclanthology.org/2026.acl-long.1144/) motivates measuring actual
optimizer displacement rather than treating gradient magnitude as model time.
Neither makes this diagnostic implementation a novel algorithm.

Only after the signals show reproducible value beyond incoming-loss and simple
timing baselines should Phase 9B introduce a controller and separately match
replay samples, total compute and memory against periodic/random replay and strong
published baselines. A short smoke run cannot establish that value.
