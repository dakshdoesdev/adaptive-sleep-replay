# Project context for GPT and reviewers

## Purpose

Author: Daksh Verma. Research question: when can adaptive replay retain accuracy while reducing total training cost, including the cost of deciding when to replay?

This repository contains exploratory results, reproducible source, and draft papers. It does not establish a new state of the art or guarantee publishability. Read this file before the older narrative documents.

## Reading order

1. This file and [Phase 8 evidence audit](artifacts/PHASE_08_RESULTS.md).
2. [Audited result summary](artifacts/phase_08_audited_summary.json) and [90 raw per-run records](artifacts/phase_08_checkpoints/).
3. [Downloaded Kaggle training logs](artifacts/phase_08_kaggle_raw/logs/), [executed cloud runner](artifacts/phase_08_kaggle_raw/scripts/run_fast_grid.py), and [cloud console](artifacts/phase_08_kaggle_full.log).
4. [Current method implementation](vendor/mammoth/models/two_stage_pud.py) and [regression tests](vendor/mammoth/tests/test_two_stage_pud.py).
5. [Grid runner](scripts/run_remote_grid.py), [sharded runner](scripts/run_phase8_grid.py), [analysis](scripts/generate_pareto_artifacts.py), and [Kaggle notebook](notebooks/kaggle_phase08_runner.ipynb).
6. [Draft thesis](papers/thesis_draft.md), [literature synthesis](papers/sota_literature_synthesis.md), and [proposed preregistration](papers/OSF_PREREGISTRATION.md), all subject to audit caveats.

## Historical Kaggle experiment

The cloud console records 10 epochs/task and two T4 workers. The downloaded ER-ACE seed-42 log additionally records batch size 64, ResNet-18, learning rate 0.1, momentum 0 and weight decay 0. The frozen JSON describes a different intended protocol; use effective per-run log arguments when comparing methods.

There are 90 attempted runs: 79 successful and 11 failed (ER seed 43 and all ten SGD runs). Successful-run mean accuracy and sample SD:

| Method | N | Accuracy (%) |
|---|---:|---:|
| ER | 9 | 56.70 ± 4.59 |
| ER-ACE | 10 | 66.29 ± 5.55 |
| DER++ | 10 | 51.64 ± 5.61 |
| GDumb | 10 | 43.78 ± 1.14 |
| PUD | 10 | 59.05 ± 4.94 |
| CLD | 10 | 61.45 ± 5.90 |
| Joint | 10 | 19.16 ± 0.22 |
| Memory-only | 10 | 19.11 ± 0.22 |

Earlier Phase 8 GFLOP values were hard-coded estimates, not measurements from these runs. Later profiler calibration must not be retroactively described as historical telemetry. Compare measured, estimated, and unrecorded costs explicitly.

Using all common successful seeds, PUD vs ER has p=0.1904 and CLD vs ER p=0.1361. These do not establish superiority. Neither a non-significant result nor a high single-seed score establishes equivalence, non-inferiority, or generalization. The audit explains exploratory multiplicity corrections and evaluation-subset results.

## Historical source versus current implementation

The downloaded experiment used earlier source. Current code includes a repaired wake-before-burst update order and later additions: ACE/PUD and ACE/CLD variants, masked distillation, trigger cooldown, probe evaluation-mode isolation, deterministic probe transforms, optional freezing, and compute-summary reporting. These additions change the method. They are not validated by the old 90-run results.

A local two-epoch seed-42 comparison was active at publication preparation. Its earlier ACE-PUD run reported 50.28%, while ER-ACE reported 62.14%. The PUD run predates additional fixes; this is not a controlled result for the final current source. No claim of improvement follows from this pilot. In-flight local logs outside this repository were not published as completed experiments.

PUD uses a norm of existing wake gradients. It avoids an extra network pass but still performs reductions and synchronization. A zero added-network-pass counter does not mean zero arithmetic or zero wall-clock overhead. Current FLOP telemetry uses calibrated per-sample costs; verify its architecture, operations covered, and omitted overhead before using it in a paper.

## Reproduction and unresolved questions

The vendored Mammoth snapshot is documented in [VENDOR.md](VENDOR.md); it contains local modifications and is not verbatim upstream. Keep downloaded historical evidence separate from fresh experiments.

```bash
python3 -m unittest scripts.test_generate_pareto_artifacts scripts.test_grid_runners
(cd vendor/mammoth && python3 -m unittest tests.test_two_stage_pud)
python3 scripts/generate_pareto_artifacts.py
```

At publication preparation, 17 reporting/runner tests and 8 model tests passed (25 total). These are focused CPU tests, not a complete framework suite or scientific validation. Inspect runner defaults before launching: a fresh invocation can request 50 epochs and is not necessarily the historical 10-epoch pilot. Resume skips matching completed runs; it does not recover in-flight optimizer state.

Before a confirmatory study: freeze explicit per-method effective configs, compare augmentation/backbone/optimizer fairness, add sample/compute-matched periodic controls, validate FLOP/wall-clock accounting, and evaluate a new untouched seed cohort after development. Preserve failures and negative results. Do not retrofit a preregistration.

Closest comparison families include k-FPF, learned replay scheduling, adaptive memory replay, budgeted continual learning with layer freezing, and Smart Replay. A defensible contribution must distinguish the trigger and its actual cost from those methods.

## Prompt to give GPT

> Read CONTEXT.md first, then the raw evidence and current implementation. Separate historical results from later code changes. Check experimental fairness, causal explanations, matched periodic controls, multiplicity corrections, and complete compute accounting. Treat paper drafts as hypotheses rather than facts. Suggest the smallest discriminating experiment before a large GPU grid; do not invent missing measurements or claim novelty from a single seed.

## Phase 9A: forgetting-prediction diagnostics (2026-11-26)

The [new diagnostic runner](experiments/forgetting_prediction.py) implements the
[Phase 9A protocol](notes/phase09a-forgetting-prediction.md): signal probes use
replay memory, while harmful-update outcomes use disjoint training-only diagnostic
examples. Paired temporary replay/no-replay learners share initial model/optimizer
state and future wake batches; they never alter the master training trajectory.

The [recorded development run](artifacts/phase_09a_development_final_seed42_20261126/README.md)
completed one pass through 49,840 training examples, with 36 diagnostic checks and
eight interventions on seed 42. It uses the Phase 5 torchvision model builder,
not the historical Mammoth setup. Scores with and without the wake BatchNorm
update are reported separately; post-wake displacement is not a pre-update
forecast. The raw records and exact source hashes are published. Fourteen focused
CPU tests cover state/RNG isolation, optimizer displacement, gradient sign, split
separation, metrics and branch scheduling.

This is an exploratory diagnostic result. The official test set, independent
evaluation seeds, controller comparisons and actual net FLOP savings remain
unvalidated. Existing historical replay results still do not validate newer
replay implementations.

## Publication boundaries

Training datasets, model checkpoints, duplicate distribution bundles, downloaded paper PDFs, private correspondence drafts, credentials, and local orchestration state are excluded. Historical logs retain execution arguments and environment paths as provenance; do not execute stored log representations as code.
