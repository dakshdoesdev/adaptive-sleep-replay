# Phase 16 • ER500 duration replication

Frozen before any outcomes on the following seeds. One paired training
trajectory is the independent unit. Use **74, 75, 76, 77**, in order,
each er6 then er12. Exclude exploratory seed 73 and smoke 974 from the
replication. Keep every result, including failed arms and nonpositive
differences. Never replace a seed, select an earlier checkpoint, or tune
the gate. No joint runs, new loss, projection or memory intervention.

## Frozen training contract

Use the [Phase 16 protocol](phase16-duration.md) and unmodified
[runner](../experiments/phase16_duration.py) from db9c6b6. Require its
SHA-256 eeb760ee9132258474838d2b74afde9e54430131d82f72628bfe6c9231e3a248
and the original seed 73 source and holdout digests. New selector changes
only seed and arm subset. Same training-only development split of 250 per
label, 5 pairs, CIFAR ResNet-18, 500 slots, 50/class, no official test.
Same RTX 3050 Laptop and PyTorch 2.11.0+cu130, AMP, Nesterov .9,
weight decay .0005, class-balanced ER objective, .08 peak LR and 32-step
warmup. Reset cosine per task over 432 versus 864 wake steps. Verify equal
initial state and all five short wake prefixes including augmentations.
Record replay matches without requiring them after extra admissions.

| Arm | Passes | Steps | Wake | Old | Replay steps |
|---|---:|---:|---:|---:|---:|
| er6 |6|2160|276480|55296|1728|
| er12 |12|4320|552960|110592|3456|

This is doubled training and replay with a stretched cosine horizon.
It cannot establish matched-compute scheduling efficacy. At 2160 updates
the long learner has encountered three pairs, so report its midpoint
without comparing it as a five-pair endpoint. Score terminal ten-way global
accuracy only for the >90% aspiration, with cost track disclosed. The
90.28% offline joint result and task-masked numbers are separate.

## Replication gate and next decisions

Compute long minus short accuracy in percentage points per seed. Use
equal-weight seed means and report every seed, signs, range, per-pair
differences, old mean (pairs 1–4), newest, task-masked and cross-pair errors.
No window or image-level significance tests. Advance duration as a candidate
resource track only if **all four** pass the audit and jointly satisfy:

1. Mean global gain ≥2 pp and positive on at least 3 of 4 seeds.
2. Mean old gain >0 and positive on at least 3 of 4 seeds.
3. Mean newest change ≥−1 pp and no seed below −3 pp on newest.
4. Neither of the first two pairs has a mean change below −2 pp. This
   prospective safeguard responds to the pilot's pair-specific losses.

Any missing or rejected pair means incomplete, no passage. If complete
and any condition fails, stop duration escalation and prioritize the
separate fixed-capacity sampling control. If all pass, compare cost versus
benefit before proposing any intervention. Do not revise prior decisions.

## Staging

The first allocation is smoke 974 (original smoke dimensions, ER only),
then seeds 74 and 75 serially if safe. Seed 73 timers forecast
2 × (591.61 + 1183.49) seconds, about 59.2 minutes. Reserve time for
verification. Start seed 75 only with ≥36 minutes left and projected fit
using seed 74 timings. This allocation is capped at 90 minutes including
checks, with a training stop by minute 85. Later run 76 then 77 under a
separate preflight and allocation, regardless of interim direction.
Never launch a second GPU job concurrently. Abort on loss of AC, ≥85 °C,
timeout, nonfinite state, skipped AMP update, memory peak ≥3.5 GiB or
failed audit. Keep partial logs and withhold decisions on failed runs.
Verify through the CLI and trusted local snapshots on CPU. Do not fit on
the development holdout. CPU FP32 checks are descriptive, never substituted
for original CUDA endpoints.
