# Phase 17 • four-seed coverage replication

Registered against 61e2f06 before any fresh training. The question is
whether within-window shuffled cycles improve final ten-way development
accuracy at the unchanged ER6 budget. Use the [pilot protocol](phase17-coverage.md)
for scientific settings, sampling, measurement, monitoring and rejection
criteria. Replace the pilot-only seed list and advancement flag with
the following replication rules. No new objective, admission rule,
training data, schedule, readout or sampling intervention.

## Locked execution

| Independent seed | First arm | Second arm |
|---|---|---|
|79|replacement|cycle|
|80|cycle|replacement|
|81|replacement|cycle|
|82|cycle|replacement|

Execute this order regardless of signs. Derive arm order from canonical
index even across allocations. Compare cycle minus replacement by name.
Exclude pilot 78, smoke 978 and the new reverse-order mechanics smoke 979.
Never replace or repeat a seed, tune a threshold or select checkpoints.
Keep all results and failures. First allocation runs 979 and at most
79–81 serially. The pilot took 1,189 s per pair. Budget the slowest
observed pair or pilot plus 20% and at least 60 s for verification before
each launch. Stop training by minute 85, allocation by minute 90. Finish
remaining seeds in a later allocation after fresh preflight.

Use the byte-identical sampler and training function from
[phase17_coverage.py](../experiments/phase17_coverage.py) SHA-256
`1bf10ba6837175ef3aff1fa7bf3d1824c4eb5b9837a5854d0d372cd89df1251f`.
Pin the pilot verifier and all prior training sources. Change execution
only. Same RTX 3050 Laptop and PyTorch, training-only Split-CIFAR-10,
five adjacent pairs, six passes per task, fixed held-out 250 per label,
500 slots, 50 per class, 2,160 updates, 276,480 wake and 55,296 replay
images per arm. No official test, holdout fitting or paid compute.

Every seed must pass the original pair checks including identical
initialization, wake and augmented wake streams, label slices, positional
augmentation RNG, ordered admissions and residents, LR, quotas and
zero probes or skipped updates. Require distinct replay ID and tensor
streams in all replay tasks. Reset each cycle at every four-step window.
Require strictly larger mean distinct count per 128 requests and strictly
lower mean within-class exposure variance, exact cycle coverage and gap
≤1 in every eligible class-window. Reconstruct ordered draws independently,
check saved bytes, terminal state and CPU FP32 readout. Disclose numeric
discrepancies. Keep original CUDA endpoints. Stop on failed audit or
guard, retain the partial archive and withhold advancement.

## Decision

One independent unit is a paired seed. Require all four valid in canonical
order. Use equal-weight mean differences in percentage points.

1. Global Class-IL mean ≥+1 and positive on at least three seeds.
2. Earlier eight classes mean >0 and positive on at least three seeds.
3. Newest pair mean ≥−1 with minimum ≥−3.
4. First and second pair means each ≥−2.

Advance the sampling control only if every condition holds. Otherwise
stop this variant on completion. An incomplete prefix cannot pass or
establish failure. Report all seed differences, pairs, masked scores,
wrong-pair counts, exposure, timing and memory. For each contrast give
range, signs and, from two seeds, sample SD and descriptive two-sided
95% Student t interval of the seed mean (df = seeds − 1). These intervals
depend on the small-sample normal model, condition on the fixed split,
and never drive stopping or advancement. No resampling of images, tasks
or windows. No claim about a sleep mechanism.
