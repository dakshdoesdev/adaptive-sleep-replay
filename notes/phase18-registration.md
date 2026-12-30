# Phase 18 • registered matched head comparison

Frozen before smoke and training. Adopt the [complete comparison design](phase18-head-comparison-draft.md)
at 01f1f4a, SHA-256 `769a50cde05c5b333c52cd9cfcda97167beaa1ccf9b785d15fa45680dbfc97ad`,
including its exact projection, accounting, falsification and persistence
rules. This registration makes its proposed orders and settings binding.

| Independent development seed | Execution order |
|---|---|
|83|ABC|
|84|BCA|
|85|CAB|
|86|CBA|

A is sham ER6, B projects the applied classifier displacement against
mean full CE, C against group mass. Only 83 in the first allocation,
after synthetic tests and CUDA smoke 983 (ABC, two tasks × eight steps,
12 held images per class for readout). Exclude smoke from inference.
No replacement, adaptive retry, extra seed or selective early endpoint.
Preserve failures. No prior use of these training seeds found in the
research repository or experiment archives at preflight.

## Matching and accounting

Pin the Phase 17 pilot runner, independent stream verifier and ER6
training sources through their archived digests. Use the same RTX 3050
Laptop, PyTorch 2.11.0+cu130, AMP, fused SGD, training-only CIFAR-10 split
and 500-slot replacement ER6 with six passes per task. No held-out
adaptation or official test. Per arm 2,160 optimizer steps, 276,480 wake
and 55,296 old image presentations. Require the same initial fingerprint,
wake, labels, ordered IDs, augmented tensors, crop RNG states, learning
rates, admissions, slot hashes, readout schedule and budgets. Verify
task-boundary snapshots and reload final states independently on CPU.
Keep CUDA readouts for the decision, disclose FP32 differences.

Per eligible step every arm uses detached features from its single
training forward. Evaluate all three rounded candidate heads on these
same rows before installing the prescribed head. Use FP32 head products
without TF32, FP64 projection reductions and diagnostic loss reductions.
No feasibility tolerance or post-rounding adjustment. Report negative
post-rounding dots separately. Record both observed feasible counts
(dot ≥0 on the rounded displacement) and loss increases among them.
Report reference angles only for nonzero references. Use the full
eligible-step denominator for local contrasts, including inactive steps.
Copy the ordinary optimizer output exactly on A and for inactive
constraints. Keep ordinary momentum and backbone updates. Require
one training forward and backward per step, no extra BN pass, six added
head products on each of 1,728 eligible steps (1,702,010,880 theoretical
MACs per arm). Time the added operations with CUDA synchronization and
measure evaluation, whole arms and allocation peaks separately.
No extra readout forwards for loss metrics. Terminal group loss uses the
original ten-way evaluation logits averaged over the 2,000 earlier images.

## Locked decision

One unit is a complete matched triplet. Only four verified triplets in
order can advance. Take equal seed means of C minus each of A and B.

1. For both comparisons the mean finite-step group-loss difference on
   **A's** frozen-feature candidates must be strictly negative.
2. For both comparisons require final ten-way global gain ≥1 pp on
   average and positive on at least three seeds, strictly lower mean
   earlier group loss, and earlier and newest accuracy changes each
   ≥−1 pp on average. Report both directions of old/new confusion,
   per-pair, masked and loss readouts even on adverse results.

A tie on either loss test fails. On complete failure stop this variant.
No passage on partial data. Report signs, range and descriptive paired
seed t intervals from two seeds. No step-level or image-level inference.

Run serially on AC only. Require idle GPU before launch. Stop on AC loss,
GPU ≥85 °C, peak ≥3.5 GiB, nonfinite result, AMP skip, mismatched streams,
leak or audit failure. First allocation ≤90 minutes, training cutoff
minute 85. Estimate before launch from the slower of pilot ER6 and
smoke step time, accounting for smoke startup separately. Keep all
partial records. No further GPU experiment this allocation.
