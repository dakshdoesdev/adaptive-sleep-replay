# Phase 19 • historical replay targets

Frozen before smoke and training on the research branch. Adopt the
[proposal](replay-logit-persistence-proposal.md) at 038a32a, SHA-256
`d3e3985b2a4eb917051e4cdd3577ee2cb5637c5fd90c1a4acc1ec3e7619f7c48`.
This is a shared-batch DER++ adaptation testing ordinary replay.

## Design audit

[Buzzega et al., Algorithm 2 and p. 24](https://arxiv.org/pdf/2004.07211)
use historical outputs with supervision. The Sequential CIFAR-10 alpha
grid includes 0.2. [Mammoth at 0be9c9a](https://github.com/aimagelab/mammoth/blob/0be9c9aa1e4334fa54b70ccef783d71117d48f39/models/derpp.py#L32-L52)
saves forward logits, samples two batches and computes MSE and CE with
separate forwards. We preserve the ER6 mixed batch and old-only access.
This tests a fixed coefficient within the ER6 weighting. It cannot
reproduce canonical costs or scores or attribute anything to sleep.

The proposal's bound follows by writing each margin as a minimum of
pairwise differences. Its change is bounded by the largest absolute
change of a pairwise difference. Centering preserves differences and
each difference vector has norm √2. Raw MSE can fall by removing a
common shift without improving any margin. Different acquisition crops
and model histories also affect target quality. Report both issues.

| Independent paired seed | Order |
|---|---|
|87|AD|
|88|DA|
|89|AD|
|90|DA|

No earlier use found in the checked ledger, tracked results or local
experiment archives. A uses λ=0, D uses λ=0.2. Only 87 in the first
allocation. No extension, repeat, substitution or result-dependent
stopping. Exclude mechanics smoke 987 AD (two pairs, eight steps each,
12 held per class, second pair serves as newest). Only four verified
pairs in order can pass. All differences use matched seeds as units.

## Stream, targets and controls

Use the pinned Phase 17 replacement ER6 contract and verified split.
ResNet-18, 47,500 training candidates, 2,500 disjoint development images,
five adjacent pairs in order. Six passes of 72 full steps each per
task. Same initialization, wake and replay identities, order, tensor
augmentations, position RNG, per-class admission and eviction, and LR
hashes across arms. Nesterov .9, decay .0005, fused SGD, .08 peak,
32-step warmup, four-step constant windows and 432-step reset cosine.
Same AMP with initial scale 1024. One training forward, BN exposure,
backward and optimizer update per step. Use full ten-class denominators.

Let t be the number of earlier tasks. At t=0 use wake CE only and
capture targets from step one. Otherwise compute the original ER6
loss (mean wake CE + t × mean old CE)/(1+t), plus t/(1+t) × λ × MSE.
Use the same graph with a tensor weight even at zero. Mean FP32 MSE
over all 32 × 10 old entries from the single mixed forward. Compare
zero-weight loss and gradient to ordinary ER6 on synthetic data.

Store the detached pre-step AMP wake output widened to FP32, preserving
its original precision. Associate by training ID and first occurrence
in stream order. Commit once per four-step window using the original
unique-ID reservoir. Delete evicted targets, never refresh on repeats.
An entrant evicted within the same window cannot be replayed. Audit
first positions, slot identities, target bytes and ordered target
deliveries. Values may differ between trajectories. Save targets
locally with checkpoint metadata. Never access held labels for updates.

Each class appears in one task only. With 50 slots per class, the 100
residents in slot order after each earlier task remain unchanged.
Verify identity, absence of held IDs and target immutability at final
evaluation. For each earlier pair read those 100 unaugmented images
as one eval-mode batch at acquisition and again at the end. Restore
training mode and RNG, no BN update. Use regular AMP development logits
at the same two endpoints. Retain scalar summaries by pair, with FP64
diagnostic reductions. No fitting, official test or selection on readouts.

## Outcomes and locked gates

For each earlier image define newest margin as true logit minus the
larger logit for classes 8 and 9, even before their arrival. Within
margin uses just the same-pair rival. For each population separately
compute final minus acquisition mean margin, then D minus A. Larger
means less erosion. Each earlier pair has the same size and weight.
Use all 400 earlier residents and separately all 2,000 earlier dev
images including misclassified ones. Report within margins, raw MSE,
fraction of targets whose argmax was wrong, pair accuracies, masked
accuracy, error directions and all adverse effects.

For each seed form the following four advantages. Each must have a
strictly positive unrounded four-seed mean and be strictly positive
on at least three seeds, separately.

1. Resident stability. A minus D terminal mean squared centered
   distance. For each resident subtract its own arm's ten admission
   logits from its final logits, remove the row mean and sum the ten
   squared residuals. Average over images. Raw MSE averages entries.
2. Resident stability. D minus A newest-margin change on residents.
3. Transfer. D minus A newest-margin change on development images.
4. Transfer. A minus D number of earlier development images whose
   final ten-way argmax is in the newest pair.

Also require D−A terminal global Class-IL mean ≥1 percentage point
and positive on ≥3 seeds, earlier accuracy mean gain >0, newest and
masked mean differences each ≥−1 pp. Use CUDA counts before reporting
rounding. Ties never win. Report values, ranges and descriptive paired
95% t intervals from two seeds onward. All conditions are required.
Resident-only success indicates lack of transfer. Development-only
success leaves the proposed mechanism unsupported. Stop on failure
and do not infer causation from success.

## Charges and safeguards

Each arm has 2,160 updates, 276,480 wake rows, 55,296 replay rows,
1,728 MSE batches, 552,960 residual entries and their backward work.
Eight extra resident forwards over 800 rows, 60 ordinary development
forwards over 7,500 rows. Both arms pay 1,560,000 logical bytes at 500
slots for uint8 images, int64 labels and FP32 targets, including 20,000
target bytes. The pending window uses 20,480 target bytes. Report
bookkeeping, transfers, cache and timing separately. No teacher.
Record checkpoint digests and verify final CPU states. No claim that
CPU predictions equal CUDA bit for bit.

Require live AC and idle RTX 3050 Laptop before each launch. Serial
local jobs only. Abort on AC loss, ≥85 °C, ≥3.5 GiB sampled or allocated,
skip, nonfinite, failed restore, leak, mismatch or audit failure. Keep
partial evidence. Allocation ≤90 min, training cutoff minute 85. Budget
the slower of measured ER6 and smoke step pace plus 20% and 120 s for
startup and verification. No further pair this allocation.
