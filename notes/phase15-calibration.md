# Phase 15 • Development calibration before representation interventions

Frozen before smoke or development. One independent seed (72), one serial
RTX 3050 job, five arms, no search. This is a diagnostic to choose a question,
not confirmation. Keep the 500-slot target separate from the 2,000-slot stress
condition. No score from joint training, masking, larger memory or another
study qualifies toward the >90% aspiration at 500 slots.

## What changes

Run in table order. Shared CIFAR ResNet-18 from scratch. Five adjacent class
pairs, six shuffled passes of 72 complete batches per pair. Same Phase 10
training holdout (250 per label), never open test data. Structured windows
contain 512 wake images. From task two onward precommit 128 old draws per
window from a class-stratified reservoir of unique stream IDs, sampling
with replacement within class. Admit the wake stream after that window.
The reservoir represents images by ID for auditing. Count the full raw
images against memory. Never draw outside its slots.

| ID | Access and loss | Slots | Wake / replay images | Updates |
|---|---|---:|---:|---:|
| joint | All tasks shuffled from the identical wake multiset, mean CE | 0 | 276480 / 0 | 2160 |
| er500 | Continuous class-balanced label ER | 500 | 276480 / 55296 | 2160 |
| er2000 | Identical ER with 200 rather than 50 slots per class | 2000 | 276480 / 55296 | 2160 |
| mixed | Five mean-CE mixed batches per replay window | 500 | 276480 / 55296 | 2592 |
| dedicated | Four wake batches followed by one old-only batch, mean CE | 500 | 276480 / 55296 | 2592 |

Task one uses four wake-only updates/window for every continual arm.
ER uses 128 new + 32 old each step thereafter. On zero-indexed task t its
loss is (CE_new + t CE_old)/(1+t), each CE a group mean. This adapts the
strongest Phase 10B label control. With mixed, the five batches each have
128 images, in order 26,26,26,25,25 old examples and the rest wake.
Both mixed and dedicated stage the same window before training. Both
preserve the two within-stream orders. This comparison changes temporal
grouping and batch-normalization context together. It does not isolate
timing alone, establish a representation mechanism or extend the seed 71
gate. Compare dedicated only with mixed. Never rank them as compute matched
to er500 (different update counts and objective). Record actual times.

Same initialization, deterministic cuDNN, FP16 autocast with FP32 parameters
and GradScaler initial scale 1024. Nesterov SGD .9, weight decay .0005,
peak .08, Phase 12 window midpoint warmup/cosine, 32 wake-step warmup,
reset by task. Joint uses one uninterrupted curve on all 2160 updates.
Same random flip and padded crop scheme. Audit actual augmented tensors,
IDs and labels per stream, final memory, slot occupancy and replay diversity.
Replay identity can differ only for changed capacity. Hold LR constant
within each window. No probes, teacher or distillation.

## Readout and decision

Final unmasked ten-way Class-IL on 2500 development images is primary.
Report old mean, newest, per-task trajectory, masked within-pair accuracy
and predicted class histograms. Predictions into another task are a subset
of errors. Masked minus global measures recoveries under oracle task identity,
not the count of all cross-task errors. Repeated windows are not replicates.

1. Report joint minus er500 in points. If joint <90%, prioritize a separately
   budgeted schedule diagnostic before further sleep work. Joint is an
   empirical offline reference with future access, not a mathematical bound.
2. Primary paired contrast er2000 minus er500. Flag memory sensitivity only
   for >=2 points aggregate gain with old accuracy also improving. The larger
   buffer changes capacity and sampled identities, not image exposure count.
3. Secondary dedicated minus mixed. Require >=1 point aggregate gain and
   neither old nor newest dropping >1 point for a replication flag. No
   significance test or promotion here. Joint shortfall takes priority.
4. If joint reaches 90% without either flag, audit global competition and
   normalization first. Never replace a failed criterion after observing data.

## Execution and stopping

Smoke seed 972 uses two tasks, one epoch, eight batches each and 12 held
per class. Keep full batch sizes, first eight LR positions of the development
curve and the same memory and code. Require all checks, checkpoint restore
and allocated peak <3.5 GiB. Abort on a skipped step, nonfinite state/loss,
hash or count mismatch, >=85 C GPU temperature, power loss or 85 minutes
for development. No automatic retry. Preserve partial results and withhold
a decision. Store the latest task boundary per arm locally, including
optimizer, model, memory and RNG state. No large blobs in Git.
