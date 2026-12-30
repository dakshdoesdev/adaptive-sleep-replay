# Phase 17 • replay coverage at fixed capacity

## Registration before smoke and pilot

Freeze one new development pair, seed **78**, in order **replacement**
then **cycle**. Exclude mechanics smoke 978 (two tasks, eight steps each,
12 held out per label for readout, same development partition). No
replacement seeds, exploratory sweeps, tuning, earlier checkpoint selection
or official test access. Keep failures. One independent paired seed.
The question is whether redistributing a fixed number of replay requests
over more distinct resident images per four updates helps ten-way decisions.

Reuse [Phase 16 ER6](phase16-er-replication.md) at 88b2e17. Same training-only
Split-CIFAR-10 partition (47,500 training, 250 development per class),
five pairs, six passes of 72 complete batches per task, CIFAR ResNet-18,
AMP, fused Nesterov .9, decay .0005, 32-step warmup, .08 peak and
window-constant cosine over 432 steps per task. Class-balanced loss and
per-label unique-ID reservoir as before. Per arm 2,160 updates, 276,480
wake images, 55,296 replay images in 432 replay windows (32 old per
update after task one), 500 slots (50 per class), zero probes. Score
the final unmasked ten-way model on all 2,500 development examples.
Report earlier eight classes, newest two, all five pair accuracies,
task-masked accuracy and wrong-pair counts. Do not fit on these examples.

### Only change the within-label identity draw

[BalancedMemory.draw](../experiments/phase10_training.py) shuffles the
eligible labels once per window and repeats the order to fill 128 requests.
It calls randrange separately for every identity, **with replacement**.
Keep that implementation for the control. For cycle, preserve the exact
ordered label sequence including the four contiguous 32-request slices.
For each requested class use an independent deterministic permutation
stream keyed by seed, task, window and class. Take slots without replacement,
reshuffling after each full pass. Restart all cycles at every window.
Classes and ordered pools are fixed within the draw. Admit only wake
examples after updates. Newly eligible classes enter next task. No
permutation survives an admission or reorder. The bounds below apply
within one stable window only. They do not apply across resets, even
with unchanged residents. No extra persistent slots or checkpoint RNG.
Use the original augmentation RNG by position, separate from identity RNG.

Require equal initialization, ordered wake and augmented wake hashes,
learning rates, ordered replay label hashes, augmentation RNG states,
admissions and ordered slot digests. Hash ordered replay IDs separately
from augmented tensors. Check delivered slices, historical membership and
budgets. Rebuild draws on CPU, verify hashes, checkpoint state and scores.
Report sampler call time, transient permutation and RNG storage, wall time
and peak CUDA allocation. Abort on nonfinite state, AMP skip, audit failure,
peak ≥3.5 GiB, loss of AC, GPU ≥85 °C or allocation deadline. Serial
laptop GPU only. Stop training by minute 85 in a 90-minute allocation.

### Manipulation and advancement

For each eligible class in each window, count unique identities after the
first 32 requests overall and after 128. Report repeats, exposure variance
over **all** resident slots including zeros and per-class max−min exposure.
Also report task totals across resets. Compare paired window means
descriptively. Require changed ID streams, strict increase in mean full-window
coverage, strict decrease in mean within-class exposure variance, and exact
cycle distinct counts and gaps ≤1 in every class-window. Reject a failed
manipulation or mismatched audit. Task-end unique counts alone saturate.

With valid audits and manipulation, flag **fresh paired replication only**
if cycle minus replacement gives global ≥+1.0 pp, earlier >0 pp,
newest ≥−1 pp and neither of the first two pairs below −2 pp change.
Otherwise stop this sampler variant. No gate on smoke. Windows, classes
and individual images are not independent replicates. No other training
in this allocation. This tests identity sampling, without a sleep phase.

## Fixed-pool calculation and prior work

For m requests of one class with n stable residents, a particular slot is
missed with probability (1−1/n)^m under independent uniform replacement.
Summing inclusion indicators gives expected distinct count
n[1−(1−1/n)^m]. For exposure counts X_i, define V as the average over
slots of (X_i−m/n)². Each X_i is binomial, so E[V]=(m/n)(1−1/n).
This expectation needs no independence between slots. Independent batches
of sizes b_j sampled without replacement internally would instead give
omission probability ∏_j(1−b_j/n). That is not this control.

Write m=qn+r with 0≤r<n. Complete permutations give each slot q visits,
then r distinct slots get one extra. Thus distinct count is min(m,n),
gap is 1 if r>0 and 0 otherwise, and V=(r/n)(1−r/n). Moving one visit
from a count a to b when a≥b+2 reduces the sum of squares by 2(a−b−1),
so the cycle minimizes V at fixed integer dose. Per-position marginals
remain uniform. For n=50 and m=64 the replacement expectation is 36.277
unique and V=1.2544, versus 50 and 0.2016 for cycles. These are exposure
predictions only. Identity correlations and minibatch composition change.

- [Chaudhry et al., On Tiny Episodic Memories](https://arxiv.org/pdf/1902.10486)
  compare memory update strategies including reservoir and ring buffers.
  Here admissions and class capacities stay fixed.
- [Aljundi et al., MIR](https://arxiv.org/pdf/1908.04742) select memories
  by estimated interference. This control spends no model evaluations
  on retrieval.
- [Non-Uniform Memory Sampling in Experience Replay](https://arxiv.org/pdf/2502.11305)
  varies replay probabilities with a common buffer update. This pilot
  changes dependence between draws while keeping each slot marginally
  uniform, with no search across weights. No novelty claim for reshuffling.
