# Phase 20 • registered matched ER-ACE adaptation

Freeze the [proposal](phase20-er-ace-proposal.md) at 67e6175,
SHA-256 `bd84a37ed33b12e99e1a6efb5a415bf275d33c131be6304e31d1d6a08930bab8`,
before implementation or readout. The interrupted Phase 19 diagnostic
remains inconclusive. No archived logit targets enter this study.

| Independent development seed | Order |
|---|---|
|91|RE|
|92|ER|
|93|RE|
|94|ER|

No prior use found in the checked research ledger, JSON seed fields,
tracked artifacts or local experiment directories. First allocation
permits at most 91 RE after synthetic regressions and CUDA mechanics
smoke 991 RE. Smoke uses two tasks, eight updates each and 12 held
images per class. Exclude it from all decisions. No substitution, new
variant, restart, selective checkpoint or outcome-conditioned extension.

## What changes

[Caccia et al., ICLR 2022, section 4.3](https://arxiv.org/pdf/2104.05025)
restrict incoming CE to present labels and buffer CE to their union
with previously seen classes. The [pinned Mammoth code](https://github.com/aimagelab/mammoth/blob/0be9c9aa1e4334fa54b70ccef783d71117d48f39/models/er_ace.py#L51-L82)
also admits a label-index suffix on later incoming batches, leaves the
first task unmasked in task-aware mode and uses a separate replay
forward. Our E adopts the paper's support sets with one mixed BN
forward, class weights and a multi-pass stream. R is a fresh matched
observed-class ER control. Both arms admit current-task replay after
window closure. This differs from the Phase 10 mask with future logits
and older-only replay. The older-only ER6 remains a separate reference.

At step s, C contains only the labels in the current 128 wake rows.
U is the running union through s inclusive. Never infer either from
task index, maximum label, the other steps in a window or future data.
R wake support is U, E wake support C. Both replay supports are U.
Build both masks at each step. Excluded logits are negative infinity
after conversion to FP32. Use dense ten-column mean CE. A singleton
has zero data derivative and keeps the scheduled optimizer update.
At zero-based task t use (wake CE + t × replay CE)/(1+t) and omit
replay altogether for t=0. Evaluation always uses all ten logits.

For a row, differentiating the restricted log partition gives
$p^S_k-\mathbf1[k=y]$ on S and zero outside. Let P be the current
pair. Its identity is used only for monitoring. Summing its bias
derivatives gives

$$
g_w=\frac{\overline{p^S(P)}-1}{1+t},\qquad
g_r=\frac{t}{1+t}\left(\overline{p^U(P)}-r\right).
$$

Here r is the replay fraction from P. The bars are separate batch
means. On E, C lies inside P and $g_w=0$. Without current replay
$g_r$ cannot be negative. Current replay can reverse this sign.
Record probability mass, r, both weighted terms and their sum per
task from the existing logits. Use detached FP64 reductions on the
FP32 loss inputs, no second backward or extra forward. Check against
the sum of the ten-component bias derivative restricted to P in
both arms. These describe the data loss before AMP rounding, decay,
momentum and optimizer scaling. They do not determine the model step.

## Matching and budget

Use the unchanged ER6 training-only CIFAR-10 split (47,500 candidates,
2,500 dev), ResNet-18, adjacent pairs in order, six passes with 72 full
steps per pass, fused Nesterov .9, weight decay .0005, AMP scale 1024,
peak .08, 32-step warmup and window-constant 432-step reset cosine.
Use the original wake generator and positional augmentation stream.
A four-step slab may be transformed in advance by position only. Never
inspect any later wake label for sampling, support or training at s.
Commit admissions over unique IDs after the fourth update. Draw all
128 replay IDs first, from every nonempty class in the window-start
snapshot using the exact proposal RNG and class cycle. No future-ID
filter. Slice into 32 per step. The first window of a later task is
older-only. Keep a per-class 50-slot reservoir, no logit cache.

Require matching initial fingerprint, IDs, labels, ordered augmented
inputs, RNG states, rates, support history, admissions, evictions and
slot digests. Reconstruct draws and support from prefixes independently.
Record current and older replay counts and singleton frequencies. Each
arm has 2,160 training forwards, BN updates, backwards and steps,
276,480 wake rows, 55,296 replay rows, 60 development forwards on 7,500
rows and a 1,540,000-byte logical image and label budget at capacity.
Measure timings and peak allocations. Keep local model, optimizer, RNG
and reservoir snapshots. Verify final CPU reloads and report count
differences separately. Use registered CUDA scores for decisions.

## Locked decision

One complete seed pair is one unit. Use E minus R at the final task.
Only four valid pairs in canonical order may advance. Require **all**
of the following on unmasked ten-way Class-IL unless marked masked.

- Mean global gain ≥1 pp and strictly positive on at least three seeds.
- Mean earlier gain >0 and strictly positive on at least three seeds.
- Mean newest and oracle-masked gains each ≥−1 pp.
- No single newest change below −3 pp.
- Each of the first two pairs' mean global changes ≥−2 pp.

Report counts, per-pair accuracy and errors, all confusion directions,
signs, ranges and descriptive paired 95% t intervals from two seeds.
Ties are not wins. Separately, the protection interpretation requires
fewer earlier→newest errors on average and on at least three seeds.
Failure of that prediction rejects the interpretation independently
of the accuracy criteria. Stop the adaptation on failed advancement.
No claim of canonical ER-ACE performance, superiority over older-only
ER6 or dedicated consolidation.

## Safety

Before heavy testing or GPU use require 60 continuous seconds with
at least 4 GiB available host memory, full memory PSI avg10 <0.2%,
AC online and an idle GPU. On failure keep to source and static checks
for the allocation. One serial job. Stop at full PSI avg10 ≥1%, AC loss,
GPU temperature ≥85 °C, sampled or allocated GPU memory ≥3.5 GiB,
nonfinite, skip, leak or failed audit. Preserve incomplete artifacts.
No changes to applications, power or system settings. Require prior
CPU regressions and valid smoke before any full pair. Use the slower
of smoke training pace and previous matched ER6 pace, add 20% and
120 seconds for startup and verification, and require sufficient
remaining time. Limit the allocation to 90 minutes and training to
minute 85. No official test, paid resources or alternate accounts.
