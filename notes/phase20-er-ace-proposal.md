# Proposed Phase 20 • can asymmetric CE protect old classes without losing new ones?

**Design only.** No registration, implementation, new training or
selection on the interrupted archive diagnostic. The [Phase 19
decision](EXPERIMENT_CHECKPOINTS.md#phase-19-closure) stands. Historical
targets are absent from this comparison.

## Question and controls

Phase 19 reduced errors from earlier to newest classes while the reverse
direction and errors between earlier classes increased. An alternative
is to restrict which logits compete on incoming examples while keeping
the full competition among observed classes on replay. Can this preserve
earlier accuracy without suppressing the new pair?

Use one fresh matched pair of methods per seed. R is ordinary label-only
experience replay over observed classes. E changes **only the incoming
denominator**, following ER-ACE. Replay includes examples from the
current task once admitted, in both arms. Keep the previously audited
old-only ER6 as the project reference. The new R control is necessary
because its eligible memory and denominator differ from ER6. Even a pass
against R would leave superiority over the original ER6 untested.

| Source | Relevant choice | Proposed comparison |
|---|---|---|
| [Caccia et al., ICLR 2022, `4.3](https://arxiv.org/pdf/2104.05025) | Incoming CE on classes in the incoming minibatch, buffer CE on their union with previously seen classes. | Use that support distinction with a single mixed forward, a linear ten-way head and our multi-pass schedule. |
| [Mammoth ER-ACE at 0be9c9a, lines 51–82](https://github.com/aimagelab/mammoth/blob/0be9c9aa1e4334fa54b70ccef783d71117d48f39/models/er_ace.py#L51-L82) | In task-aware mode, first task unmasked. Later wake support includes present labels and the suffix starting at the largest seen index. Separate replay forward and full-logit replay CE. Stores incoming examples. | No label-index suffix. No future labels in either training denominator. Match BN calls and retained examples across R and E. |
| [Phase 10](../experiments/phase10_training.py#L253-L260) and [10B](../experiments/phase10_balance.py#L23-L35) | The custom mask suppressed lower-index old labels, left future labels active, drew only older pairs and scaled replay by exposure ratio in the legacy control. Newest accuracy collapsed in the earlier masked pilot. | Replay now supplies positive examples for the current pair and uses observed-class support. R and E use identical replay weights. |

This is an ER-ACE adaptation. Published scores from other training,
buffer or BN settings are outside this comparison.

## Exact loss and prediction

At step $s$, let $C_s$ be the unique labels in its 128 incoming rows,
$U_s$ all labels observed up to and including those rows, and $t$ the
number of completed tasks. Compute $U_s$ from the stream prefix, never
from later rows in the four-step window. Replay labels must already
belong to $U_s$. Define

$$
\ell_S(z,y)=\log\sum_{k\in S}\exp(z_k)-z_y,\qquad y\in S.
$$

For both arms take the same mixed logits, slice by row, cast to FP32,
mask excluded logits to negative infinity and compute mean CE. Use the
same dense 10-column operations in both arms. R sets $S=U_s$ and E
sets $S=C_s$ for wake. Both use $U_s$ for replay. For $t>0$ use

$$
L_s=\frac{\overline{\ell}_{S,\,wake}+t\,\overline{\ell}_{U_s,\,replay}}{1+t}.
$$

For $t=0$ use only the specified wake mean. A one-class support gives
zero CE and zero data derivative on those rows. Count these batches
and keep the prescribed optimizer step, including momentum and decay.
Never expand support in response to a low score. Evaluation always
uses raw ten-way argmax without a task ID. Oracle scores are diagnostics.

Writing $p^S$ for softmax normalized on $S$ and zero elsewhere, for
$z=Wh+b$ the row derivatives before averaging and weighting are

$$
\partial_{z_k}\ell_S=p_k^S-\mathbf1[k=y],\qquad
\partial_{W_k}\ell_S=(p_k^S-\mathbf1[k=y])h^\top,\qquad
\nabla_h\ell_S=W^\top(p^S-e_y).
$$

Thus an old class absent from the incoming batch receives no direct
wake-logit derivative in E. It can still move through replay, shared
features, mixed BN, decay and momentum. For the current pair $P_t$,
E's incoming bias derivatives sum to zero over that pair. The replay
contribution to the same sum equals

$$
\frac{t}{1+t}\left(\overline{p^{U_s}(P_t)}-r_t\right),
$$

where $r_t$ is the fraction of replay labels in $P_t$. An old-only
buffer makes this term nonnegative, pushing against the newest pair
under plain descent. Including already admitted current examples can
reverse the sign. This is a statement about the loss derivative, not
the realized optimizer displacement. Log the two terms and their
difference on each arm using existing logits and labels only. Preserve
task-level means, singleton counts and current-label replay counts.
No extra model forwards or derivative probes.

## Matched stream and cost

Proposed fresh seeds and fixed order, subject to a new ledger and
archive check before registration.

| Development seed | Order |
|---|---|
|91|R then E|
|92|E then R|
|93|R then E|
|94|E then R|

- Exclude mechanics smoke 991 RE, two tasks of eight steps, from the
  estimates. Recheck all IDs before registration and stop on overlap.
  No adaptive substitution. Use the original training-only split,
  47,500 candidate examples and 2,500 disjoint dev examples. Adjacent
  pairs in original order, six passes of 72 steps each. Use the frozen
  ER6 wake generator, initialization, crop and flip sequence, 32-step
  warmup, window-constant cosine with peak .08 resetting over 432
  steps, ResNet-18, fused Nesterov .9, decay .0005 and AMP.
- Reuse the unique-ID reservoir and its admission RNG with 50 slots
  per class. Admit only after the four wake steps. Snapshot every
  nonempty class at window start, including current-task slots.
  For $t>0$, use a private Python Random stream seeded by
  `11261*seed + 4099*t + 31*window`, window zero-based within task.
  Shuffle sorted eligible labels once, cycle the order to length 128,
  then draw with replacement within each requested class in that
  sequence. Slice into four contiguous replay batches of 32. The
  first window of each later task uses older classes alone. Permit
  repeated IDs across epochs. No filtering using a future wake ID.
  Use the original independent replay transform stream seeded by
  `10007*seed + 1409*t + window`.
- Match initial fingerprints, rate, ordered IDs and labels, crop RNG,
  transformed tensors, admission, eviction and slot hashes, and each
  support pair before selecting the arm-specific wake mask. Verify
  replay IDs by independent reconstruction. Both arms compute both
  support masks and the same diagnostics. One combined forward and
  backward and one training BN update per step. No teacher or target
  vectors. All further differences arise along the resulting trajectories.
- Each arm costs 432 batches of 128 followed by 1,728 batches of
  128 + 32, totaling 2,160 optimizer updates, 276,480 wake and 55,296
  replay rows. Record the split between old and current replay.
  Charge 500 × (3,072 uint8 bytes + 8 label bytes) = 1,540,000 logical
  bytes, plus indices, metadata and transient allocations. Each arm has
  60 regular evaluation forwards over 7,500 rows. Eight arms would
  require 17,280 updates, 2,211,840 wake and 442,368 replay rows, and
  60,000 evaluation rows. Report measured time and memory. Phase 19's
  roughly 20 minutes per pair is only a planning reference.

## Proposed decision before any outcomes

Each complete seed pair is one unit. Require all four in order. Primary
E−R endpoint is final unmasked ten-way development accuracy, in percentage
points. Require mean gain ≥1 pp and strictly positive changes on ≥3 seeds.
Also require mean earlier gain >0 and positive on ≥3 seeds, newest and
masked means each ≥−1 pp, no newest change below −3 pp, and each of the
first two pair means ≥−2 pp. All conditions are necessary. Failure stops
this adaptation. Report every pair effect, confusion direction, mean,
range, win count and descriptive paired t interval. No intermediate
checkpoint selection or tuning against the development set.

The proposed protection explanation additionally predicts fewer final
earlier→newest errors on average and in ≥3 seeds. If absent, reject that
interpretation even if global accuracy improves. A decrease accompanied
by newest or masked safeguard failure is insufficient for advancement.
No result here would identify a sleep effect.

Before any future implementation freeze the contract, verify synthetic
support, singleton and derivative cases, match the R path against an
explicit loss reference and run a guarded CUDA smoke. Require serial
local execution on AC, idle device before launch, unchanged power
settings, temperature below 85 °C, sampled and allocated memory below
3.5 GiB and no memory pressure. Abort on nonfinite state, skipped
update, data leak, stream mismatch or failed checkpoint audit. Preserve
failure evidence. No official test access or new run under this design.
