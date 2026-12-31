# Adaptive Sleep Replay • Research roadmap

[Evidence ledger](EXPERIMENT_CHECKPOINTS.md) · [Live state](../RESEARCH_STATE.md) · [Chronological log](research-log.md)

## Question and target

Can a dedicated interval for replay or representation consolidation improve
ten-way decisions on earlier tasks **without wiping out the newest pair**,
at the same image, update, memory and monitoring budgets as an interleaved
learner? First establish how much performance is available with this training
recipe and how much changes with access to old examples. Do not build a
controller around a penalty that failed to replicate.

The aspiration is **strictly above 90% final global Class-IL**. On the fixed
development holdout that requires at least 2,251 correct out of 2,500. This is
a research target, not a stopping rule for hunting seeds. Keep the reference
track fixed at five adjacent Split-CIFAR-10 pairs, 500 retained images,
CIFAR ResNet-18 from scratch, six passes per task and no task ID at inference.
Record changed training durations as separate resource tracks. A new benchmark,
larger memory, pretrained model or a best intermediate score cannot close this
target. Any later confirmation needs a separate freeze, seed list, complete
run disclosure, seed-level uncertainty and authorization before test access.

| Readout | Information allowed | Interpretation |
|---|---|---|
| Global Class-IL | Argmax over **all ten** logits, even at early checkpoints | Primary final mean of five equally sized task accuracies. Old is mean of first four. Newest is pair five. |
| Task-masked | True pair given at inference | Within-pair discrimination diagnostic. Count global predictions outside the true pair separately. Masking can recover only a subset of these errors. |
| Joint | All ten classes available during training, same wake multiplicities reshuffled | Empirical offline reference for training quality. Future access and a single LR curve prevent a causal estimate of forgetting. No replay. It need not upper-bound every continual result. |
| Mean forgetting | Mean earlier peak minus terminal accuracy on earlier tasks | Interpret alongside absolute accuracy. Poor acquisition can make forgetting look small. |
| Representation | Frozen feature assessment with a separately specified probe and data budget | No current accuracy contrast alone identifies feature preservation. Training a probe on all historical data changes access. |

## What the evidence rules out

- [Phase 10A](../artifacts/phase_10_dev42_two_epoch_m500/summary.json)
  obtained 72.36% joint versus 18.92% custom masked replay in two epochs.
  [Phase 10B](../artifacts/phase_10b_dev42_two_epoch_m500/summary.json)
  reached 35.96% with unmasked group balancing and
  [46.24% at six epochs](../artifacts/phase_10b_dev42_six_epoch_m500/summary.json)
  on the same development seed. This motivates both schedule and
  old/new weighting controls. It provides no reliable effect size across seeds.
- [Phase 12](phase12-fixed-replay-placement.md) gave opposite aggregate
  timing signs across two seeds. [Phase 13A](../artifacts/phase13a_seed57/complete.json)
  then failed its reference penalty and optimizer interaction criteria.
  No promotion. Batch composition, learning rate and normalization can
  modify outcomes without implying a causal momentum explanation.
- [Phase 14](phase14-centered-replay.md) stopped after an AMP skip.
  Two separate hardware blocks of the FP32 amendment did not establish a
  centered-replay advantage. [Seed 71](matched-placement.md) found a 1.70 pp
  old gain alongside a 15.80 pp newest loss from grouping separate replay
  updates. No advancement. Preserve these failures when planning new controls.

## Comparison matrix

| Primary work | What it tests | What must be matched here |
|---|---|---|
| [Chaudhry et al., On Tiny Episodic Memories, §3](https://arxiv.org/pdf/1902.10486) | ER learns directly from incoming and memory examples. | Report task access, draw policy, passes, ratio, weighting and memory. Our balanced ER changes the group weights and uses a stratified reservoir. |
| [Caccia et al., ER-ACE, §4.3](https://arxiv.org/pdf/2104.05025) | Constrains competing labels for incoming samples while retaining a broader replay objective. | Online assumptions and mask semantics matter. The Phase 10 custom mask is a diagnostic. A reference reproduction must pin the original label support and stream. |
| [Buzzega et al., DER++, §4 and Table 2](https://arxiv.org/html/2004.07211v2) | Historical logits plus supervised replay. At 500 slots, Sequential CIFAR-10 reports 72.70% Class-IL and 93.88% Task-IL. ER is 57.74% Class-IL, joint 92.20%. | The paper uses 50 epochs for Sequential CIFAR-10. Its evaluation, training and replay access differ from this six-epoch development block. Neither 93.88 nor 92.20 is a 500-slot ten-way continual result. |
| [Pham et al., Continual Normalization, ICLR 2022](https://arxiv.org/pdf/2203.16102) | Running normalization statistics in a nonstationary stream can hurt earlier tasks. | Measure running-stat changes separately, retain original weights and count every recalibration forward. BN is a candidate explanation, not established here. |
| [Harun et al., SIESTA, TMLR 2023](https://arxiv.org/pdf/2303.10725) | Low-cost wake updates and restricted consolidation with indexed latent rehearsal. | Its base training, model, access and stored features differ. Count encoder work and latent bytes. A raw-image replay-only step does not reproduce SIESTA. |

## Decision sequence

1. **Calibration.** [Frozen Phase 15](phase15-calibration.md) uses one seed
   and three separate questions. Joint versus er500 estimates recipe
   headroom. er2000 versus er500 tests capacity at equal replay dose.
   Dedicated versus mixed matches 128-image update sizes, 2,592 updates,
   331,776 total exposures, within-stream order, labels and 500 slots.
   Its 512-image staging window is shared transient storage. It changes BN
   context and grouping. It is distinct from seed 71's alternating pure
   updates and from the 2,160-update continuous class-balanced pair.
2. **If six-epoch joint is below 90%.** First test duration, holding memory
   and objective fixed. Proposal only: predeclare fresh paired seeds and
   compare 6 versus 12 passes separately for joint and er500. Reuse the
   first six epoch permutations, peak LR and fixed 32-step warmup. Stretch
   cosine decay to the new horizon. This is a training-budget intervention
   including LR duration. Twelve passes cost 4,320 updates and 552,960
   wake exposures, plus 110,592 old images for er500. Compare endpoint
   and equal-update checkpoints, and log duration, energy where measured,
   memory and per-task acquisition. Never present extra work as free.
3. **If joint is strong.** A memory flag (≥2 pp aggregate and old gain)
   motivates a fixed-500 diversity control: compare replacement versus
   per-class shuffled cycles with identical label schedule and draw count.
   Measure coverage and multiplicity. Changing capacity alone cannot
   distinguish diversity from additional storage. Without a memory flag,
   inspect cross-task errors and BN before changing the loss.
4. **Representation intervention only after calibration.** A grouping flag
   (≥1 pp overall with neither old nor newest down >1 pp) can nominate a
   fresh replication. For a subsequent mechanism study freeze a common
   wake checkpoint and compare equal-cost label-only and feature-target
   consolidation using the same rehearsal IDs. Match stored features or
   charge a teacher forward in both controls. Keep BN policy, optimizer
   updates and evaluation time fixed. Require predeclared independent seeds,
   old/new safeguards and a common already-budgeted wake suffix before
   interpreting persistence. No controller or official test triggered by a pilot.

## Future DER++ control • proposal only

Pin [Mammoth derpp.py lines 30–52](https://github.com/aimagelab/mammoth/blob/0be9c9aa1e4334fa54b70ccef783d71117d48f39/models/derpp.py#L30-L52)
and [buffer allocation](https://github.com/aimagelab/mammoth/blob/0be9c9aa1e4334fa54b70ccef783d71117d48f39/utils/buffer.py#L365-L370).
Separate a canonical baseline reproduction from a matched scheduling study.

- **Reference implementation.** For U updates, K with nonempty memory,
  count U current forwards, K logit-MSE replay forwards and K separate
  label-CE replay forwards. Each eligible update takes two independent
  samples that may overlap, then one combined backward and one optimizer
  step. Log actual examples in both draws, including short warm-up draws.
  Total replay is the sum of both batch lengths over K, typically 2Kb.
  Record alpha, beta, transforms, insertion time and reservoir policy.
  The canonical memory can be used within task one. Do not assume K=1728.
- **Matched schedule adaptation.** At our old-only access points K=1,728,
  two full draws of 16 cost 55,296 replay exposures across 3,456 replay
  forwards, plus 276,480 wake exposures in 2,160 wake forwards. Two draws
  of 32 would double replay. A fair schedule control must match both forwards
  and targets, LR and update counts. The eligible pool must contain at least
  16 examples. A shared single replay batch for both losses is an **adaptation**,
  even at equal image count. Record forward sizes, BN updates, optimizer
  steps, wall time with synchronization, peak VRAM, storage and source hashes.
- **Payload.** For 500 CIFAR images stored as FP32, int64 labels and ten
  FP32 logits, nominal tensor bytes are 500 × (12,288 + 8 + 40) = 6,168,000.
  With uint8 images that is 1,560,000 versus label-only 1,540,000 bytes.
  Logits alone add 20,000 bytes. Measure actual allocations and separate
  reservoir bookkeeping, transient tensors, optimizer and any teacher.
  An index into a full training cache still incurs the logical image charge.
  Report both equal-slot and equal-byte controls. Do not call unequal
  payloads memory matched.

## Decision after seed 72

[Checkpoint ledger and CPU cross-check](EXPERIMENT_CHECKPOINTS.md#seed-72--completed-30-december-2026).
The 85.92% offline result activates the duration branch. The capacity flag
also fired (+16.64 pp), but changing both factors together would confound
them. Hold memory at 500. The dedicated recipe failed, with every prediction
in the newest pair. Do not retune its timing or treat oracle masks as a fix.

**Next proposed comparison, not launched.** Before spending compute, register
a fresh seed set and budget for the 6/12-pass contrast above. Keep the
fixed development split and reset schedule for ER. Record global Class-IL,
per-pair acquisition, old/new accuracy, predicted-label counts and masked
diagnostics at both terminal budgets. Use the joint result to check whether
more training helps the base learner, and the paired ER difference to check
transfer to the continual setting. Report both costs. If joint improves but
old-task performance does not, investigate fixed-capacity coverage and
cross-task competition separately before investing in learned triggers.
The one-seed pilot is complete. The duration comparison has not started.

## Mathematics and follow-up controls

The [frozen-logit analysis](pair-competition.md) separates conditional
within-pair CE from negative log probability mass of the true pair.
Its deterministic error identity and disjoint contradiction certificate
bound what bias correction could repair. In the seed 72 dedicated model
the CPU static-offset ceiling is 47.40%, tighter than the 72.48% masked
ceiling. For mixed these are 71.80% and 85.00%, and for ER2000 they are
74.92% and 88.08% on CPU (88.04% masked under registered CUDA). These
are bounds on the particular frozen predictions, not general architecture
limits. Do not infer that adjusting group biases attains either ceiling.

The [memory constraint proposal](memory-margin-proposal.md) contrasts the
group-mass gradient with ordinary memory CE under the same head projection.
It includes Kim et al., BiC, ER-ACE, SS-IL, GEM, A-GEM and gradient-balancing
prior art, a local remainder bound, sham computation, tensor and gradient
budgets and failure rules. Five synthetic CPU checks cover the identities
and constrained step. No adaptive parameter has been fitted to the holdout.
This proposal has no empirical efficacy evidence. It remains separate
from the [registered duration comparison](phase16-duration.md).

## Decision after seed 73

[Duration result and per-pair ledger](EXPERIMENT_CHECKPOINTS.md#seed-73--duration-pilot-complete-30-december-2026).
Joint increased from 87.20% to 90.28%. ER500 increased from 43.32% to
45.48% at twice the updates, including more replay. The predeclared ER
replication flag passed. The first two pairs worsened, and the cross-task
error total was unchanged. Avoid a claim of broad retention improvement.

Next, register a fresh paired ER-only replication of the same two schedules
before attributing value to duration. Keep all endpoints and adverse pair
effects. Do not combine the extra-duration condition with a memory change
or the proposed projection. If the signal does not replicate, prioritize
the fixed-capacity sampling control. The >90% global continual goal remains
open. No more seeds were launched in this block.

## ER500 replication and a constraint diagnostic

The [registered replication](phase16-er-replication.md) isolates the
**resource decision** using four fresh paired seeds. The extra passes
double wake images, old images and updates and stretch the per-task cosine.
The first two pairs have explicit safeguards. The previous pilot remains
outside this gate. The four registered seeds are now complete. See the
[cost comparison](#duration-cost-and-benefit) below.

The [frozen head calculation](frozen-head-gradients.md) compares group,
within-pair and full CE gradients on identical archived training images.
For all three seed 72 models the pooled group and full CE gradients each
conflict with the newest-memory proxy. The within-pair gradient changes
sign across models and pairs. A group constraint can permit within-pair
and full-loss deterioration, even infinitesimally. The converse failure
also occurs. This limits what a group-only alternative to A-GEM can
guarantee. Any later comparison must track both components and include
the full CE control under equal head-gradient budgets. No projection
was trained or selected.

## Duration cost and benefit

The [four-seed result](EXPERIMENT_CHECKPOINTS.md#four-seed-decision)
passed every frozen safeguard. Costs and accuracy below are per trajectory,
averaged equally over seeds 74–77. The runner's block timers include
training and evaluation and exclude subsequent checkpoint writes and
restores. Full paired internal time averaged 1,782.63 seconds.

| ER500 measure | 6 passes | 12 passes | Difference |
|---|---:|---:|---:|
| Wake images |276,480|552,960|+276,480|
| Replay images |55,296|110,592|+55,296|
| Optimizer steps |2,160|4,320|+2,160|
| Sum of block timers, seconds |592.37|1,183.75|+591.38|
| Global Class-IL % |44.18|46.98|+2.80 pp|
| Earlier % |34.8375|35.8250|+0.9875 pp|
| Newest % |81.55|91.60|+10.05 pp|
| Task-masked % |80.84|84.86|+4.02 pp|
| Wrong-pair decisions / 2,500 |1,264|1,240.5|−23.5|

The extra 331,776 image presentations bought 70 additional correct
predictions per 2,500 on average. Of these, 50.25 came from the newest
pair. The earliest two pairs fell from 29.70% and 23.10% to 28.05% and
21.70%. Earlier accuracy improved by one image on each of 74 and 76,
lost six on 75 and gained 83 on 77. Median earlier gain was +0.05 pp.
Only 77 exceeded +2 pp globally. The full mean passed the rule, but a
broad retention claim would be weak. The first two means cleared their
floors by just 0.35 and 0.60 pp.

Keep six passes as the standard budget. Twelve passes supply a measured
higher-cost comparator with the same capacity. They do not establish that
additional replay, additional wake training or the changed cosine horizon
individually caused the improvement. Further duration escalation would
spend more compute without isolating the earlier-pair problem.

### Phase 17 sampling question

Can the six-pass budget reach more distinct stored examples per window?
All four short arms already used every eligible old slot somewhere in
each task (100, 200, 300, 400). A whole-task distinct count therefore
cannot diagnose concentration. In the current sampler, a label requested
k times in a window has expected distinct count 50 × (1 − (49/50)^k)
by summing inclusion probabilities over its 50 slots. At the first old
task each of two labels has 64 requests per four-update window, giving
about 36.28 distinct slots per label in expectation.

A separate proposal would compare ordinary replacement draws against
fresh per-label random permutations within each window, reshuffling after
50 draws. Reuse the exact ordered label requests and reservoir admissions.
Only identity choice changes. Match initialization, wake stream, crop RNG
by position, objective, LR, 500 slots, 55,296 replay images, 2,160 updates
and 276,480 wake images. Track transient sampler bytes and time in both
arms. Audit distinct IDs and repeat counts per window, global and earlier
accuracy, all pair losses and newest accuracy. Freeze new paired seeds,
decision criteria and failure rules before any trial. No combined duration,
loss, sleep or projection change. The [pilot registration](phase17-coverage.md) fixed this comparison before training.

## Phase 17 replication proposal

The [pilot audit](EXPERIMENT_CHECKPOINTS.md#phase-17-window-coverage)
shows a real change in exposure. Shuffled cycles removed 10,911 repeats
within windows while preserving the replay count and label order.
Of 2,500 decisions, 44 more were globally correct. Masked correct
counts rose by two. The count correct within the true pair but defeated
globally fell from 930 to 888. This is an exact difference of counts.
It does not identify which examples changed or prove that exposure
variance caused the gain. Sampling also changes within-batch correlations.

Proposal only. Freeze four fresh paired seeds (candidate 79–82) before
any replication, exclude 78, and alternate which arm runs first by
canonical seed index. Keep the ER6 inputs, 500-slot admissions, two
sampling rules, label slices, augmentations by position, exposure and
checkpoint checks fixed. Verify the same coverage manipulation on each
seed. Retain all endpoints and costs, including adverse masked changes.
A possible resource-neutral follow-up criterion is mean global gain
≥1 pp, mean earlier gain >0 and both positive in ≥3/4 pairs of runs,
mean newest ≥−1 pp with no seed below −3 pp, and neither first nor second
pair below −2 pp on average. Require all four audited pairs and register
the exact rule before any new outcomes. Do not pool with duration, tune
on the holdout or introduce a sleep phase. No follow-up was launched.

### Registered follow-up • three of four

The [frozen protocol](phase17-replication.md) supersedes the proposal.
Seeds 79–81 each produced the intended sampler change. Earlier accuracy
fell on each seed and newest accuracy rose. In raw counts across the
three paired evaluations, 63 fewer earlier predictions and 38 more newest
predictions were correct, for a net loss of 25. The [partial ledger](EXPERIMENT_CHECKPOINTS.md#phase-17-replication)
reports uncertainty and all adverse pairs. The direction on earlier
classes differs from pilot 78. Keep the pilot outside all replication
estimates. The last pair was reserved for a separate allocation, now closed below.

## Phase 17 closure and next question

The [complete study](EXPERIMENT_CHECKPOINTS.md#phase-17-closure)
failed on global mean and signs, earlier mean and signs, and pair two.
Stop the shuffled-window variant. Retain ordinary replacement ER6.
Across seeds 79–82 the change was −133 correct on earlier examples and
+56 on newest examples. All four earlier pair means fell. Task-masked
accuracy changed by just +0.08 pp, while wrong-pair predictions rose
by 24.25 per seed. This descriptive pattern motivates measuring
competition directly. It cannot identify the cause of the losses.

The [next protocol draft](phase18-head-comparison-draft.md) keeps the
reference sampler, training duration and objective fixed. Compare a sham,
a full-memory-CE projected head and a group-mass projected head. Every
arm computes all three candidate readouts on identical detached rows
within its own step. Use the sham trajectory for the paired local test.
This separates a finite-step failure at fixed features from a failure
to transfer to terminal global accuracy. Require both tests to advance.
The design preceded any projection training. The subsequent registration
and first result are recorded below.

## Phase 18 • matched head projections

[Locked procedure](phase18-registration.md) · [First triplet](EXPERIMENT_CHECKPOINTS.md#phase-18-head-comparison)

### First allocation

The seed 83 local calculation and the terminal readout answer different
questions. On the ordinary trajectory, using the same features, optimizer
proposal and old images, the group-mass candidate had the lowest mean
post-step group loss. On its separately trained trajectory it finished
below ordinary ER6 in global accuracy and above it in earlier group loss.
Later feature drift, memory representativeness and finite-step curvature
are all plausible limitations. This single comparison cannot identify
which mattered. Even on frozen rows, 289 of 1,441 group-feasible rounded
C candidates on A increased group loss relative to the pre-step head.

Keep all steps in the endpoint, including inactive projections, and retain
all adverse readouts. Collect remaining registered triplets without changing
the protocol before any decision. This tests a head correction at fixed
replay cost. It does not test dedicated consolidation or establish that
the continual accuracy target has been reached.

### Phase 18 after three seeds

[Interim record](EXPERIMENT_CHECKPOINTS.md#phase-18-second-allocation).
The C candidate produced smaller group loss locally on the same frozen
rows than both alternatives for each seed. C's final global change
against A was −0.96, −0.76 and +1.16 pp. Against B it was +1.76, −0.12
and −1.20 pp. The wins occurred on different seeds. On 85, for example,
C beat A in global accuracy despite higher earlier group loss. Neither
group loss nor the local candidate ranking alone identifies a useful
training intervention. The required positive counts are unreachable.
Preserve 86 CBA to complete the planned record after fresh preflight.

### Phase 18 closed after seed 86

[Complete audit](EXPERIMENT_CHECKPOINTS.md#phase-18-closure). The fourth
triplet favored C globally over both controls. The complete result still
failed both persistence comparisons. C gained 0.02 pp over A and 0.45
over B with 2/4 positive seeds each. Final earlier group loss increased
against both alternatives despite a consistently favorable local sign.
Keep ordinary ER6. Do not modify the projection or extend the sequence.

**Next question.** C and A averaged the same number of wrong-pair errors,
yet C sent more earlier examples to the newest pair on every seed.
Local within-pair loss also increased. Can a historical target applied
through the whole network preserve earlier margins through later tasks?
The [matched replay proposal](replay-logit-persistence-proposal.md)
distinguishes stability on replayed images from transfer to unseen
examples under equal forward, update and storage budgets. It is a design
for a stronger ordinary baseline. No new seed is authorized by this note.

## Phase 19 • registered historical replay targets

[Protocol](phase19-registration.md) · [Seed 87 audit](EXPERIMENT_CHECKPOINTS.md#phase-19-seed-87)

The first pair showed why all three questions matter. On earlier
residents, D was closer to its own admission targets. On disjoint earlier
development images, the newest-margin decline was smaller and 414 fewer
predictions went to the newest pair. Yet D made 254 more errors between
earlier pairs and 77 more newest→earlier errors. Wrong-class predictions
inside a correctly selected pair increased by 75. The result was just
eight more correct predictions overall. Masked accuracy declined on
each pair.

D also started with smaller margins and more incorrect historical
targets. Both facts limit interpretation of the distance and change
metrics. Retain absolute acquisition and final margins alongside changes.
Do not alter the target rule. Complete the remaining registered order
in future allocations before applying any four-seed decision. Keep
ordinary ER6 as reference. No conclusion about sleep follows.

### After seed 88

All four directional diagnostics favored D on both seeds, including
fewer earlier→newest errors. On 88, D sent 430 of 500 newest images to
earlier pairs. The masked decrease and frequent wrong historical targets
deserve attention alongside margin drift. Keep the protocol fixed and
defer any decision to the complete sample.

### After seed 89

The first three pairs all favored D on the four diagnostic advantages,
yet global accuracy averaged 10.52 pp below A. Better preservation of a
newest-competitor margin can coexist with poorer discrimination among
earlier classes. Complete 90 DA unchanged before deciding the study.

### After seed 90

**Closed, failed.** [Four-pair audit](EXPERIMENT_CHECKPOINTS.md#phase-19-closure).
Historical-logit targets preserved the measured margin against the
newest classes while within-pair margin development deteriorated.
Newest and masked accuracy declined on all four seeds. Keep ER6.
The result applies to this matched shared-batch adaptation and does
not decide canonical DER++ performance or a sleep mechanism.

### Proposed archive diagnostic

[Historical target quality](phase19-target-quality-diagnostic.md).
Check the same wrong rival under A and D, beginning with first-task
images whose targets are identical. Separate raw scale changes from
normalized margins and assess class-level error patterns on disjoint
development images. This is a read-only proposal. It would require 232
CPU forwards and zero updates. No additional training or post hoc gate.

### Archive diagnostic status and prospective baseline

The [CPU stop](EXPERIMENT_CHECKPOINTS.md#phase-19-archive-diagnostic)
leaves the wrong-rival question unanswered. The existing Phase 19
decision stands. There is no completed diagnostic estimate.

[Proposed observed-class ER versus ER-ACE](phase20-er-ace-proposal.md).
The question is whether restricting only incoming competition helps
older images while retaining enough supervised pressure for current
classes. Both arms would draw the same replay rows from a reservoir
that can include the current pair after admission. The proposal derives
the bias direction, fixes denominator support and distinguishes the
published rule, Mammoth implementation and earlier custom mask.

### Phase 20 registered • CPU verification pending

[Registration](phase20-registration.md) at 1246fff fixes four pairs
and the separate earlier→newest error prediction. E restricts wake
competition to labels in the current batch. R uses the observed prefix.
Both use observed-class replay. A protection result requires fewer
earlier→newest errors on average and on at least three seeds. A global
gain alone cannot satisfy the old, new, masked and early-pair gates.

After the first [host stop](EXPERIMENT_CHECKPOINTS.md#phase-20-preflight),
a fresh allocation passed regression and ran both CUDA smoke arms.
[The post-run preflight stopped CPU verification](EXPERIMENT_CHECKPOINTS.md#phase-20-smoke-interruption).
In a fresh allocation verify the saved 991 states through the guard.
Only a verified smoke and adequate time and resources can permit 91 RE.
No repeat of smoke or extra seed.
This comparison cannot establish an advantage over older-only ER6,
canonical ER-ACE performance or a benefit of sleep.
