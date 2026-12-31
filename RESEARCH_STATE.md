# Adaptive Sleep Replay research state

**Working paper:** When Is Replay Worth Its Cost? Evaluating Forgetting-Triggered Consolidation in Continual Learning  
**Active branch:** `research/adaptive-sleep-replay`; `main` is not the experiment branch.  
**Updated:** 31 December 2026 (IST). This file tracks evidence and decisions, not a claim of publication readiness.

[Decision roadmap](notes/RESEARCH_ROADMAP.md) · [Checkpoint ledger and reproduction](notes/EXPERIMENT_CHECKPOINTS.md)

## Current decision • Phase 20 smoke awaiting CPU verification (0/4)

[Registration](notes/phase20-registration.md) ·
[Smoke ledger](notes/EXPERIMENT_CHECKPOINTS.md#phase-20-smoke-interruption) ·
[Guarded entry point](experiments/phase20_guard.py)

Compare an ER-ACE adaptation with observed-class ER. Both draw from
the same resident classes including current examples after admission.
Only incoming CE support differs. Seeds 91–94 and all gates are frozen.
All 69 CPU tests passed, including ten new cases. Smoke 991 RE saved
both CUDA checkpoints. The guard stopped before CPU reload because
the host failed the next preflight. [Status and hashes](artifacts/phase20_ace/smoke_status.json).
Smoke remains incomplete. Seed 91 has not started. Keep the original
ER6 reference. The next action in a fresh authorized allocation is
guarded verification of those same files with `--verify 991`. Preserve
the original test stamp and checkpoints. Do not rerun the smoke.

## Phase 19 closed (4/4)

[Registration](notes/phase19-registration.md) ·
[Checkpoint ledger](notes/EXPERIMENT_CHECKPOINTS.md#phase-19-seed-90) ·
[Paired decision](artifacts/phase19_logits/complete.json)

**The shared-batch historical-logit adaptation failed. Stop this
variant and keep ordinary replacement ER6 as reference.** Across seeds
87–90 the development Class-IL means were A 43.58% and D 35.20%.
D−A was −8.38 pp with one win out of four and a descriptive paired
95% interval of −23.43 to +6.67 pp. Earlier accuracy changed by
−0.70 pp, newest by −39.10 pp and masked by −7.90 pp.

All four registered diagnostics favored D on every seed. D sent 456.5
fewer earlier images to the newest pair on average but made 369.75
more mistakes between earlier pairs and 207.25 more newest→earlier
errors. All five accuracy conditions failed. This comparison cannot
establish the cause, evaluate canonical DER++ or support a claim
about sleep. The >90% continual goal remains open.

### Archive diagnostic stopped • inconclusive

The [CPU analysis](notes/phase19-rival-contract.md) passed its archive
checks for all eight states and confirmed identical first-task targets.
The frozen memory-pressure limit stopped execution after the seed 87
check. No diagnostic aggregate was saved. [Stop evidence](artifacts/phase19_logits/rival_status.json)
and [ledger](notes/EXPERIMENT_CHECKPOINTS.md#phase-19-archive-diagnostic).
No inference about wrong rivals or changes to the Phase 19 decision.

## Phase 18 closed (4/4)

[Registration](notes/phase18-registration.md) ·
[Checkpoint audit](notes/EXPERIMENT_CHECKPOINTS.md#phase-18-closure) ·
[Complete decision](artifacts/phase18_head/complete.json) ·
[Paired intervals](artifacts/phase18_head/intervals_83_86.json)

**Stop the group-mass head projection. Keep ordinary replacement ER6
(sham A) as reference.** Across the four registered development seeds
83–86, mean ten-way Class-IL accuracy was 44.88% for A, 44.45% for
full-CE projection B and 44.90% for group-mass projection C. C gained
0.02 pp over A (descriptive 95% paired interval −1.64 to +1.68) and
0.45 pp over B (−1.72 to +2.62). Both missed +1 pp and both had
two positive seeds against a required three.

C reduced local group loss on A's frozen features against both alternatives
on every seed. Earlier group loss at the end increased by 0.03098 and
0.02273 nats respectively. Both earlier and newest accuracy floors passed.
The intervention failed the registered persistence test. The four triplets
do not establish a cause or a benefit from dedicated consolidation.

The [follow-up proposal](notes/replay-logit-persistence-proposal.md)
led to Phase 19. The >90% global continual goal remains open. The 90.28% joint reference has offline access.

## Phase 17 closed (4/4)

[Frozen replication](notes/phase17-replication.md) ·
[Four-seed audit](notes/EXPERIMENT_CHECKPOINTS.md#phase-17-closure) ·
[Complete aggregation](artifacts/phase17_replication/complete.json)

**The shuffled-cycle variant failed the frozen development gate. Stop
this variant and retain replacement ER6.** Cycles increased mean distinct
images from 95.72 to 121 per 128 requests. On fresh seeds 79–82,
global accuracy fell from 45.63% to 44.86% (−0.77 pp). Earlier classes
lost 1.6625 pp on average and declined on every seed. The newest pair
gained 2.80 pp. The second pair's mean loss of 2.50 pp also exceeded
the allowed 2 pp. These are paired development results. Pilot 78 remains
separate. The >90% global continual goal is open.

The [initial projection design](notes/phase18-head-comparison-draft.md)
was subsequently registered separately as Phase 18.

## Phase 17 pilot complete

[Registration and math](notes/phase17-coverage.md) ·
[Seed 78 results](artifacts/phase17_coverage/78/summary.json) ·
[State audit](artifacts/phase17_coverage/78/cpu.json) ·
[Reproduction](notes/EXPERIMENT_CHECKPOINTS.md#phase-17-window-coverage)

**The single development pair flagged fresh replication.** With six
passes and 500 slots, shuffled within-class draws increased mean distinct
images per 128 requests from 95.74 to 121.00. Global Class-IL rose from
44.48% to 46.24% (+1.76 pp). All five global pair accuracies improved.
Masked accuracy rose just 0.08 pp and fell on three individual pairs.
Same image and update counts. One seed cannot establish superiority or
a sleep mechanism. The >90% global continual target remains open.

The [replication proposal](notes/RESEARCH_ROADMAP.md#phase-17-replication-proposal)
led to the separate registered study above.

## Phase 16 ER500 duration replication complete (4/4)

[Protocol](notes/phase16-er-replication.md) ·
[Four-seed audit](notes/EXPERIMENT_CHECKPOINTS.md#four-seed-decision) ·
[Decision JSON](artifacts/phase16_replication/complete.json) ·
[Resource comparison](notes/RESEARCH_ROADMAP.md#duration-cost-and-benefit)

**The registered development gate passed for the longer resource track.**
On seeds 74–77, mean ten-way global accuracy rose from 44.18% to 46.98%
(+2.80 pp). Earlier pairs gained 0.9875 pp and the newest gained 10.05 pp.
The first two pairs lost 1.65 and 1.40 pp. Seed 77 alone accounts for 83
additional earlier-pair correct predictions against a total gain of 79.
The effect on older tasks varies substantially across seeds.

Twelve passes doubled wake images, old images and optimizer updates, with
a longer cosine horizon. Keep six passes as the reference budget and twelve
as a higher-cost comparator. This study did not test a sleep mechanism.
The >90% continual goal remains open. The 90.28% reference is offline joint.
No additional training, test evaluation or intervention took place
within this completed allocation.

A [CPU-only comparison](notes/frozen-head-gradients.md) on archived
training slots shows why protecting group mass can still hurt within-pair
discrimination. No memory-margin training or holdout fitting occurred.

## Phase 16 seed 73 complete

[Six versus twelve passes](notes/phase16-duration.md) with fixed ER capacity.
ER500 improved from 43.32% to 45.48% on the global development holdout
at twice the updates. Earlier pairs averaged +0.60 pp but the first two
declined. The newest pair gained 8.40 pp. The registered flag supports
fresh paired replication only. **90.28% was offline joint training.**
The >90% continual target remains open. [Endpoints](artifacts/phase16_seed73/summary.json)
and [CPU verification](artifacts/phase16_seed73/cpu.json).

Separate [frozen-model analysis](notes/pair-competition.md) bounds static
pair-offset correction of seed 72 dedicated at 47.40% on CPU. The
[constrained head proposal](notes/memory-margin-proposal.md) has only
synthetic mathematical checks. No training intervention yet.

## Phase 15 seed 72 complete

[Audited calibration](notes/EXPERIMENT_CHECKPOINTS.md#seed-72--completed-30-december-2026)
on the 2,500-image development holdout. Joint 85.92%, class-balanced ER
45.32% at 500 slots and 61.96% at 2,000. In the separate matched comparison
mixed ER reached 52.92% versus dedicated 18.00% with zero old-task accuracy.
The dedicated arm predicted only the newest pair, confirmed by CPU reload.
No >90% global Class-IL result. One development seed. No official-test decision.

**Follow-up completed in Phase 16.** Registered a 6 versus 12 pass comparison at fixed
capacity, first checking the offline recipe and then transfer to ER500.
Keep memory size separate. The dedicated flag failed. Do not promote or
retune it. [Protocol](notes/phase15-calibration.md) · [Raw summary](artifacts/phase15_seed72/summary.json).

## Matched placement development pilot

Seed 71 completed on the laptop. Grouped replay gained 1.70 points on old tasks but lost 15.80 on the newest, leaving aggregate Class-IL 1.80 points lower (47.28% versus 49.08%). No advancement under the [frozen rule](notes/matched-placement.md). One paired trajectory only. See the [research log](notes/research-log.md#matched-placement-pilot-21-december-2026-laptop-clock). Phase 14 remains stopped.

## Verified ground truth

| Experiment | Status | Decision |
|---|---|---|
| Phase 9 history | Exploratory; legacy replay ordering and compute accounting limitations | Do not present historical scores as confirmation. |
| Phase 9B/C/D | Kaggle equal-count pilot and paired development audits completed | Head-magnitude/conflict score and expensive directional score did not justify a trigger. No confirmed timing win. |
| Phase 10A/B | Two- and six-epoch train-holdout calibration completed | At 500 memory and six epochs, continuous class-balanced replay led at 46.24% global Class-IL. Latest/old: 81.60%/37.40%. Periodic 41.56%, random 42.64%, total-old-loss trigger 39.44%. One development seed, not 80–90% overall. |
| Phase 10C | Two 32-pair Kaggle T4 development trajectories completed | Early replay improved utility along training on both seeds, but equal-dose endpoint utility reversed sign. Path metrics have a temporarily unequal dose. |
| Phase 10D | Four development trajectories; 96 raw forks independently audited | Do not deploy component-drift gate. It underperformed the clock on average and had insufficient calibration for early actions. See results below. |
| Phase 11 | Four new CUDA development seeds completed; the frozen feasibility gate failed | 96 pairs; ΔSpearman +.04217 vs +.05 required, with 3/4 of seeds positive. Do not deploy or retune. |
| Phase 13A | [All four seeds](artifacts/phase13a_seed57/complete.json) verified. Reference early minus late newest +3.05 pp, negative in 1/4. Interaction −0.65 pp. | [Frozen gate](notes/phase13-momentum-protocol.md) failed. No promotion or causal interpretation. |
| Phase 14 (original AMP) | Seed 62 completed. Seed 63 was rejected after a skipped update in the seen arm. | Original screen stopped with one valid seed. The [four-seed gate](notes/phase14-centered-replay.md#frozen-decision) requires four. |
| Phase 14-FP32-v1 (laptop) | All four arms completed on seed 62. Balanced led at 45.96% global Class-IL, followed by centered at 42.36%, full logits at 39.68% and seen uncentered at 20.00%. | One valid laptop FP32 development seed. No advancement. See the [results and comparisons](notes/research-log.md#phase-14-fp32-v1-laptop-seed-62) and [audit](artifacts/phase14_fp32_v1_seed62_audit.json). |
| Phase 14-FP32-v1 (Kaggle T4) | Seed 63 completed in v2. Balanced replay led at 47.08% global Class-IL. Centering raised seen-logit replay from 16.68% to 40.28%. | One valid seed in this hardware block. The four-seed gate remains unmet. [Cloud results](notes/research-log.md#phase-14-fp32-v1-kaggle-seed-63) · [Audit](artifacts/phase14_fp32_v1_kaggle_seed63_audit.json). |
| Phase 12 | Two six-epoch development seed pairs completed and audited | Early minus late: −1.40 and +1.72 points, mean +0.16. The overnight follow-up rule failed; no official-test run or adaptive gate. |

## Phase 10D audit

24 forks each on seeds 44–47. Each fork used eight identical wake batches
and one identical 32-example replay batch per arm, at wake offset 0 vs 4.
All checkpoints were selected before looking at effects, distinct and
within their eligible grids. Source hashes match revision `8a776e9`;
partitions match across seeds. Raw loss decomposition and endpoint sign
reconstruction passed; independent refit reproduced rank/AP to 1e-10.
No official test was loaded. The [audit manifest](artifacts/phase_10d_screen/audit-summary.json)
gives exact source and artifact digests and per-seed metrics.

| Held-out seed | Clock Spearman | Total-drift Spearman | Split-drift Spearman | Split-drift AP |
|---|---:|---:|---:|---:|
| 44 | +.1513 | +.1391 | −.0765 | .6941 |
| 45 | −.1322 | −.0609 | −.0696 | .5281 |
| 46 | −.1043 | −.3157 | −.2000 | .5617 |
| 47 | +.0443 | +.0226 | +.0974 | .5652 |
| Unweighted seed mean | −.0102 | −.0537 | −.0622 | .5873 |

Mean AP for the clock was .6178. Split drift did not beat both old-loss
controls on AP on any seed. One independent calibration trajectory per
fold is insufficient at α=.10; all decisions stayed at the delayed slot.
The offline reference trajectories are not a deployed controller. Probe
overhead was 50–56 forwards per seed and used extra diagnostic images
outside the nominal 500 replay items. Do not call this exact memory matching
or a negative result about every possible replay mechanism.

## Phase 12 fixed-placement pilot

Early replay ended with higher old-class accuracy on both seeds (+3.20 and
+4.05 points) and lower mean forgetting (−14.95 and −5.65 points). It also
ended with lower newest-task accuracy (−19.80 and −7.60 points), offsetting
the retention gains. The final global effect changed sign across seeds.
These are two development trajectories, not a stable effect or an adaptive
policy result. All locked counts and applicable hash checks passed.
See the [result and interpretation](notes/research-log.md#2026-12-03--phase-12-fixed-placement-pilot)
and [audit](artifacts/phase_12_fixed_placement/audit-summary.json).

A [post-hoc error audit](notes/phase12-newest-task-errors.md) shows that most
of the newest-task penalty occurred when the shared classifier preferred an
older label. Restricting prediction to the newest pair shrank the early-minus-late
gap from −19.80 to −4.20 points on seed 52 and from −7.60 to +0.60 on seed 53.
This is a task-aware diagnostic, not a performance result.

**Open:** Which aspects of real applied parameter movement, optimizer state,
or normalization make equal-dose timing matter? Is the effect predictable
beyond training age, and does it survive a stronger recipe? Does sleeping
earlier buy practically useful earlier retention at a terminal cost?
The last question is about learning curves, not biology.

**Next action.** Follow the [predeclared decision sequence](notes/RESEARCH_ROADMAP.md#decision-sequence).
Preserve negative screens. Do not fit another trigger on their outcomes.
The [methods follow-up](notes/asr-methods-after-phase12.md) describes historical
cross-group errors. No official-test access or paper submission is implied.

[Research log](notes/research-log.md) · [Literature matrix](notes/asr-literature-matrix.md) · [Reviewer challenges](notes/asr-reviewer-objections.md).
