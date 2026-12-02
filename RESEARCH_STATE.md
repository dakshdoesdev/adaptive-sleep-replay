# Adaptive Sleep Replay research state

**Working paper:** When Is Replay Worth Its Cost? Evaluating Forgetting-Triggered Consolidation in Continual Learning  
**Active branch:** `research/adaptive-sleep-replay`; `main` is not the experiment branch.  
**Updated:** 3 December 2026 (IST). This file tracks evidence and decisions, not a claim of publication readiness.

## Verified ground truth

| Experiment | Status | Decision |
|---|---|---|
| Phase 9 history | Exploratory; legacy replay ordering and compute accounting limitations | Do not present historical scores as confirmation. |
| Phase 9B/C/D | Kaggle equal-count pilot and paired development audits completed | Head-magnitude/conflict score and expensive directional score did not justify a trigger. No confirmed timing win. |
| Phase 10A/B | Two- and six-epoch train-holdout calibration completed | At 500 memory and six epochs, continuous class-balanced replay led at 46.24% global Class-IL. Latest/old: 81.60%/37.40%. Periodic 41.56%, random 42.64%, total-old-loss trigger 39.44%. One development seed, not 80–90% overall. |
| Phase 10C | Two 32-pair Kaggle T4 development trajectories completed | Early replay improved utility along training on both seeds, but equal-dose endpoint utility reversed sign. Path metrics have a temporarily unequal dose. |
| Phase 10D | Four development trajectories; 96 raw forks independently audited | Do not deploy component-drift gate. It underperformed the clock on average and had insufficient calibration for early actions. See results below. |
| Phase 11 | Four new CUDA development seeds completed; the frozen feasibility gate failed | 96 pairs; ΔSpearman +.04217 vs +.05 required, with 3/4 of seeds positive. Do not deploy or retune. |
| Phase 12 | Registered; real CUDA mechanics passed; six-epoch GPU pilot running | Sequential seeds 52–53, early offset 0 vs late offset 3, no monitoring, matched window LR. No full result yet. |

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

**Open:** Which aspects of real applied parameter movement, optimizer state,
or normalization make equal-dose timing matter? Is the effect predictable
beyond training age, and does it survive a stronger recipe? Does sleeping
earlier buy practically useful earlier retention at a terminal cost?
The last question is about learning curves, not biology.

**Next:** Review [Phase 12 fixed-placement controls](notes/phase12-fixed-replay-placement.md).
The stronger-backbone, end-to-end policy experiment is separate from the diagnostic. No official evaluation cohort or paper-level performance
claim is locked yet. Verify access to university GPU before counting it;
use only bounded available local/free Kaggle compute.

[Research log](notes/research-log.md) · [Literature matrix](notes/asr-literature-matrix.md) · [Reviewer challenges](notes/asr-reviewer-objections.md).
