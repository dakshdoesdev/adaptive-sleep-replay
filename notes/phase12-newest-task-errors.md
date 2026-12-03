# Phase 12 follow-up: Where did the newest-task errors go?

This is a post-hoc audit of the saved Phase 12 development predictions, not
a fresh experiment. For each final newest-task image, compare global accuracy
to accuracy restricted to the two true-task logits. The difference counts
predictions that were correct within the new pair but lost to an old class,
using the same model and images. The restricted score uses task identity and
is a diagnostic only.

| Seed | Early minus late, global newest-task accuracy | Early minus late, two-label newest-task accuracy | Extra cross-task errors with early replay |
|---|---:|---:|---:|
| 52 | −19.80 pp | −4.20 pp | +15.60 pp |
| 53 | −7.60 pp | +0.60 pp | +8.20 pp |

Out of the 500 newest-task images per seed, the two-label diagnostic recovers
114 early vs 36 late predictions for seed 52 and 115 early vs 74 late for seed
53. The raw global prediction histograms separately show 156 vs 49 and 143 vs
91 newest-task images predicted as an old class. These histogram counts can
also include images whose correct new label would lose even within the
newest task.

The larger penalty appeared in competition between old and new labels,
rather than inability to distinguish the newest pair. This does not identify
whether optimizer history, normalization, or the replay loss caused the
difference. [Phase 13A](phase13-momentum-protocol.md) tests optimizer dependence
using new development seeds and a common schedule.
