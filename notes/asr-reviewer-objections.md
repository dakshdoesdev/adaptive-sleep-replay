# ASR reviewer objections · open unless stated
- **Are the findings release-ready?** No. All numeric controller evidence is exploratory; no full held-out policy evaluation.
- **Could this just detect stage or replay age?** Yes. Phase 10D failed the clock/simple-loss comparison. Retain the clock and report seed-wise, not checkpoint-level, uncertainty.
- **Does timing work in a competent training regime?** Unknown. Phase 10C/D forks used brief reference trajectories; a separate longer, equal-dose fixed-placement trial is needed.
- **Is the proposed contribution already known?** Error splits, displacement clocks, branching, and update-order effects all have prior art. Establish a useful combination by comparison; do not assert priority.
- **Can cost be compared?** Count images, network work, optimizer calls, latency, and bytes. Equal examples do not equal compute; Phase 10D audit probe images were outside nominal replay memory.
- **What about label and development leakage?** Whole-seed fit/calibration/eval and train-derived, disjoint partitions checked for Phase 10D. Future test cohort and independent validation protocol are not yet frozen.
- **Did the newest classes reach the target?** Latest-task 81.6% is not overall Class-IL. Present the 46.24% global development score and severe older-class gap.
- **Could BN explain order effects?** Unresolved. Use matched early/late schedules crossed with restoring persistent replay BN buffers without altering replay forward statistics.
