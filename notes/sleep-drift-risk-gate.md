# Phase 10D: can past-only loss drift tell us when to replay?

**Status.** Mechanism and prediction feasibility screen, not deployed scheduler
performance or a claim of novelty. The Phase 10C endpoint remains the target:
`D = L_old^delay - L_old^early - λ(L_current^early - L_current^delay)`.
Both branches receive the identical precommitted replay batch and exactly the
same dose by the endpoint. At each audit point the model is measured after that
slot's wake update and **before** any master replay scheduled at that slot.

## Predictable features

Pre-reserve a class-stratified feature probe from the train-only development
partition, separately from held-out labels used to estimate the outcome.
Neither enters model updates or replay memory. Keep the same small probe fixed
within a task. Let `a=log Σ_{j∈old} exp(z_j)` and
`b=log Σ_{j∉old} exp(z_j)`. Unmasked CE on an old probe decomposes as

```text
C_within = E[a − z_y]
C_other  = E[softplus(b − a)]
C_total  = C_within + C_other
```

`C_other` is old-vs-all-other output competition, not uniquely competition
with the current task: as-yet-unseen logits are included. This is an exact
accounting identity, not by itself a causal explanation of forgetting. The
features `ΔC_within` and `ΔC_other` subtract the preceding past probe on the
same grid and probe batch. Candidates are selected before losses are known.
The first slot is a warm-up probe and not an audited candidate. Probe forwards
are read-only, and the audited anchor's held-out outcome is not measured
until after futures are applied. The ordinary timing controls come from
the same master: fraction of wake steps elapsed in the task, task index,
the actual number of wake updates since the last master replay across
tasks, and a flag for no prior replay (age is then right-censored at the
stream start).

Compare four predeclared linear ridge predictors of `D`, with the same fixed
regularization and fitted feature normalization:

1. Position / replay age only.
2. Position plus current total old loss on the feature probe.
3. The preceding control plus drift in total old loss.
4. The preceding control with total-loss drift replaced by its two separate
   component drifts. These components reuse the total-loss logits; their
   extra reductions are separate from the cost of a probe forward.

A probe is not free. The runner records count and examples. The maximum
persistent feature-probe allowance at the 4-examples-per-class setting is
32 old images, or 32 extra image slots versus the 500 replay memory slots.
Report their memory, execution, and any trace-folding overhead independently.
The offline audit measures only up to the last selected opportunity; a
deployed every-grid probe cadence may cost more.

## Proposed risk-gated early placement

Fit the model on whole seeds. On an entirely separate calibration set,
compute a **single maximum overestimate per seed trajectory**:

```text
r_s = max_{opportunities on s}(D_hat(x_t) − D_t)
q   = max(0, order_statistic(r_s, ceil((m+1)(1−α))))
sleep early only if D_hat(x_t) − q > δ; otherwise use the delayed slot.
```

Here `m` is the count of independent calibration trajectories and `δ` is a
predeclared minimum utility gain in the same cross-entropy units. If the index
exceeds `m`, use the delayed slot at every opportunity instead of pretending
the risk is calibrated. Under exchangeability of seed trajectories and
unchanged opportunity sampling, the bound addresses overestimation across a
new sampled trajectory, not a hardware cost, causal mechanism, or guarantee
under deployment-induced distribution shift. At `α=.10` there must be at
least 9 calibration seeds even to obtain a finite offset. Splits cannot
reuse seeds or non-seed scientific configs. Different fit, calibration
and test runs use identical frozen split hashes and code.

Keep one replay per window with the same replay batch and total budget:
deciding early precludes the delayed update. A future online policy test
must compare the same-dose always-delay, fixed-midpoint, and random
controls on new entire seeds; check realized accuracy, retention, current
accuracy, forgetting, and measured probe overhead. The current evaluator
only labels/scorers against counterfactual outcomes on independent *periodic
reference* trajectories; it does not fit using future features, deploy replay
online, or prove that shifts compound beneficially across a full run.

## Frozen four-seed screen

`k=4, H=8, λ=1`, seeds 44–47, five 2-class tasks, 64 wake updates per
task, 6 candidate forks per noninitial task, a 500-image memory, 32 replay
examples, and the fixed disjoint train-derived partitions. No official
test images loaded. Calibration rotates a full seed separately from each
held-out test seed and uses the remaining two seeds for fitting. One
calibration seed means all policies abstain for the requested risk level;
only out-of-seed ranking, calibration feasibility, and underlying signed
timing labels are informative here. Do not use checkpoints as independent
replicates or choose `λ`, features, risk or model after inspecting these
results. Results should be summarized seed by seed alongside nulls.

Example command for one seed:

```bash
python3 -m experiments.sleep_drift_features --data-dir data --device cuda \
  --arch resnet18 --tasks 5 --steps-per-task 64 --batch-size 64 \
  --candidate-every 4 --checkpoints 6 --horizon 8 --delay 4 \
  --quota 12 --buffer-size 500 --replay-size 32 --probe-n 4 --outcome-n 16 \
  --lr .03 --utility-penalty 1 --seed 44 --out artifacts/phase_10d_screen/seed-44

python3 -m experiments.sleep_risk_gate \
  --fit artifacts/phase_10d_screen/seed-{46,47}/records.jsonl \
  --calibration artifacts/phase_10d_screen/seed-45/records.jsonl \
  --test artifacts/phase_10d_screen/seed-44/records.jsonl \
  --risk .1 --ridge-penalty 1 --min-ce-gain 0 \
  --out artifacts/phase_10d_screen/gate-held-out-44.json
```

The pre-freeze CUDA mechanics run (before adding the position covariates and
atomic artifact publishing) used real Split-CIFAR-10, ResNet-18, two tasks,
eight examples per update and two forks. It verified the timing + probe
plumbing only. The finalized source has CPU mechanism tests for signs,
zero-delay equality, disjoint holdouts, the named causal controls, and
all-delay fallback with too few calibration seeds.
