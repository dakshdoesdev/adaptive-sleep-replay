# Phase 16 • Six versus twelve passes at fixed replay capacity

Registered before smoke and training. One development seed **73**, one
serial RTX 3050 Laptop run, order joint6, joint12, er6, er12. No replacement
seed or choice of best checkpoint. Seed 72 task timers predict
3 × (505.604 + 591.797) seconds = 54.87 min. Allow 65–75 min with smoke,
extra readouts, state I/O and verification. Guard each run, limit development
to 80 min to reserve time under 90 min total. Stop on lost AC, GPU ≥85 °C,
failed integrity/budget checks, nonfinite loss/state, skipped AMP update or
timeout. Retain failures. Do not promote an incomplete pair or change settings.

## Intervention

Use the [Phase 15](phase15-calibration.md) training-only partition and model.
Ten-way CIFAR ResNet-18 from scratch, adjacent class pairs, 250 development
images per label from the training set only. No official-test file access.
Same initial state across arms. Torch CUDA FP16 autocast, FP32 parameters,
GradScaler 1024, fused SGD with Nesterov .9 and weight decay .0005.
Same crop/flip and group losses. Same .08 peak, 32-update warmup and
four-update midpoint clock. One cosine across joint, reset per task for ER.
The 12-pass horizon doubles. Duration changes the LR path and exposure
together. It is not an isolated epoch effect.

Generate 12 permutations per pair with the existing Phase 10 generator.
Each pass takes 72 full batches of 128. Independently reconstruct the short
schedule and verify identical first six passes per task. Joint reshuffles
the first six passes across all five tasks exactly as Phase 15, then appends
a separately shuffled pool of passes 7–12. Match wake multiplicity to ER at
each horizon. Use a separate crop RNG for extra passes so the first six
wake tensors of each block match the short arm. No rewind of weights or
memory. ER replay may differ after more unique examples enter the reservoir.
Log replay equality, never force memory to ignore added training data.

| Per arm | Updates | Wake images | Replay images | Slots |
|---|---:|---:|---:|---:|
| joint6 |2160|276480|0|0|
| joint12 |4320|552960|0|0|
| er6 |2160|276480|55296|500|
| er12 |4320|552960|110592|500|

ER uses 50 slots/class over unique stream IDs. Precommit 128 old examples
from earlier pairs per window, split into 32 per step. For zero-based task t,
loss = (new CE + t × old CE)/(1+t). No probes. Joint uses mean CE, all
classes available throughout. Neither joint nor task masking qualifies
toward the >90% final global continual aspiration. Twelve passes also
constitute a separate compute track.

## Endpoints and decisions

For joint and ER separately report terminal 12 minus 6 global Class-IL in
percentage points, ten-logit argmax over 2,500 holdout images. Primary is
ER, joint is the training-quality diagnostic. Report first four pairs, last
pair, per-pair trajectory, masked oracle and cross-task error counts.
At 2,160 updates compare joint on all pairs. Long ER has seen only the first
three pairs there. Report its descriptive checkpoint, no paired ten-class
comparison at that boundary. Record six-pass within-task snapshots too.

- Flag duration for fresh ER replication only if ER gains ≥2 pp overall,
  earlier pairs improve and the last pair drops ≤1 pp. Otherwise stop
  duration escalation. A single paired seed cannot establish efficacy.
- Report whether joint gains ≥2 pp and whether it strictly exceeds 90%.
  If joint gains but ER fails, pursue fixed-500 coverage and cross-task
  confusion separately. If neither gains ≥2 pp, audit optimization and
  normalization before proposing additional passes. Never tune on the test.
- Smoke seed 973, two pairs, 12 held/class, 8 vs 16 steps per block with
  the first LR positions of the respective full curves. Require all four
  arms, peak allocation <3.5 GiB, checkpoint reload, dose and hash checks.
  No smoke decisions.
