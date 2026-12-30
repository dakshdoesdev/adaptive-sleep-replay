# Experiment checkpoints

Use [state](../RESEARCH_STATE.md) for decisions and [roadmap](RESEARCH_ROADMAP.md)
for definitions and proposals. Historical commands are provided for audit,
not instructions to repeat completed seeds. GPU training is serial. No
paid resources, no test evaluation and no Kaggle run in this block.

## Registered momentum × placement diagnostic • closed

[Protocol](phase13-momentum-protocol.md) SHA-256
`f86f2d6e80a610cdfaa6947002e7bb2c0569515607c568afc89927ef79e2330b`.
Selector commit 2fb52ee. Runner SHA-256
`82a48485b80a6555aac4af139b82d0af8b50fc75629d0d01422504baac05a39a`.
[Closure](../artifacts/phase13a_seed57/complete.json) at aac341d contains
all seed-file digests, endpoints and the recomputed four-seed decision.
Each individual study.json is intentionally partial. This avoids passing
the gate using a subset. The seed, not the task or timing window, is the unit.

| Run | Publication | Seconds wall | d(.9) pp | d(0) pp | Interaction pp |
|---|---|---:|---:|---:|---:|
| [913 smoke](../artifacts/phase13a_cuda_smoke_913.json) | 2c3fbf0 |5.629| — | — | — |
| [54](../artifacts/phase13a_seed54/seed.json) | f093dda |517.231|+4.4|+3.2|−1.2|
| [55](../artifacts/phase13a_seed55/seed.json) | 1329fa0 |2318.562|−0.8|+4.0|+4.8|
| [56](../artifacts/phase13a_seed56/seed.json) | a3dead0 |2322.658|+6.0|+3.4|−2.6|
| [57](../artifacts/phase13a_seed57/seed.json) | aac341d |2319.684|+2.6|−1.0|−3.6|

RTX 3050 Laptop 4 GiB, torch 2.11.0+cu130, AMP. Each development run
contains four arms. Per arm 2,160 wake updates (128 images each), 432
mixed replay events (128 old each), five tasks × six passes × 72 updates,
500 slots, no probes or skips. Cyclic order by canonical seed index.
All 504 pairwise flags verified. No model checkpoints, only per-arm
summaries. Development hashes cover raw replay and wake order plus RNG
boundaries, not post-transform tensors. Legacy torchvision training loading
also performed a checksum of the test file, without loading test examples.

Reference required mean ≤−2 and ≥3 negative differences. Observed +3.05
and one negative. Interaction required reference replication, mean ≥2 and
≥3 positives. Observed −0.65 and one positive. Stop. No optimizer claim.

## Calibration • frozen 90affc5, implementation 3c4eef0

[Protocol](phase15-calibration.md) SHA-256
`b4223bef4a2e21c62ae28c431fbdba743a175b2ef6d043872459255dd36e3c38`.
Runner SHA-256
`758409c316e3648b19e8e973a67899f3ab6c81b951bc411f8c7cfc2386e31601`.
Training holdout digest shared with Phase 13A
`258b66dd19753d594617f4b022190a4c794627209cfdcecca1ddfc66e4a0a8dc`.
Training-only CIFAR loader omits test checksums. Same laptop, Python 3.12,
torch 2.11.0+cu130, torchvision 0.26.0, CUDA AMP. Timing includes audit
overhead. The per-task timer includes evaluation and excludes saving state.

- Initial smoke stopped before training on a schedule list/array conversion.
  Fixed and added CLI manifest regression. 21 CPU tests passed in 14.156 s.
- [CUDA smoke 972](../artifacts/phase15_smoke972.json) completed all five
  arms in 28.20 s internal time, 554,945,536 peak allocated bytes. All ten
  task boundaries saved and restored. Independent CPU audit loaded the five
  latest snapshots. No decisions on smoke metrics.
- Seed 72: training ID multiset digest
  `641d881b184e66ebca9fdfe67646a01c897ad8aaed2bd0f90f20181b7ca7e00e`.
  The logger records temperature, instantaneous power, memory and utilization
  every five seconds. Guard checks AC power, 85 °C and 5,100 seconds. Stop
  on a skip, nonfinite loss, invalid endpoint or mismatch. Keep failed logs.
  Do not select the best checkpoint. Record the last complete endpoint.

### Files, checks and recovery

Each output directory begins with manifest.json. Each arm has a JSON progress
record and one rotating .pt file. The latter contains parameters and BN state,
optimizer, scaler, RNGs, reservoir indices and counters, next task and seed.
Use only trusted local files. The archive directory and source record must
match. Check SHA-256 and model fingerprint before restore. After the last
task the retained state is terminal. No earlier boundary or within-window
recovery is promised. The CLI refuses existing directories. It has no automatic
resume or automatic seed replacement. The restore helper accepts the model,
optimizer, scaler, preprocessing instance and reservoir for the same arm.
An interrupted trial needs an explicit recovery decision with source, schedule
and record validation. Keep checkpoints and raw logs outside Git.

### Reproduction and audit

Use a checkout at the cited code revision with the audit scripts available.
Set DATA to the canonical CIFAR cache parent and OUT to fresh local storage.
For the archived development partition, use 250 examples per class sampled
with generator seed 987143, no official-test evaluation. Commands below
that read archived data require no GPU.

```bash
python -m unittest experiments.test_phase15_calibration experiments.test_phase10_training \
  experiments.test_phase10_balance experiments.test_phase12_fixed_placement \
  experiments.test_phase13_momentum experiments.test_phase14_distillation \
  experiments.test_matched_placement
python -m experiments.audit_phase13
python -m experiments.audit_phase15 artifacts/phase15_smoke972.json --data-dir "$DATA"
```

Historical training entry points, only for a separately authorized replay.
For Phase 13A use one registered seed per invocation with a separate archive.
The default launches all four. The new calibration CLI is a single fixed matrix.
Run under an external thermal, power and time guard as specified above.

```bash
python -m experiments.phase13_momentum --device cuda --data-dir "$DATA" \
  --seed "$SEED" --out "$OUT/dev$SEED"
python -m experiments.phase15_calibration --smoke --data-dir "$DATA" --out "$OUT/smoke"
python -m experiments.phase15_calibration --data-dir "$DATA" --out "$OUT/pilot"
python -m experiments.audit_phase15 "$OUT/pilot/summary.json" \
  --data-dir "$DATA" --local "$OUT/pilot"
```

The CPU verifier checks the training split, schedules, LR digests, memory
IDs and coverage, paired stream hashes, doses and endpoints. Local mode
also checks saved bytes, model fingerprint and finite momentum. It cannot
reconstruct historical GPU tensors from hashes. A different GPU or library
version need not produce identical predictions.

### Outstanding comparisons

Follow the [decision sequence and DER++ accounting](RESEARCH_ROADMAP.md#decision-sequence).
No DER++ result was generated here. A canonical Mammoth eligible update
uses **two separate replay draws and forwards**, one logit target and one label
target, plus the wake forward and one optimizer update. Keep both draw lengths,
backwards, tensor bytes, runtime and peak memory in any future manifest.
A shared-draw implementation is a separate adaptation. Predeclare its
schedule and compare equal payloads and passes before spending GPU time.

## Seed 72 • completed, 30 December 2026

[CUDA manifest, streams, trajectories and endpoints](../artifacts/phase15_seed72/summary.json)
SHA-256 `e7a579e0027140b14d63ae4f5b6c6e1448d8538f51f7ead9cbfd7e2a22ddcf8a`.
Run 20:38:42–21:27:13 IST including process launch and guard polling.
Runner time 2,902.681 s (48m 23s). Maximum sampled 50.16 °C, maximum
allocated 556,911,616 bytes. No retries, AMP skips, probes or stop events.
Five local terminal states, about 428 MiB combined. Per-arm seconds below
sum the task timers. The joint columns split by label groups for comparison
only. Joint had no old/new chronology.

| Arm | Global % | First four % | Last pair % | Masked % | Wrong task / 2500 | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Joint |85.92|84.25|92.60|96.48|302|505.60|
| ER 500 |45.32|35.55|84.40|79.32|1221|591.80|
| ER 2000 |61.96|58.00|77.80|88.04|822|592.12|
| Mixed 500 |52.92|42.60|94.20|85.00|1088|602.80|
| Dedicated 500 |18.00|0.00|90.00|72.48|2000|602.63|

All 25 evaluation records are retained. For joint the five blocks each
evaluate all ten classes. For continual arms each evaluation includes all
tasks encountered so far, still predicting across ten labels. No selection
of peak accuracy. One paired seed only.

- **Joint shortfall.** 85.92% is 4.08 pp below 90. The joint–ER500 gap
  is 40.60 pp. Different access, LR resets and replay make this a diagnostic,
  not an estimate of forgetting. Test training duration first.
- **Memory flag passed.** ER2000 minus ER500 is +16.64 pp overall,
  +22.45 on old tasks, −6.60 on the newest. In the final task both replayed
  13,824 old images, covering 1,600 versus 400 unique source IDs.
  Fourfold memory costs 6,160,000 versus 1,540,000 logical bytes for
  uint8 pixels and int64 labels. Capacity and realized identities changed.
  A fixed-capacity diversity experiment remains necessary.
- **Dedicated flag failed.** Dedicated minus mixed is −34.92 pp overall,
  −42.60 on old tasks and −4.20 on the newest. Both processed the same
  transformed streams in 2,592 updates. Every dedicated prediction fell in
  the newest pair. Task-masked accuracy of 72.48% shows residual within-pair
  discrimination. It does not identify a recoverable global score. BN
  statistics, features, current-label bias and parameter dynamics remain
  entangled. Preserve this failure. No follow-up promotion of this recipe.

### Verification after training

The CPU audit returned PASS for seeds 972 and 72 including all five local
states each. [Post-hoc CPU FP32 reload](../artifacts/phase15_seed72/cpu-verification.json)
gave correct counts 2149, 1133, 1549, 1323 and 450 in table order.
Joint differs from CUDA AMP by one correct image (2148 on CUDA). All
continual totals agree. Equal totals do not prove per-image equality.
CPU dedicated predictions comprise 1,059 class 8 and 1,441 class 9.
Keep CUDA as the registered readout. CPU checks are evaluation only.

```bash
python -m experiments.audit_phase15 artifacts/phase15_seed72/summary.json --data-dir "$DATA"
# If the trusted local states are present
python -m experiments.verify_phase15_states --data-dir "$DATA" --archive "$OUT/pilot"
```

The summary embeds per-task hashes of IDs and delivered augmented tensors
in each stream, LR sequences, slot digests, terminal model fingerprints
and checkpoint SHA-256. They allow paired equality checks. No raw training
images or weights are stored in the repository.

## Seed 72 CPU-only mathematical audit • closed

Design e04a6a5, [results and derivation](pair-competition.md). Trusted local
terminal weights matched all five SHA-256 values. One low-priority CPU
thread, CUDA hidden, 200 inference batches, 12,500 images processed, 113.537 s.
No model updates. All five prior global correct counts reproduced. The
[proposed intervention](memory-margin-proposal.md) is untrained.
Five synthetic tests passed in 0.144 s.

## Phase 16 duration • protocol and controls

[Protocol](phase16-duration.md) frozen at eaff356, runner db9c6b6.
SHA-256 for the protocol is
`700e357bbbe861f57f5f68f2b0965410350468c35d82f2422ca0d88599d6c405`,
and for the training module
`eeb760ee9132258474838d2b74afde9e54430131d82f72628bfe6c9231e3a248`.
Same training-only holdout digest as Phase 15. No other seeds or new hardware.
The 25-test CPU suite passed in 14.428 s. [CUDA smoke 973](../artifacts/phase16_smoke973.json)
took 31.853 s with peak allocation 541,825,536 bytes, 16 updates per
short arm and 32 per long arm, zero skips. Every smoke boundary was
restored. CPU verification of the six retained states passed source, state
and stream checks. On 48 smoke examples, CPU FP32 versus CUDA AMP correct
counts were joint6 12/16 and joint12 18/17. The joint12 midpoint gave 9/15.
ER counts agreed. Smoke is a mechanics check only. CPU predictions need
not be bit-identical to CUDA. Archive the original AMP endpoints.

The historical training entry point is
`python -m experiments.phase16_duration --data-dir "$DATA" --out "$OUT"`
with --smoke only for mechanics. Use fresh output directories and an external
AC, temperature and time guard. The long arms keep a second file at the
equal-update boundary by hard link before later atomic replacements.
State includes model, optimizer, scaler, RNG and reservoir state. For a
mid-task continuation, reconstruct the unique wake IDs already seen from
the prefix of the fixed schedule. No automatic continuation. Audit with
`python -m experiments.audit_phase16 "$OUT/summary.json" --data-dir "$DATA" --local "$OUT"`.
Omit --local to check public records without weights. The CPU verifier
reconstructs ID schedules, learning-rate sequences, reservoir digests and
draw coverage, checks paired transformed wake prefix hashes and endpoint
counts, and optionally reloads the trusted terminal and midpoint states.
It cannot recreate historical CUDA augmented tensor bytes from a digest.

### Seed 73 • duration pilot complete, 30 December 2026

[Original CUDA summary](../artifacts/phase16_seed73/summary.json), SHA-256
`f71cb4d8fc6549a052d30c42f0d4a1b01edd475acf50348451c1ea3bb030e035`.
RTX 3050 Laptop, torch 2.11.0+cu130, AMP. Serial 21:34:56–22:30:06 IST
including launch and guard, 3,299.237 s internal. Peak sampled temperature
51.34 °C and maximum allocated 537,106,944 bytes. No guard stops, retries,
skips, probes or other GPU jobs launched. Six retained states, 513 MiB local.
All 30 block readouts retained. Per-arm times sum block timers including
evaluation, excluding checkpoint I/O.

| Arm | Seconds | Updates | Wake | Replay | Global % | Masked % | Wrong task / 2500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| joint6 |505.08|2160|276480|0|87.20|96.60|272|
| joint12 |1008.59|4320|552960|0|90.28|98.16|219|
| er6 |591.61|2160|276480|55296|43.32|79.68|1282|
| er12 |1183.49|4320|552960|110592|45.48|83.16|1282|

Final **global** accuracy by true label pair, without restricting predictions:

| Arm | 0–1 | 2–3 | 4–5 | 6–7 | 8–9 |
|---|---:|---:|---:|---:|---:|
| joint6 |92.4|77.0|82.4|90.6|93.6|
| joint12 |93.4|81.8|87.0|92.6|96.6|
| er6 |28.4|22.8|31.6|51.6|82.2|
| er12 |22.4|20.4|37.4|56.6|90.6|

All ten paired wake block digests agreed, including IDs, labels and transformed
inputs. All four available ER replay prefix digests also agreed. Extra passes
had their own wake crop stream. The longer cosine path changes even over the
common prefix. At 2,160 updates joint12 was 80.72%, 6.48 pp below joint6.
It finished 3.08 pp ahead. The ER12 midpoint was 50.4667% on only 1,500
images from three pairs, so no equal-update endpoint difference is computed.

**Decision.** ER gained 2.16 pp globally, 0.60 pp on the first four pairs
(33.60 to 34.20) and 8.40 pp on the last (82.20 to 90.60). This clears the
≥2, >0, ≥−1 criteria for replication. The first two pairs actually declined
6.0 and 2.4 pp. Of 54 net extra correct classifications, 42 were in the last
pair. Both arms made 1,282 cross-pair errors, but on different pair totals.
Within-pair wrong predictions among global decisions fell from 135 to 81.
These are aggregate changes, not identified transitions on individual images.
The 90.28% joint score used offline access. No continual arm crossed 90%.

[Development CPU reload](../artifacts/phase16_seed73/cpu.json) verified
all four final and both midpoint state digests, restored the models,
checked optimizer tensors and reconstructed memory. CPU verification
took 75.102 s. FP32 minus CUDA AMP correct counts were +1 joint6, −1
joint12, −2 er6 and +1 er12. At the midpoints they were −1 joint and
0 ER. Use the original CUDA endpoints. [Smoke CPU checks](../artifacts/phase16_smoke973_cpu.json)
are separate. No model blobs or holdout predictions per image are in Git.
