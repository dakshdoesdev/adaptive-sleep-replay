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

## ER500 duration replication • 30 December 2026

[Registration](phase16-er-replication.md) at 1c74987, SHA-256
`7e057704e4ae895a58cc3a45c7254bb3dbe3d8f44f11ff7553fd29e39ec6d77a`.
[Selector](../experiments/phase16_replication.py) at d335e2a, SHA-256
`6625b6d83daeabeb391d21fc7db345866df99a138f4f3a54b37429b5a04581fd`.
The selector calls the unchanged Phase 16 training code from pilot 73. Each run
archives all source hashes, the training-only holdout digest and paired
initialization. The selector verifies the hardware, PyTorch, holdout,
protocol and training sources against 73. No official test access.

CPU regression output before training was `Ran 27 tests in 14.480s` and
`OK`. [CUDA smoke 974](../artifacts/phase16_replication/smoke/summary.json)
took 16.898 s. Both arms passed with 16 and 32 updates, 2,048 and 4,096
wake images, 256 and 512 replay images.
[CPU smoke checks](../artifacts/phase16_replication/smoke/cpu.json)
matched all three correct totals. Smoke contributes no evidence to the gate.

### Reproduction and audit

The historical training command used an empty destination per run.
`DATA` contains the original CIFAR-10 training batches. Use only the
offline verification commands for completed runs. `RUN` denotes a trusted
local archive with the raw summary and three checkpoint files. Public
records omit model and optimizer blobs. Inspect each directory's
`summary.json` for the hashes of er6.pt, er12.pt and er12-mid.pt.

```bash
# Historical CLI, one fresh registered seed at a time. Smoke used --smoke in place of --seed.
python -m experiments.phase16_replication --data-dir "$DATA" --seed "$SEED" --out "$RUN"

# Local state verification and independent aggregation
CUDA_VISIBLE_DEVICES='' python -m experiments.audit_phase16 "$RUN/summary.json" --data-dir "$DATA" --local "$RUN"
F=artifacts/phase16_replication
CUDA_VISIBLE_DEVICES='' python -m experiments.summarize_phase16_replication --data-dir "$DATA" "$F/74" "$F/75"
```

The offline audit rebuilds task membership, schedules, replay coverage,
slot hashes and LR sequences. It compares the runner's ordered stream
digests across paired prefixes. It does not regenerate the CUDA
augmentations on CPU. The local pass checks checkpoint bytes, model
fingerprints, momentum finiteness, slot membership and FP32 predictions.
The runner also perturbs and restores each terminal model. Midpoints at
2,160 updates cover only three pairs and cannot replace long endpoints.
The registered CUDA endpoints stand even when CPU inference differs.

### First allocation • two of four

RTX 3050 Laptop 4 GiB, PyTorch 2.11.0+cu130, AMP on AC. The smoke and
two paired runs were serial. Times are IST on 30 December 2026. The
launcher sampled the GPU about every five seconds. Both pairs peaked at
712 MiB sampled device usage. Peak PyTorch allocation was 536,582,656
bytes for er6 and 539,466,240 for er12 on both seeds. No safety stop.
Raw model, optimizer and buffer states remain local, about 257 MiB per
run directory including the long midpoint. The archive key is
`phase16-replication/{smoke,74,75}`.

| Seed and CUDA record | CPU reload | Start | Internal seconds | Max sampled °C |
|---|---|---|---:|---:|
| [74](../artifacts/phase16_replication/74/summary.json) | [74](../artifacts/phase16_replication/74/cpu.json) |22:36:13|1782.553|50.28|
| [75](../artifacts/phase16_replication/75/summary.json) | [75](../artifacts/phase16_replication/75/cpu.json) |23:07:52|1781.560|50.19|

Each er6 arm used 276,480 wake and 55,296 old images over 2,160 updates,
including 1,728 with replay. Each er12 arm used 552,960 wake and 110,592
old over 4,320 updates, including 3,456 with replay. Each finished at
500 slots. Zero probes or skipped updates. Per seed, both arms matched
initial state, all five wake prefixes and all four applicable replay
prefixes. The twelve-pass condition adds six passes per task and stretches
the task LR horizon. Prefix identity does not imply equal learning rates.

| Seed | Passes | Global % | Earlier % | Newest % | Masked % | Wrong pair / 2500 | Global % by true pair in order |
|---|---:|---:|---:|---:|---:|---:|---|
|74|6|41.32|31.50|80.6|79.72|1310|25.8, 22.2, 32.0, 46.0, 80.6|
|74|12|43.24|31.55|90.0|83.00|1314|25.4, 18.2, 31.4, 51.2, 90.0|
|75|6|47.16|38.55|81.6|82.20|1194|34.6, 29.8, 32.0, 57.8, 81.6|
|75|12|48.96|38.25|91.8|85.52|1194|27.8, 29.0, 32.8, 63.4, 91.8|

All six checkpoint validations succeeded. FP32 CPU and CUDA agreed on
each terminal pair's correct count. Seed 74 er6 had 1,311 wrong-pair
predictions on CPU versus 1,310 on CUDA. At the three-pair midpoint,
CPU minus CUDA correct counts by pair were (0, 0, +1) on 74 and
(+1, −1, 0) on 75. Totals were 719 versus 718 and 802 versus 802
out of 1,500, respectively. These are count checks, not bitwise agreement.

The [partial decision](../artifacts/phase16_replication/partial.json)
binds both summaries and CPU records by SHA-256. Global gains of +1.92
and +1.80 pp average +1.86. Earlier changes of +0.05 and −0.30 pp
average −0.125. Newest gains of +9.4 and +10.2 pp average +9.8.
Of the net +93 correct predictions summed across the two evaluations,
the newest pair contributed +98 and the earlier four contributed −5.
The five mean changes are −3.6, −2.4, +0.1, +5.4 and +9.8 pp. Both
earliest pairs lost accuracy in both seeds. This descriptive accounting
leaves two independent seed units. **Incomplete, no advancement.**

### Second allocation • 31 December 2026

Started checks at 00:12:59 IST on the same RTX 3050 Laptop. Local and
remote research HEAD were 60a415f. The selector, original training sources,
protocol, holdout and previous two summaries matched. Recomputing the first
allocation reproduced partial.json byte for byte. The same expanded CPU
suite returned `Ran 37 tests in 14.321s`, `OK`. The original 974 smoke
remains applicable. No new smoke, pilot or completed seed was run.

AC online and 163 GiB free at preflight. At each launch the device was idle
with 4 MiB used and no GPU processes. The serial launcher monitored AC,
temperature, GPU memory and elapsed time roughly every five seconds.
Seed 76 completed in under 30 minutes and passed local verification.
At seed 77 preflight 3,514 seconds remained, exceeding the observed
runtime plus verification margin. Training ended at 01:14:15 IST.
The two internal timers sum to 3,566.413 s. No safety stop.

| Seed and CUDA record | CPU reload | Start IST | Internal seconds | Launch °C | Max sampled °C |
|---|---|---|---:|---:|---:|
| [76](../artifacts/phase16_replication/76/summary.json) | [76](../artifacts/phase16_replication/76/cpu.json) |00:13:43|1785.053|37.28|49.97|
| [77](../artifacts/phase16_replication/77/summary.json) | [77](../artifacts/phase16_replication/77/cpu.json) |00:44:25|1781.360|41.72|49.94|

| Seed | Passes | Global % | Earlier % | Newest % | Masked % | Wrong pair / 2500 | Global % by true pair in order |
|---|---:|---:|---:|---:|---:|---:|---|
|76|6|45.12|35.80|82.4|80.96|1257|27.8, 22.8, 35.4, 57.2, 82.4|
|76|12|46.96|35.85|91.4|84.76|1248|28.0, 19.8, 35.6, 60.0, 91.4|
|77|6|43.12|33.50|81.6|80.48|1295|30.6, 17.6, 32.4, 53.4, 81.6|
|77|12|48.76|37.65|93.2|86.16|1206|31.0, 19.8, 40.4, 59.4, 93.2|

All four new arms matched the first allocation's per-arm doses, peak
allocations and 500 terminal slots. Device memory peaked at 712 MiB sampled.
No skipped updates or probes. Paired initialization, 10/10 ordered wake
prefixes and 8/8 applicable replay prefixes matched. The CPU verifier
checked all six local snapshots in `phase16-replication/{76,77}` (about
257 MiB per directory). All final correct counts by pair and wrong-pair
totals matched CUDA. At the long midpoint, 76 matched at 750/1,500.
On 77 CPU had one fewer correct on pair three, 822 versus 823 overall.
Both wrong-pair totals at midpoint agreed across devices. Preserve CUDA
scores throughout. Checkpoint files remain local.

### Four-seed decision

[Complete aggregation and record hashes](../artifacts/phase16_replication/complete.json)
supersede the two-seed snapshot for decision purposes. To reproduce offline
with the verified sources and original training data, run

```bash
F=artifacts/phase16_replication
CUDA_VISIBLE_DEVICES='' python -m experiments.summarize_phase16_replication \
  --data-dir "$DATA" "$F/74" "$F/75" "$F/76" "$F/77" | cmp - "$F/complete.json"
```

Each row below is one independent paired seed. Changes are twelve minus
six passes in percentage points except the signed wrong-pair counts.

| Seed | Global | Earlier | Newest | Masked | Wrong pair | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pair 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|74|+1.92|+0.05|+9.4|+3.28|+4|−0.4|−4.0|−0.6|+5.2|+9.4|
|75|+1.80|−0.30|+10.2|+3.32|0|−6.8|−0.8|+0.8|+5.6|+10.2|
|76|+1.84|+0.05|+9.0|+3.80|−9|+0.2|−3.0|+0.2|+2.8|+9.0|
|77|+5.64|+4.15|+11.6|+5.68|−89|+0.4|+2.2|+8.0|+6.0|+11.6|
|Mean|+2.80|+0.9875|+10.05|+4.02|−23.5|−1.65|−1.40|+2.10|+4.90|+10.05|

| Frozen condition | Observed | Decision |
|---|---|---|
| Global mean ≥2 pp, positive on ≥3 seeds | +2.80, 4/4 | Pass |
| Earlier mean >0, positive on ≥3 seeds | +0.9875, 3/4 | Pass |
| Newest mean ≥−1, minimum ≥−3 | +10.05, +9.0 | Pass |
| First and second pair means each ≥−2 | −1.65, −1.40 | Pass |

Independent arithmetic used integer correct counts reconstructed as
round(500 × each pair accuracy) from the terminal rows. Summed long minus
short counts by pair were (−33, −28, +42, +98, +201). Global +280 exceeds
the +200 threshold across four equal denominators. Earlier changes
(+1, −6, +1, +83) sum to +79. Newest changes (+47, +51, +45, +58)
exceed both the −20 total and −15 per-seed floors. The first two sums
clear −40 each. All eight inequalities agree with the CLI. Aggregating
counts here only verifies arithmetic. The same holdout was reused, so
there are four paired seeds, not 10,000 independent observations.

**Advance only as a candidate duration budget.** Keep the pilot separate.
See [cost and limitations](RESEARCH_ROADMAP.md#duration-cost-and-benefit).

## Phase 17 window coverage

31 December 2026 IST. [Registration and derivation](phase17-coverage.md)
at 224db41, [runner](../experiments/phase17_coverage.py) and
[offline verifier](../experiments/audit_phase17.py) at 4cd4e9b.
The input sources and training-only split are pinned against Phase 16
seed 77. SHA-256 values are also embedded in the records.

| Record | SHA-256 |
|---|---|
| Registration | `bc96170bc4583d579e10876899b94f770499bb6ac21c17deaf0b6ca632a30212` |
| Runner | `1bf10ba6837175ef3aff1fa7bf3d1824c4eb5b9837a5854d0d372cd89df1251f` |
| Verifier | `cde4f7c0fa885f85680549a4c8f734d08bd8c2e525df85e212b7902920bced66` |
| [Pilot summary](../artifacts/phase17_coverage/78/summary.json) | `3bcbaf20ef60dbba692bb5bc7474b0fde824bdf74116a6c1efbe231cb91a6002` |
| [Pilot CPU audit](../artifacts/phase17_coverage/78/cpu.json) | `6769551c48756184499b32856533a37d8a6e8cd8e1dae1bd2310362e4bf561e3` |

### Execution and accounting

AC online and 163 GiB free. Idle RTX 3050 Laptop 4 GiB at 39.09 °C
before seed 78, PyTorch 2.11.0+cu130, AMP. CPU regression suite passed
before CUDA. [Smoke 978](../artifacts/phase17_coverage/smoke/summary.json)
ran first at 01:23:10, 11.801 s internal. Each arm had 16 steps,
2,048 wake and 256 replay images. [CPU smoke reload](../artifacts/phase17_coverage/smoke/cpu.json)
matched correct and wrong-pair counts. No smoke decision.

Seed 78 ran from 01:23:43 to launcher exit 01:43:40, 1,188.577 s
internal. A monitoring connection dropped briefly. The same process
continued under the local guard. No restart, skipped updates, nonfinite
state or probes. Peak sampled temperature 50.06 °C and device use
712 MiB. Both arms finished all five tasks with 500 slots, 276,480
wake images and 55,296 replay images, 2,160 optimizer updates including
1,728 with replay. No official test access. Local archive keys
`phase17-coverage/{smoke,78}` retain manifests, arm reports and final
replacement.pt and cycle.pt snapshots, about 172 MiB per run directory.

| Arm | Sum of task timers (s) | Draw calls total (s) | Peak allocated CUDA bytes |
|---|---:|---:|---:|
| Replacement |592.496|0.10676|536,582,656|
| Cycle |592.236|0.13734|539,466,240|

Task timers include evaluation and audit bookkeeping before checkpoint
writes. Cycle draws cost about 31 ms more across 432 calls. This single
serial pair cannot establish a speed difference. Both use temporary
128-entry output lists, labels and a 2,552-byte Python Random object.
Cycles create RNGs sequentially per class plus one 50-index bytearray
(113 bytes with overhead). These are shallow object sizes, not process
RSS. No persistent permutation, added images, model scoring or backward
passes. Both arms also collect temporary audit traces for one task.

### Coverage and exposure

Means per four-update window, 108 windows per replay task. U32 and U128
count distinct IDs after the first 32 and full 128 old requests. Variance
is the class mean of the population variance across 50 slots including
zeros, then averaged over windows and equally over tasks. Gap is the
maximum within-class count range in any window. Each cell lists
replacement / cycle.

| Task | U32 | U128 | Repeats | Variance | Gap |
|---|---:|---:|---:|---:|---:|
|2|27.75 / 32|73.07 / 100|54.93 / 28|1.20456 / 0.20160|7 / 1|
|3|29.68 / 32|94.23 / 128|33.77 / 0|0.63984 / 0.23040|6 / 1|
|4|30.63 / 32|104.81 / 128|23.19 / 0|0.41904 / 0.24453|5 / 1|
|5|31.00 / 32|110.85 / 128|17.15 / 0|0.31135 / 0.21760|5 / 1|
|All|29.76 / 32|95.74 / 121|32.26 / 7|0.64370 / 0.22353|7 / 1|

Both arms reached 100, 200, 300 and 400 distinct residents by the end
of the respective tasks. Replacement used 13,935 repeat requests within
windows versus 3,024 for cycles. At task two 64 requests per class exceed
50 residents, so 28 repeats per window are unavoidable. Counts across
window resets need not be balanced. For example the two class gaps over
the whole second task were 45 and 45 versus 24 and 21. Per-class values
for every task are under each task's coverage.classes in the summary.

### Endpoint and decision

| Measure | Replacement | Cycle | Change |
|---|---:|---:|---:|
| Global Class-IL |44.48%|46.24%|+1.76 pp|
| Earlier |35.25%|37.05%|+1.80 pp|
| Newest |81.40%|83.00%|+1.60 pp|
| Masked |81.68%|81.76%|+0.08 pp|
| Wrong pair |1,259|1,220|−39|

| Pair | Global % replacement / cycle | Correct count change | Masked change (pp) | Wrong-pair change |
|---|---|---:|---:|---:|
|0,1|28.4 / 31.0|+13|+1.2|−14|
|2,3|23.2 / 25.8|+13|+2.6|−12|
|4,5|35.4 / 36.6|+6|−2.0|+2|
|6,7|54.0 / 54.8|+4|−1.2|−2|
|8,9|81.4 / 83.0|+8|−0.2|−13|

The manipulation passed. Global +44 correct cleared +25, earlier +36
cleared zero, newest +8 cleared −5 and the first two +13 each cleared
−10 each. **Flag fresh replication only.** One paired development seed.

### Verification and reproduction

Matched initialization, all five task hashes for ordered augmented wake,
LR and admission history, and all four active replay-task hashes for
labels and augmentation generator states. Replay ID and transformed
replay hashes differed on all four. CPU reconstruction reproduced the
ordered draw hashes, class metrics and slot hashes. A separate direct
slot-index calculation checked all 2,160 class-window observations per
arm and the count thresholds. Both final CPU reloads matched CUDA correct
and cross-pair counts by pair. This does not verify bitwise predictions
or regenerate CUDA crops. The runner restores the final checkpoint after
perturbing the model. CPU checks verify the saved digest, fingerprint,
finite momentum and slot digest. Corrupting the labels, admissions,
crop RNG, replay-ID or LR digest separately in memory was rejected in
five negative checks.

Historical CLI below. Use only the verification lines on existing runs.
DATA contains original CIFAR training batches. RUN is a trusted local
archive. Public verification needs no checkpoint blobs.

```bash
python -m experiments.phase17_coverage --smoke --data-dir "$DATA" --out "$SMOKE"
python -m experiments.phase17_coverage --seed 78 --data-dir "$DATA" --out "$RUN"
CUDA_VISIBLE_DEVICES='' python -m experiments.audit_phase17 "$RUN/summary.json" --local "$RUN" --data-dir "$DATA"
CUDA_VISIBLE_DEVICES='' python -m experiments.audit_phase17 artifacts/phase17_coverage/78/summary.json --data-dir "$DATA"
```

## Phase 17 replication

### First allocation • 31 December 2026 IST

[Frozen protocol](phase17-replication.md) at 97a20e4, SHA-256
`c51f2c9422c36edb29c1872023934b3fe40e6e9315d78586c5c5e4a016a8c801`.
[Execution selector](../experiments/phase17_replication.py) at d5447da,
SHA-256 `a1270b6d99c8f4dae641f92a2ee6145f80027cbff239f9007e7c47f67c2f5620`.
Unchanged pilot runner, sampling and audit digests above. Each manifest
uses the pilot's training-only split and source digests. Actual log order
and manifest order agreed. Summaries store replacement first by name
regardless of execution order. No rerun or pooling of seeds 78 or 978.

AC online, RTX 3050 Laptop 4 GiB, torch 2.11.0+cu130 AMP. All launches
started with no GPU processes, 0% utilization and 4 MiB used. At least
162 GiB free. Allocation started 01:48:19, training ended 02:51:48.
The internal timers of the three development pairs total 3,569.697 s.
No overlap or safety stop. The three pairs and reverse-order smoke
are archived locally at `phase17-replication/{smoke,79,80,81}`, about
172 MiB per directory. Each contains both final .pt states and arm
records. Each raw summary below contains the checkpoint SHA-256 values.

| Record | CPU state check | First arm | Start | Internal s | Max sampled °C |
|---|---|---|---|---:|---:|
|[979 smoke](../artifacts/phase17_replication/smoke/summary.json)|[CPU](../artifacts/phase17_replication/smoke/cpu.json)|cycle|01:50:05|11.870|42.69|
|[79](../artifacts/phase17_replication/79/summary.json)|[CPU](../artifacts/phase17_replication/79/cpu.json)|replacement|01:50:32|1188.349|49.81|
|[80](../artifacts/phase17_replication/80/summary.json)|[CPU](../artifacts/phase17_replication/80/cpu.json)|cycle|02:11:09|1192.454|49.69|
|[81](../artifacts/phase17_replication/81/summary.json)|[CPU](../artifacts/phase17_replication/81/cpu.json)|replacement|02:31:52|1188.895|50.16|

Smoke 979 passed with 16 updates, 2,048 wake and 256 replay images per
arm. Both CPU correct and wrong-pair counts agreed. Each of the six full
arms used 2,160 updates, 276,480 wake images, 55,296 replay images in
432 windows, 500 terminal slots and zero skips or probes. All three paired
initializations and all 15 paired task checks for wake, LR and
admission records passed. In all 12 replay tasks, label and crop-generator
hashes matched, while ID and transformed replay hashes changed. The
offline verifier reconstructed ordered replay draws, admissions and
coverage. It checked saved fingerprints, slots, momentum and CPU FP32
endpoints. CPU and CUDA count differences occurred only on 81 replacement.
CPU had one fewer correct in pair two and one more wrong-pair prediction
in each of pairs one and two. Retain all CUDA scores. These checks do
not establish identical per-image predictions or regenerate CUDA crops.

### Matched results

Global, earlier, newest and masked columns are percentages. Wrong counts
out-of-pair predictions on the 2,500-image development holdout.

| Seed | Arm | Global | Earlier | Newest | Masked | Wrong | Task timers s | Draw calls s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|79|replacement|44.32|35.10|81.2|80.72|1249|592.307|0.10503|
|79|cycle|44.08|34.55|82.2|80.20|1250|591.992|0.13665|
|80|replacement|47.16|38.10|83.4|83.32|1209|591.964|0.10798|
|80|cycle|45.76|35.80|85.6|81.52|1244|592.593|0.13709|
|81|replacement|45.52|37.40|78.0|81.32|1231|592.908|0.10427|
|81|cycle|46.16|37.10|82.4|83.88|1225|592.189|0.13680|

Mean draw time increased by 31.08 ms per full trajectory, from 105.76
to 136.84 ms. Task timers include evaluation and audit work before
checkpoint writes. First arms peaked at 536,582,656 allocated CUDA bytes,
second arms at 539,466,240 irrespective of sampler. Device peak sampled
712 MiB. As in the pilot, the transient 50-index permutation is 113
bytes and the Python RNG object is 2,552 bytes by shallow size. Neither
adds persistent slots. These sizes do not measure whole-process RSS.

Cycle minus replacement by true pair in order, percentage points for
accuracies and counts for wrong-pair differences.

| Seed | Global by pair | Masked by pair | Wrong by pair |
|---|---|---|---|
|79|+3.0, −2.0, −4.0, +0.8, +1.0|+3.0, −2.0, −3.4, +0.8, −1.0|−14, +13, +18, −3, −13|
|80|−1.6, −1.0, −1.2, −5.4, +2.2|+0.2, −3.6, −3.2, −2.6, +0.2|+10, +4, +2, +27, −8|
|81|−1.8, −2.2, +1.4, +1.4, +4.4|+0.2, +3.8, +4.6, +3.0, +1.2|+8, +20, −14, −4, −16|

Mean per-window exposure, measured as in the pilot. U32 and U128 are
distinct counts in the first 32 requests and the whole window. Gap is
the largest within-class exposure range over all windows.

| Seed / arm | U32 | U128 | Repeats | Variance | Gap |
|---|---:|---:|---:|---:|---:|
|79 replacement|29.806|95.961|32.039|0.65394|7|
|80 replacement|29.764|95.618|32.382|0.65375|7|
|81 replacement|29.935|95.745|32.255|0.65272|7|
|Each cycle arm|32|121|7|0.22353|1|

Cycle U128 by replay task was 100, 128, 128, 128 on each seed.
Both arms eventually used every resident in all tasks. All three
manipulations passed. See the task and per-class records for cumulative
exposure across resets.

### Interim decision and uncertainty

[Partial aggregation](../artifacts/phase17_replication/partial.json)
contains the six source-record digests, all paired changes and per-pair
intervals. Independently checked the log order, checkpoint digests,
count-derived differences, sample SDs and intervals for the five totals.

| Change | 79 | 80 | 81 | Mean | Sample SD | Descriptive 95% t interval |
|---|---:|---:|---:|---:|---:|---|
|Global pp|−0.24|−1.40|+0.64|−0.33|1.02|[−2.88, +2.21]|
|Earlier pp|−0.55|−2.30|−0.30|−1.05|1.09|[−3.76, +1.66]|
|Newest pp|+1.00|+2.20|+4.40|+2.53|1.72|[−1.75, +6.82]|
|Masked pp|−0.52|−1.80|+2.56|+0.08|2.24|[−5.49, +5.65]|
|Wrong count|+1|+35|−6|+10|21.93|[−44.48, +64.48]|

These intervals use three paired seeds with two degrees of freedom,
conditional on the shared development split. They are sensitive to
individual seeds and the normality assumption. The mean changes for
the first two pairs were −0.13 and −1.73 pp. Only 1/3 global and
0/3 earlier changes were positive. Neither sign requirement can reach
3/4. **Incomplete, no advancement.** Preserve seed 82 for the next
allocation to complete the prespecified record.

Historical training CLI used one empty output directory per run. Use
offline verification on completed runs. DATA denotes the CIFAR training
batches and RUN a trusted local archive. Public aggregation uses the
saved state audit records without loading the local checkpoint files.

```bash
python -m experiments.phase17_replication --data-dir "$DATA" run --smoke --out "$SMOKE"
python -m experiments.phase17_replication --data-dir "$DATA" run --seed "$SEED" --out "$RUN"
CUDA_VISIBLE_DEVICES='' python -m experiments.phase17_replication --data-dir "$DATA" verify "$RUN/summary.json" --local "$RUN"
F=artifacts/phase17_replication
CUDA_VISIBLE_DEVICES='' python -m experiments.phase17_replication --data-dir "$DATA" summarize "$F/79" "$F/80" "$F/81" | cmp - "$F/partial.json"
```

## Phase 17 closure

31 December 2026 IST. Seed 82 completed the [registered sequence](phase17-replication.md).
The first three records and their [partial summary](../artifacts/phase17_replication/partial.json)
remain unchanged. Use the [four-seed aggregation](../artifacts/phase17_replication/complete.json)
for the decision, SHA-256
`e34f55032327be6e27fb065ab8ee645e381f05b2d60c9903104cfa2155f2a3c3`.
The pilot and both smokes are excluded.

### Last allocation

Local and remote research HEAD cde3d99, identical registration, selector,
runner, verifier, source and split digests. The same 45 CPU tests passed
before launch. Rebuilding the first three records reproduced partial.json
byte for byte. The reverse-order smoke from the previous allocation still
applied. Only 82 ran. AC online, 162 GiB free, idle RTX 3050 Laptop with
4 MiB used, 38.84 °C. Cycle first at 02:57:02, replacement second, launcher
exit 03:16:55. Internal time 1,188.538 s. Peak sampled temperature 49.88 °C
and device use 712 MiB. Full four-pair internal time 4,758.235 s.

[Seed 82 summary](../artifacts/phase17_replication/82/summary.json) ·
[CPU checkpoint audit](../artifacts/phase17_replication/82/cpu.json).
Local archive `phase17-replication/82` holds cycle.pt, replacement.pt,
the manifest and individual arm JSON records, about 172 MiB. The summary
binds both checkpoints by SHA-256. No blobs or machine paths published.

| Arm | Global % | Earlier % | Newest % | Masked % | Wrong pair | Task timers s | Draw calls s | Peak allocated bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cycle |43.44|33.50|83.2|81.40|1,281|592.491|0.13522|536,582,656|
| Replacement |45.52|37.00|79.6|81.32|1,214|591.991|0.10830|539,466,240|

Global correct counts by pair were (171, 106, 141, 252, 416) versus
(180, 130, 166, 264, 398). Masked changes in pp were (−0.2, −0.8,
+2.6, −1.8, +0.6). Wrong-pair changes were (+11, +28, +35, +10, −17).
The FP32 CPU reload gave one more correct and one fewer wrong-pair
prediction in pair three for cycle and pair one for replacement. All
other pair counts matched. The registered CUDA readouts stand.

Each new arm matched 276,480 wake and 55,296 old images, 2,160 updates,
500 terminal slots and zero skips or probes. All paired initialization,
wake, admission, LR, ordered labels, crop RNG and residency checks passed.
Both ordered replay IDs and transformed replay hashes differed on each
replay task. CPU reconstruction verified ordered draws and coverage,
saved state fingerprints, finite momentum and checkpoint digests.
The audit does not regenerate CUDA transforms on CPU.

| Seed 82 | U32 | U128 | Repeats | Variance | Worst gap |
|---|---:|---:|---:|---:|---:|
| Cycle |32|121|7|0.22353|1|
| Replacement |29.755|95.551|32.449|0.66214|9|

U128 by task was 100, 128, 128, 128 versus 72.04, 95.38, 104.89,
109.90. Both arms covered all residents by task end. Across four seeds
mean U128 increased from 95.71875 to 121 and mean within-class exposure
variance fell from 0.65563 to 0.22353. Draw time averaged 106.40 ms
versus 136.44 ms per arm, about 30 ms extra. All four manipulations passed.

### Final contrasts and frozen gate

Cycle minus replacement. Accuracy changes are in pp. The last column
uses the sample SD across four independent paired seeds, t with three
degrees of freedom, conditional on this split. With four seeds these
descriptive intervals are sensitive to the normality assumption. No
image-level inference, window replication or interval-based decision.

| Change | 79 | 80 | 81 | 82 | Mean | SD | 95% t interval |
|---|---:|---:|---:|---:|---:|---:|---|
|Global|−0.24|−1.40|+0.64|−2.08|−0.77|1.21|[−2.69, +1.15]|
|Earlier|−0.55|−2.30|−0.30|−3.50|−1.6625|1.51|[−4.07, +0.75]|
|Newest|+1.00|+2.20|+4.40|+3.60|+2.80|1.51|[+0.40, +5.20]|
|Masked|−0.52|−1.80|+2.56|+0.08|+0.08|1.83|[−2.83, +2.99]|
|Wrong pair count|+1|+35|−6|+67|+24.25|33.66|[−29.31, +77.81]|
|Pair 1|+3.0|−1.6|−1.8|−1.8|−0.55|2.37|[−4.32, +3.22]|
|Pair 2|−2.0|−1.0|−2.2|−4.8|−2.50|1.62|[−5.08, +0.08]|
|Pair 3|−4.0|−1.2|+1.4|−5.0|−2.20|2.89|[−6.80, +2.40]|
|Pair 4|+0.8|−5.4|+1.4|−2.4|−1.40|3.15|[−6.40, +3.60]|
|Pair 5|+1.0|+2.2|+4.4|+3.6|+2.80|1.51|[+0.40, +5.20]|

| Preregistered criterion | Observed | Result |
|---|---|---|
|Four valid pairs and intended manipulation|4/4|Pass|
|Global mean ≥1 pp and ≥3 positive|−0.77, 1/4|Fail both|
|Earlier mean >0 and ≥3 positive|−1.6625, 0/4|Fail both|
|Newest mean ≥−1 and minimum ≥−3|+2.80, +1.00|Pass both|
|First two pair means each ≥−2|−0.55, −2.50|Pass first, fail second|

An independent count calculation checked all eight inequalities.
Global count changes (−6, −35, +16, −52) sum to −77 against a +100
threshold. Earlier changes (−11, −46, −6, −70) sum to −133. Newest
changes (+5, +11, +22, +18) sum to +56. Pair one and two summed to
−11 and −50 against floors of −40 each. All four log orders, eight
checkpoint byte digests, paired changes and intervals were rechecked.
**Complete, failed. Stop this variant and retain replacement ER6.**

Offline reproduction with the same CPU environment and original training
files, without retraining

```bash
F=artifacts/phase17_replication
CUDA_VISIBLE_DEVICES='' python -m experiments.phase17_replication --data-dir "$DATA" summarize "$F/79" "$F/80" "$F/81" "$F/82" | cmp - "$F/complete.json"
```

## Phase 18 head comparison

### Registration and execution

[Registration](phase18-registration.md) at e8e9a4b, against 01f1f4a.
[Runner](../experiments/phase18_head.py), [projection code](../experiments/phase18_projection.py)
and [tests](../experiments/test_phase18_head.py) at 5891e27.
The embedded manifests record all upstream source digests, the design,
training-only split, model environment and configuration. No overlap
with prior training seeds was found in the checked archives.

| Item | SHA-256 |
|---|---|
| Registration | `f51aa2e2e95af50e2ce54dc2fec71441a52b614099ca60cdc0092f225d80beb7` |
| Runner | `c45d86a3b67a4b55403b5d64a53d5050e660223b210744cd144eb53321256c48` |
| Projection | `dad30c0aeba0a9a9b834005229f53edd0c2d5fc413cb74cba0bdc23118df0aee` |
| [Seed 83 summary](../artifacts/phase18_head/83/summary.json) | `6df87c244b67d2cc9d25d050b2af91ef09b421ba14cde4fff6ec3cf5d0758ce7` |
| [CPU state audit](../artifacts/phase18_head/83/cpu.json) | `5c7fd6ca3e570808cbf4426aaf499e1ecc4ee8a46416708d08b1d3c6e268f566` |

31 December 2026 IST. AC on, RTX 3050 Laptop 4 GiB, PyTorch
2.11.0+cu130. CPU suite passed before CUDA. Synthetic checks used
autograd and centered finite differences for G (group), H (full CE)
and U (within pair), tested the Taylor bound over multiple step sizes
and recovered the four-logit loss increase of 0.240229 nats at zero
first-order dot. Tests distinguished the actual applied displacement
from LR times raw gradient and checked zero/inactive references, FP32
rounding, sham trajectory equivalence, momentum, BN counts, matched
matrix product counts and the four-triplet gate.

[Smoke 983](../artifacts/phase18_head/smoke/summary.json) began at
03:26:52 and took 17.295 s internal. All three arms completed 16 updates,
2,048 wake and 256 replay images, eight eligible updates, 48 added
products and 7,879,680 theoretical MACs each. Both projections activated.
Sham output and momentum checks had zero error. The [three CPU reloads](../artifacts/phase18_head/smoke/cpu.json)
matched correct and wrong-pair counts. This was a mechanics check only.

The slower mixed smoke block took 2.408 seconds over eight steps. Its
0.301 s/step exceeded the previous ER6 estimate. Applying it to all
6,480 training steps plus 30 seconds for startup gave about 1,980 s
before launch. There were 4,805 s left until the training cutoff.
The device was idle at 39.19 °C with 4 MiB used and 161 GiB free disk.
Seed 83 ran A then B then C from 03:27:38 to launcher exit at 03:57:45.
Internal elapsed time was 1,800.159 s. Sampled peak 49.88 °C, 712 MiB.
No safety stop, additional seed, official test, Kaggle or paid compute.

### Resource audit

Each arm used 2,160 optimizer steps, one training forward/backward per
step, 276,480 wake images, 55,296 old images, 500 terminal slots and
zero skips or probes. Each of 1,728 eligible updates computed all six
extra products, including inactive cases. That gives 10,368 added dense
products or **1,702,010,880 theoretical MACs per arm**, excluding other
operations. Each arm also evaluated 7,500 cumulative development image
presentations in 60 batches across five readouts. The losses reused
those same logits. Independent CPU verification is separate.

| Arm | Whole arm s | Timed head work s | Evaluation s | Peak allocated CUDA bytes |
|---|---:|---:|---:|---:|
| A sham |600.463|5.938|4.386|536,767,488|
| B full CE |599.649|5.865|4.259|539,651,072|
| C group |599.317|5.842|4.261|539,651,072|

The synchronized head regions cover pre-step snapshot, post-step
candidates, loss arithmetic, diagnostics, state checks and installation.
They occupied 0.97–0.99% of whole-arm time. The feature hook and initial
synchronization waits are outside these timers. All arms did this work.
There was no untimed-control training run from which to infer a net
slowdown. Timing differences here do not establish a speed advantage.
The logical raw-image buffer is 1,540,000 bytes including int64 labels.
The implementation stores 500 int64 source IDs (4,000 payload bytes,
excluding objects and the common data store). A padded FP32 feature
matrix is 65,664 bytes and each FP32 head matrix 20,520 bytes. Peaks
above include temporary calculations and optimizer allocations.

### Local mechanism on A only

Frozen replay-row candidate means over **all 1,728 eligible updates** on
the same sham trajectory. Changes are relative to each pre-step head,
in nats. U is within-pair CE. Angles exclude zero references, with all
1,728 defined on A. Mean angle was 0.17731 radians. Mean norm of the
ordinary proposed displacement was 0.043379.

| Candidate | Mean post G | ΔG | ΔH | ΔU | Active | Mean correction norm |
|---|---:|---:|---:|---:|---:|---:|
| A |0.234935|−0.009058|−0.012224|−0.003166|0|0|
| B |0.233552|−0.010440|−0.013752|−0.003312|493|0.002534|
| C |0.233035|−0.010958|−0.014074|−0.003116|558|0.003371|

C minus A was −0.001899648 nats. C minus B was −0.000517282.
The signs favor C locally for this seed. An independent reduction of
the task-level post-G sums reproduced both contrasts within 1e−12.
No selection by activity. The separately trained B and C trajectories
applied 642 and 718 active corrections respectively. Their own
candidate diagnostics are archived but do not enter this local test.

The exact projection is feasible before parameter rounding. With a
strict zero cutoff, on A the rounded B full-loss dot was negative 244
times and the rounded C group dot was negative 287 times. Among the
1,484 observed full-feasible B candidates, H rose 271 times. Among the
1,441 observed group-feasible C candidates, G rose 289 times. The
separately trained B and C arms had 305 and 362 negative dots on their
respective selected constraints. These are sign counts, with no tolerance,
second correction or claim that the violations are large. First-order
feasibility alone does not guarantee lower finite-step loss.

### Terminal persistence on seed 83

Unmasked ten-way percentages and old-example mean losses in nats.
Earlier covers 2,000 examples, newest 500. Masked accuracy is diagnostic.

| Trained arm | Global | Earlier | Newest | Masked | Earlier G | Earlier H | Earlier U |
|---|---:|---:|---:|---:|---:|---:|---:|
| A |47.92|39.00|83.60|82.44|2.933030|3.760999|0.827969|
| B |45.20|35.35|84.60|82.44|3.007765|3.890133|0.882368|
| C |46.96|38.00|82.80|82.00|2.939188|3.787428|0.848240|

| Arm | Correct by pair / 500 | Masked % by pair | Old→new | New→old | Old→other old | Wrong pair |
|---|---|---|---:|---:|---:|---:|
| A |171, 134, 200, 275, 418|86.6, 71.2, 76.2, 88.4, 89.8|569|37|566|1,172|
| B |171, 117, 161, 258, 423|88.0, 71.4, 75.4, 87.6, 89.8|614|29|586|1,229|
| C |179, 118, 184, 279, 414|86.0, 68.0, 75.6, 91.0, 89.4|585|39|575|1,199|

| Contrast | Global pp | Earlier pp | Newest pp | Earlier G | Pair changes pp |
|---|---:|---:|---:|---:|---|
| C−A |−0.96|−1.00|−0.80|+0.006158|+1.6, −3.2, −3.2, +0.8, −0.8|
| C−B |+1.76|+2.65|−1.80|−0.068576|+1.6, +0.2, +4.6, +4.2, −1.8|

C finished behind A in global accuracy and had higher earlier G.
Against B it improved global accuracy and earlier G but lost 1.80 pp
on newest. The safeguards apply to four-seed means. [Partial decision](../artifacts/phase18_head/partial.json)
is **incomplete, no advancement**. One matched triplet cannot estimate
between-seed variation. The next prescribed order is 84 BCA.

### Independent checks and reproduction

All arms matched initialization and all five task records for ordered
wake and replay hashes, labels, augmentations, rates, admissions and
residents. Each BN counter matched updates. The sham head, candidate
installation and head momentum-buffer checks recorded zero error.
The offline verifier reproduced replay IDs, labels and admissions,
validated saved bytes, model fingerprints, slot digests and finite
momentum, and scored all final states on CPU. FP32 CPU differed from
CUDA only for A pair four (one fewer correct, one more wrong-pair
decision). Keep the original CUDA scores. A separate count check verified
all three checkpoint hashes, order, MAC accounting, confusion directions,
paired changes and old G contrasts. The audit uses streamed diagnostic
sums. It cannot replay individual candidate matrices or regenerate CUDA
augmentations from those sums. No bitwise CPU/CUDA equivalence claim.

Local archive keys `phase18-head/{smoke,83}` retain manifests, individual
JSON records, final A.pt, B.pt and C.pt with optimizer and reservoir
state, about 257 MiB per directory. Raw summaries include checkpoint
digests. Historical execution and offline audit commands below. Never
repeat completed seeds. DATA is the CIFAR training directory, RUN a
trusted local archive. The public summary command requires no model blobs.

```bash
python -m experiments.phase18_head --data-dir "$DATA" run --smoke --out "$SMOKE"
python -m experiments.phase18_head --data-dir "$DATA" run --seed 83 --out "$RUN"
CUDA_VISIBLE_DEVICES='' python -m experiments.phase18_head --data-dir "$DATA" verify "$RUN/summary.json" --local "$RUN"
F=artifacts/phase18_head
CUDA_VISIBLE_DEVICES='' python -m experiments.phase18_head --data-dir "$DATA" summarize "$F/83" | cmp - "$F/partial.json"
```

## Phase 18 second allocation

31 December 2026 IST. [Registration](phase18-registration.md) and all
[seed 83 provenance](#phase-18-head-comparison) unchanged at 5e418b7.
CPU regressions passed and the first partial summary reproduced exactly.
No repeat of smoke 983 or seed 83. The three-seed summary is separate
from the original one-seed file. A is sham ER6, B projects against full
CE and C projects against correct-pair mass loss G.

| Raw record | CPU reload | Order | Launch | Internal s | Launch °C | Max sampled °C |
|---|---|---|---|---:|---:|---:|
| [84](../artifacts/phase18_head/84/summary.json) | [84](../artifacts/phase18_head/84/cpu.json) | BCA |04:03:32|1800.706|39.31|49.78|
| [85](../artifacts/phase18_head/85/summary.json) | [85](../artifacts/phase18_head/85/cpu.json) | CAB |04:34:36|1801.818|41.47|49.75|

Preflight at 04:02:56. Both launches were on AC with 161 GiB free,
idle RTX 3050 Laptop 4 GiB, 4 MiB used, no competing process. Seed 84
passed local verification before seed 85. At that check 3,199 s remained
until the training cutoff versus a 2,251 s allowance including 20% pace
margin and verification time. Last launcher exit 05:04:43. Combined
internal time 3,602.524 s, no overlapping jobs. Both peaked at 712 MiB
sampled device usage. The local keys `phase18-head/{84,85}` each hold
about 257 MiB including all three terminal snapshots, reports and manifest.

### Matching, resources and endpoint audit

Each of the six arms had 2,160 training forwards, backwards and optimizer
steps, 276,480 wake and 55,296 replay images, 500 terminal slots, zero
skips or probes. Initialization and all five task records within each
triplet matched for ordered wake and replay identities, labels, transformed
tensors, positional RNG, LR, admissions and residents. The original
verifier reconstructed replay draws on CPU and checked state hashes,
metadata, momentum finiteness and slot digests. The independent check
verified execution order, all six file digests, counts, terminal contrasts
and local effects recomputed from the task-level sums.

Every arm made all six added products at 1,728 eligible steps, including
inactive cases. That is 10,368 products and 1,702,010,880 theoretical
MACs per arm. Timing definitions and memory accounting follow seed 83.
The measured head regions exclude feature hook and initial wait time.
There is no uninstrumented run for net slowdown estimation.

| Seed / arm | Whole arm s | Head work s | Evaluation s | Peak allocated bytes |
|---|---:|---:|---:|---:|
|84 B|600.606|5.922|4.386|536,767,488|
|84 C|599.634|5.860|4.260|539,651,072|
|84 A|599.752|5.877|4.260|539,651,072|
|85 C|601.538|5.959|4.386|536,767,488|
|85 A|599.899|5.874|4.260|539,651,072|
|85 B|599.573|5.888|4.258|539,651,072|

Both B CPU reloads matched all CUDA correct and wrong-pair counts.
For 84 A CPU had one extra wrong-pair error in pair two. For 84 C CPU
had one more correct and one fewer wrong-pair error in pair two. For
85 A CPU had one fewer correct and one extra wrong-pair error in pair
two. For 85 C CPU had one fewer correct in pair five. All other counts
agreed. Retain the registered CUDA figures. No bitwise equivalence claim.

### Frozen rows and displacement checks

Each row uses all 1,728 eligible steps on **A only**. G in nats is the
mean after each rounded candidate head on identical detached features.
The final two columns give active counts for the two references on A.

| Seed | G(A) | G(B) | G(C) | C−A | C−B | B active | C active |
|---|---:|---:|---:|---:|---:|---:|---:|
|83|0.234935|0.233552|0.233035|−0.001900|−0.000517|493|558|
|84|0.235140|0.233802|0.232627|−0.002513|−0.001175|539|587|
|85|0.266894|0.265041|0.264165|−0.002729|−0.000876|469|565|

For the following checks, B refers to the full CE dot and H loss, C to
the group dot and G loss. Feasible means a nonnegative dot **after**
rounding. Rises count loss increases among those feasible. The first
four rows describe hypothetical candidates on A. The last four use the
actual selected projection along its own trajectory.

| Seed / trajectory / candidate | Active | Negative dot | Feasible | Rises | Mean correction norm |
|---|---:|---:|---:|---:|---:|
|84 A B|539|288|1440|264|0.002597|
|84 A C|587|299|1429|300|0.004072|
|85 A B|469|245|1483|248|0.003031|
|85 A C|565|292|1436|290|0.004323|
|84 B B|698|354|1374|356|0.004587|
|84 C C|833|394|1334|449|0.008944|
|85 B B|677|329|1399|359|0.004879|
|85 C C|714|360|1368|366|0.007725|

All sham, head installation and momentum errors were zero. Independent
reduction checked active/negative counts, feasible rises, loss identities
and residuals against archived sums. An additional CPU arithmetic check
used 32 synthetic FP32 designs with fixed generator seed 440018. For
both references it recomputed d in FP64, cast W−d to FP32, and compared
the installed candidate and observed dot with the implementation. All
64 agreed, including 31 active cases with 22 negative post-rounding
dots. These synthetic counts are outside the study. Individual training
matrices are discarded by design, so the audit cannot recompute each
training dot from raw feature rows or infer violation size from sign.

### Terminal results and interim uncertainty

Percentages on 2,500 unmasked examples, except masked and loss columns.
Earlier losses in nats use 2,000 earlier images. The preceding seed 83
section gives its raw counts. Confusion columns are numbers of predictions.

| Seed / arm | Global | Earlier | Newest | Masked | Earlier G / H / U | Old→new | New→old | Old→other old |
|---|---:|---:|---:|---:|---|---:|---:|---:|
|84 A|44.76|34.90|84.2|82.60|3.089418 / 3.991487 / 0.902069|649|36|579|
|84 B|44.12|34.45|82.8|82.32|3.056368 / 3.874079 / 0.817711|626|39|612|
|84 C|44.00|33.90|84.4|80.72|3.067887 / 3.996585 / 0.928698|696|30|554|
|85 A|44.04|34.70|81.4|81.08|2.921656 / 3.821375 / 0.899719|625|43|605|
|85 B|46.40|37.45|82.2|81.08|2.994330 / 3.840213 / 0.845884|633|35|547|
|85 C|45.20|35.40|84.4|80.76|3.047277 / 3.942130 / 0.894853|645|34|569|

| Seed / arm | Global % by pair | Masked % by pair |
|---|---|---|
|84 A|29.6, 19.6, 30.2, 60.2, 84.2|84.2, 71.6, 75.8, 91.0, 90.4|
|84 B|30.4, 20.6, 32.0, 54.8, 82.8|86.4, 71.0, 76.4, 88.2, 89.6|
|84 C|26.6, 21.0, 31.0, 57.0, 84.4|84.2, 70.0, 70.6, 89.4, 89.4|
|85 A|26.2, 25.8, 34.6, 52.2, 81.4|82.6, 72.4, 74.0, 88.0, 88.4|
|85 B|29.6, 27.8, 35.2, 57.2, 82.2|85.0, 69.8, 74.2, 89.0, 87.4|
|85 C|31.6, 25.0, 31.8, 53.2, 84.4|83.2, 69.6, 72.8, 89.0, 89.2|

[Three-triplet aggregation](../artifacts/phase18_head/partial_83_85.json)
retains the original one-seed snapshot separately. The locked CLI
withholds summary statistics until all four. A [descriptive supplement](../artifacts/phase18_head/intervals_83_85.json)
binds the partial file by digest and gives all individual values, signs,
ranges, sample SDs and intervals, including each pair. Use only paired
seed differences. Intervals are mean ± √(722/39) × sample SD / √3,
the exact two-sided 95% Student t calculation for two degrees of freedom.
These depend on the normality assumption and shared split. No interval
or step-level count determines advancement.

| Contrast | 83 | 84 | 85 | Mean | 95% t interval |
|---|---:|---:|---:|---:|---|
| C−A local G |−0.001900|−0.002513|−0.002729|−0.002381|[−0.003450, −0.001312]|
| C−B local G |−0.000517|−0.001175|−0.000876|−0.000856|[−0.001675, −0.000038]|
| C−A terminal earlier G |+0.006158|−0.021531|+0.125620|+0.036749|[−0.157511, +0.231009]|
| C−B terminal earlier G |−0.068576|+0.011519|+0.052947|−0.001370|[−0.154836, +0.152096]|
| C−A global pp |−0.96|−0.76|+1.16|−0.187|[−3.09, +2.72]|
| C−B global pp |+1.76|−0.12|−1.20|+0.147|[−3.57, +3.87]|
| C−A earlier pp |−1.00|−1.00|+0.70|−0.433|[−2.87, +2.00]|
| C−B earlier pp |+2.65|−0.55|−2.05|+0.017|[−5.95, +5.98]|
| C−A newest pp |−0.8|+0.2|+3.0|+0.80|[−4.09, +5.69]|
| C−B newest pp |−1.8|+1.6|+2.2|+0.667|[−4.69, +6.03]|
| C−A masked pp |−0.44|−1.88|−0.32|−0.88|[−3.04, +1.28]|
| C−B masked pp |−0.44|−1.60|−0.32|−0.787|[−2.54, +0.97]|
| C−A wrong pair |+27|+16|−25|+6|[−62.08, +74.08]|
| C−B wrong pair |−30|+3|+33|+2|[−76.28, +80.28]|

**Incomplete, no advancement.** Neither global comparison can reach
three wins. C also lost masked accuracy to both controls on every seed.
Seed 86 CBA remains for the next allocation to complete the record.
Reproduce the interim summary with the prior offline setup and

```bash
F=artifacts/phase18_head
CUDA_VISIBLE_DEVICES='' python -m experiments.phase18_head --data-dir "$DATA" summarize "$F/83" "$F/84" "$F/85" | cmp - "$F/partial_83_85.json"
```

## Phase 18 closure

**Four complete triplets. Stop group-mass head projection and keep ordinary
replacement ER6 (sham A) as reference.** The local comparison passed.
Both persistence comparisons failed the mean gain, win count and earlier
group-loss requirements. No seed was replaced or selected by outcome.

[Registration](phase18-registration.md) · [86 CUDA](../artifacts/phase18_head/86/summary.json) ·
[86 CPU](../artifacts/phase18_head/86/cpu.json) · [Frozen decision](../artifacts/phase18_head/complete.json) ·
[Independent calculations, including pair intervals](../artifacts/phase18_head/intervals_83_86.json)

### Recovery and final execution

On 31 December 2026 IST the recovered 84 and 85 records matched the
expected SHA-256 values below. The original 83–85 summaries and CPU
reports matched the staged bytes. Rechecking final model digests, order,
stream records, exposures, rounding identities and the three-seed
aggregation recovered the same partial. Published and verified e1afe0e
before launching 86. No new smoke or rerun of a completed seed.

| Seed | CUDA summary SHA-256 |
|---|---|
|84|`92cb8ea49050df18df8a82c6b711cc492ae9d89554772d2bf614b6ac2897e49c`|
|85|`4faa74dc9a3d4e186383ed209836b5ede6ad89cd6687eead559476a2f5789e4b`|
|86|`3d954b8c0d098875ead7b4f0feb88a98b145bb8eea595a3d19f4e76ae86914b0`|

The [original source hashes](#registration-and-execution) matched all
four reports. The CPU regression command and output follow.

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest experiments.test_phase18_head experiments.test_phase17_replication \
  experiments.test_phase17_coverage experiments.test_phase16_replication \
  experiments.test_phase16_duration experiments.test_phase15_calibration \
  experiments.test_phase10_training experiments.test_phase10_balance \
  experiments.test_phase12_fixed_placement experiments.test_phase13_momentum \
  experiments.test_phase14_distillation experiments.test_matched_placement \
  experiments.test_memory_margin_math experiments.test_pair_competition \
  experiments.test_group_offset_calibration
```

```text
----------------------------------------------------------------------
Ran 51 tests in 14.463s

OK
verified per arm 16 wake 8 replay
```

The separate 64-case post-cast check reproduced 31 active projections
and 22 negative rounded dots. No tolerance or repair was applied.

Preflight began 06:22:20. No existing seed 86 or competing process.
AC on, 161 GiB free, RTX 3050 Laptop idle at 36.47 °C and 4 MiB.
At launch 5,032 s remained to the training cutoff against a 2,255 s
allowance. CBA ran serially from 06:23:28 to 06:53:39. Internal time
1,801.641 s. Across 347 device samples the peaks were 49.62 °C and
712 MiB. No guard fired. Local archive `phase18-head/86` is 257 MiB,
including the manifest, three arm records, final A.pt, B.pt and C.pt,
summary and CPU report. Only the terminal states are retained per arm.
No model blobs in Git. No official test, paid compute or cloud job.

| 86 arm | Arm s | Head s | Eval s | Allocated peak bytes | Global % | Earlier % | Newest % | Masked % | Wrong pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C |601.260|5.899|4.403|536,767,488|43.44|34.25|80.20|79.72|1,255|
| B |599.904|5.831|4.258|539,651,072|42.08|32.75|79.40|77.88|1,295|
| A |599.716|5.838|4.259|539,651,072|42.80|33.20|81.20|79.68|1,273|

| 86 arm | Ten-way by true pair (%) | Masked by pair (%) | Earlier→new / new→earlier / earlier→other earlier | Earlier G / H / U (nats) |
|---|---|---|---|---|
| C |30.2, 19.0, 36.4, 51.4, 80.2|84.2, 68.4, 73.0, 86.8, 86.2|645 / 38 / 572|3.091783 / 4.132553 / 1.040770|
| B |27.2, 18.8, 32.0, 53.0, 79.4|83.8, 65.2, 67.2, 86.6, 86.6|632 / 47 / 616|2.996769 / 4.086501 / 1.089732|
| A |28.2, 19.6, 35.0, 50.0, 81.2|85.8, 65.2, 71.4, 88.6, 87.4|634 / 40 / 599|3.078096 / 4.134772 / 1.056676|

C gained 0.64 pp globally over A but lost 0.60 on pair two and 1.00
on pair five. Against B the global gain was 1.36 pp with a 1.60 pp
loss on pair four. CPU FP32 verification took 45.139 s. B and C counts
matched CUDA. A had one fewer correct and one extra wrong-pair error
on pair three. Earlier reload differences remain in the preceding
entries. All decisions use the original CUDA endpoints.

### Seed 86 mechanics

The independent CPU verifier reconstructed the ordered draws and checked
checkpoint contents. All five task records matched across the arms for
wake, replay, labels, crops, transformed tensors, learning rates,
admissions and slots, with the same initial weights. Each arm used
2,160 updates and forward/backward pairs, 276,480 wake and 55,296 old
presentations, 500 final slots, zero skips and zero probes. All 1,728
eligible steps paid for six head products. All sham, copy and momentum
errors were zero. The supplementary audit recomputed local changes from
the four task sums, checked the residual identities, aggregate bounds
and rounded feasibility counts, and reconstructed the terminal contrasts
from counts. Individual step tensors are not retained for retrospective
recomputation of every dot product.

| Trajectory | Mean angle rad | B active / feasible / rises | C active / feasible / rises |
|---|---:|---|---|
|C|0.194525|673 / 1,380 / 342|756 / 1,331 / 364|
|B|0.190233|573 / 1,446 / 324|664 / 1,410 / 356|
|A|0.191893|490 / 1,500 / 293|583 / 1,418 / 278|

Feasible means nonnegative rounded dot against that candidate's own
reference. Rises count feasible steps increasing that reference loss.
On A, the candidate group losses were A 0.252984423, B 0.251630070 and
C 0.249791192. All steps enter the contrast, including inactive ones.

### Four-seed decision

| Seed | Order | A global % | B global % | C global % | C−A pp | C−B pp |
|---|---|---:|---:|---:|---:|---:|
|83|ABC|47.92|45.20|46.96|−0.96|+1.76|
|84|BCA|44.76|44.12|44.00|−0.76|−0.12|
|85|CAB|44.04|46.40|45.20|+1.16|−1.20|
|86|CBA|42.80|42.08|43.44|+0.64|+1.36|
|Mean| |44.88|44.45|44.90|+0.02|+0.45|

Each interval is descriptive, mean ± 3.1824463 × sample SD / 2 over
four paired seeds. The same development set is used throughout. No
image-, task- or step-level replication. Local losses compare rounded
candidates on A. Terminal losses compare trained models on 2,000 earlier
development images. Accuracy changes are percentage points.

| Outcome | C−A mean [95%] | C−B mean [95%] |
|---|---|---|
| Local G |−0.002584 [−0.003439, −0.001729]|−0.001102 [−0.001993, −0.000210]|
| Terminal earlier G |+0.030983 [−0.072260, +0.134227]|+0.022726 [−0.088282, +0.133734]|
| Global |+0.02 [−1.64, +1.68]|+0.45 [−1.72, +2.62]|
| Earlier |−0.0625 [−1.80, +1.67]|+0.3875 [−2.95, +3.72]|
| Newest |+0.35 [−2.58, +3.28]|+0.70 [−2.10, +3.50]|
| Masked |−0.65 [−1.99, +0.69]|−0.13 [−2.41, +2.15]|
| Wrong pair count |0 [−40.40, +40.40]|−8.5 [−61.35, +44.35]|

Both local signs passed, as did both −1 pp earlier and newest floors.
Both mean gains missed +1 pp, both win counts were 2/4 against a
minimum of 3/4, and both earlier G changes had the wrong sign. The
independent calculation agreed on all twelve conditions. The mean
C−A global changes by pair were +1.50, −0.80, −0.95, 0.00 and +0.35 pp.
C−B changes were +0.70, −0.50, +1.15, +0.20 and +0.70 pp.

Averaging over seeds hides a directional cost. C incurred 23.5 more
earlier→new errors than A, with an increase on all four seeds, offset
by 19.75 fewer earlier→other earlier and 3.75 fewer new→earlier errors.
Local within-pair loss rose against both controls on every seed. On A,
1,157 of 5,724 rounded group-feasible C steps increased group loss
versus the pre-step head. These are diagnostics, outside the decision.

All twelve arms together used 25,920 optimizer updates, 3,317,760 wake
and 663,552 replay presentations, 124,416 extra head products and
20,424,130,560 theoretical added MACs. Internal triplet times sum to
7,204.324 s, including 70.591 s in measured head regions and 51.634 s
of evaluation. The head timing excludes some instrumentation and does
not measure net overhead against an uninstrumented control.

### Reproduction

Use the [original environment and data](#phase-18-head-comparison).
The historical run command ended in `run --out "$LOCAL/86" --seed 86`.
Do not relaunch it. For read-only verification with trusted local states,
repeat the first pipeline for each seed. The second needs only the
training split and tracked evidence.

```bash
set -o pipefail
F=artifacts/phase18_head
CUDA_VISIBLE_DEVICES='' python -m experiments.phase18_head --data-dir "$DATA" verify "$F/86/summary.json" --local "$LOCAL/86" | cmp - "$F/86/cpu.json"
CUDA_VISIBLE_DEVICES='' python -m experiments.phase18_head --data-dir "$DATA" summarize "$F/83" "$F/84" "$F/85" "$F/86" | cmp - "$F/complete.json"
```

The first pipeline reproduced all four CPU reports byte for byte on a
final pass over the twelve states. The second matched the complete report
byte for byte. The interval supplement uses
the same seed unit and unrounded differences. Compute local G, H and U
from sums of C minus the comparison candidate's loss change on A divided
by 1,728. Compute earlier losses from the first four terminal pair rows.
For pair accuracies divide correct-count differences by five. Sum the
ten-class histograms by predicted and true pair to recover error directions.

## Phase 19 mechanics

31 December 2026 IST. [Registration](phase19-registration.md) and
[runner](../experiments/phase19_logits.py) committed at 7772bf9 before
smoke. Starting point 038a32a. [Target and gate code](../experiments/phase19_metrics.py)
and [tests](../experiments/test_phase19_logits.py). The runner records
the original ER6 digests, environment and training-only split. No new
method selection. Preflight at 07:02:18 showed AC online, idle RTX 3050
Laptop at 37 °C and 4 MiB, 160 GiB free and no competing job or earlier
Phase 19 archive. CPU schedule reconstruction confirmed all 400 earlier
residents stay in place for each full plan 87–90. No held image overlapped.

| File | SHA-256 |
|---|---|
|Registration|`f6567ae89b4f993be26e2476c8ec94b08349dca9f5a1ea0332a58bf0db376903`|
|Runner|`1fac25f9fa9a2606f871118f4cf441fb7d6018ea345d861def43ec5ffc78a557`|
|Metrics|`592d78633a4792f4e0c552863583b7341a91ec2f9965dc2a09d73aec029ae47c`|
|[Smoke 987](../artifacts/phase19_logits/smoke/summary.json)|`1556d5df988e9601bbdbd76a8527d5cf5818e02de62d95ffc843749f10b0b87e`|
|[CPU verification](../artifacts/phase19_logits/smoke/cpu.json)|`72501a3ddd2011f2559ef5ac4a79007386dde6dd4066b2a88f7c9a81d659f021`|

Prepend `experiments.test_phase19_logits` to the CPU module list in
[Phase 18 closure](#phase-18-closure). Tests include the centered bound,
duplicate admission, eviction, corruption, MSE gradient and scaling,
exact zero-weight model and momentum equality, diagnostic pairing and
incomplete gates. Output ended with

```text
----------------------------------------------------------------------
Ran 59 tests in 14.466s

OK
verified per arm 16 wake 8 replay
```

CUDA smoke 987 ran AD at 07:07:16 for 12.303 s internal. Excluded
from inference. Each arm used 16 updates, 2,048 wake, 256 replay,
eight MSE steps, 200 slots, two resident forwards, three development
forwards and no skips. The synthetic CUDA sham loss and gradient
matched exactly. Peak sampled temperature 41.84 °C and memory 712 MiB.
Both local states and target sidecars verified on CPU in 5.695 s.
CPU correct and wrong-pair counts agreed exactly with CUDA. Eight
independent in-memory tamper checks rejected altered positions, wake,
residents, eligible counts, target stream, target digest, crop RNG
and development margin. No archive was altered.

Slowest smoke training loop 2.486376 s for eight steps. Using 0.3108
s per update, slower than measured ER6, gives 1,732 s rounded up for
4,320 updates with the registered 20% and 120 s allowances. Require
that budget, AC, a fresh idle GPU and a new output directory before
launch. Historical smoke command used `python -m experiments.phase19_logits
--data-dir "$DATA" run --smoke --out "$SMOKE"`. Do not repeat.

## Phase 19 seed 87

**One of four paired development seeds. Decision pending.** First full
run at the verified remote commit 716d896, including the source and
[registration](phase19-registration.md) at 7772bf9. [Smoke and
provenance](#phase-19-mechanics) above. A is class-balanced replacement
ER6 with zero-weight historical loss. D is the shared-batch DER++
adaptation with λ=0.2. Both compute the full graph. This study compares
ordinary replay objectives. No dedicated consolidation is involved.

| Record | SHA-256 |
|---|---|
|[Original CUDA summary](../artifacts/phase19_logits/87/summary.json)|`0fc52839124624ab42096fbdcfc0a8ad34dbbfb4770e3ef4edab97f0c0d3721c`|
|[CPU reload](../artifacts/phase19_logits/87/cpu.json)|`6d7631cc5ac6d62462fd9312380f52e51759712f1bc9ad1c346697059f861282`|
|[Partial decision](../artifacts/phase19_logits/partial_87.json)|`b87c03d795c632080e71cf725eae0b7a1909c7ca4e4a8642933db838ecf44bf3`|

### Execution and audit

31 December 2026 IST. Preflight confirmed a clean detached checkout
matching the remote, matching smoke source digests, no prior 87 output,
no competing job, AC online, 160 GiB free and an idle RTX 3050 Laptop
at 37.28 °C and 4 MiB. At launch 4,715 s remained to cutoff versus
1,732 s required. AD ran 07:08:43–07:28:46. Internal time 1,194.225 s.
Peak across 230 device samples was 49.78 °C and 712 MiB. No safety stop,
other training, official test access, Kaggle or paid compute.

Each arm used 2,160 training forwards, backwards and optimizer updates.
Every BN counter matched. There were 276,480 wake and 55,296 replay
presentations, 1,728 MSE evaluations over 552,960 scalar residuals,
zero AMP skips, 60 development forwards over 7,500 images and eight
resident forwards over 800 images. Training, replay and held IDs were
checked for the prescribed membership. Initialization, ordered wake
and replay IDs, labels, transformed tensors, replay crop RNG, rates,
reservoir transitions, resident positions and first occurrence
positions matched. Task one target bytes matched before the objectives
diverged. Later targets are arm-specific.

The runner restored both final states and target files. The offline CPU
check took 31.574 s and matched **all** CUDA correct and wrong-pair counts.
A separate audit used the pinned wake plan and reimplemented class-wise
reservoir sampling and window draws. It verified every first position,
admission hash, delivered target stream, ID and label stream, final
slot and checkpoint digest, exact FP16-to-FP32 target representation,
BN counters, all 400 stable earlier IDs and zero overlap with the
development partition. It reconstructed target error counts from saved
vectors, terminal confusion from histograms, and all paired differences
from task-level data. Scalar readouts cannot regenerate individual
past logits or independently replay earlier GPU forwards. No such
reconstruction is claimed.

### Terminal accuracy and confusion

| Readout | A | D | D−A |
|---|---:|---:|---:|
| Global Class-IL % |41.92|42.24|+0.32 pp|
| Earlier % |32.35|36.55|+4.20 pp|
| Newest % |80.20|65.00|−15.20 pp|
| Masked % |81.72|78.16|−3.56 pp|
| Earlier→newest |723|309|−414|
| Newest→earlier |43|120|+77|
| Earlier→different earlier |560|814|+254|
| All wrong-pair errors |1,326|1,243|−83|
| Wrong class inside the correct predicted pair |126|201|+75|

D got 84 more earlier images right and 76 fewer newest images right.
The net difference was eight of 2,500. The 414 fewer earlier→newest
errors alone substantially overstate the global change. The within-pair
error row above conditions on predicting the correct pair and differs
from the oracle-masked readout, which covers all images.

| True pair | A global % | D global % | Change pp | A masked % | D masked % |
|---|---:|---:|---:|---:|---:|
|0–1|28.0|42.4|+14.4|85.8|82.6|
|2–3|21.4|25.8|+4.4|72.8|65.4|
|4–5|29.0|32.4|+3.4|75.8|73.0|
|6–7|51.0|45.6|−5.4|86.4|85.8|
|8–9|80.2|65.0|−15.2|87.8|84.0|

### Stability and transfer

All changes below use the same earlier IDs at their own task endpoint
and at the end of task five. Resident means cover 400 examples.
Development means cover 2,000 disjoint examples. The newest margin is
true logit minus the larger of logits 8 and 9. The within margin uses
the paired rival.

| Population and margin | A acquisition → final | D acquisition → final | A change | D change | D−A change |
|---|---|---|---:|---:|---:|
|Resident newest|16.7174 → 7.1941|9.1021 → 8.1596|−9.5233|−0.9425|+8.5807|
|Dev newest|17.1390 → −1.0306|9.1337 → 1.9117|−18.1696|−7.2220|+10.9476|
|Resident within|2.6690 → 16.2200|2.2530 → 3.6709|+13.5510|+1.4180|−12.1330|
|Dev within|2.6364 → 6.0663|2.1841 → 1.3367|+3.4299|−0.8474|−4.2773|

D had smaller newest margins at acquisition. Its terminal advantages
were only 0.9654 on residents and 2.9423 on development. Differences
in scale and initial quality matter when interpreting the larger
change contrasts. Neither drift nor a change in accuracy identifies
a causal mechanism here.

| Earlier resident target diagnostic | A | D |
|---|---:|---:|
| Terminal centered squared distance per image |561.3558|69.1692|
| Terminal raw MSE per entry |56.1379|6.9174|
| Incorrect at first presentation |233/400 (58.25%)|279/400 (69.75%)|

The four registered advantages were +492.1866 centered distance
reduction, +8.5807 resident margin change, +10.9476 development margin
change and 414 fewer earlier→newest errors. All four signs were
favorable on this pair. D also followed substantially more initially
incorrect targets. Its smaller distance to its own targets cannot be
read as closer agreement with ground truth. The global gain is below
+1 pp and the newest and masked losses exceed 1 pp on this seed. The
gates apply to four-seed means and win counts. No interval, gate
decision, retuning or promotion from a single pair.

### Matched cost and archive

| Measurement | A | D |
|---|---:|---:|
| Arm seconds |595.417|595.065|
| Training loop seconds |588.655|588.438|
| Target handling inside loop, s |1.243|1.374|
| Resident readout seconds |0.490|0.490|
| Development readout seconds |4.322|4.259|
| Peak allocated CUDA bytes |536,589,824|539,473,408|
| Mean old training MSE |63.8173|8.0553|

Target handling includes copies, target lookup, transfer checks and
admission. Loss and gradient work stays in the training loop. Measured
times include synchronization and instrumentation. There is no
unmodified no-target timing arm. Both arms pay 1,560,000 logical
bytes at 500 slots, including 20,000 FP32 target bytes and 4,000
label bytes. Pending 512-row targets take 20,480 bytes. Each eligible
window assembles a 5,120-byte FP32 target batch, transfers it to CUDA
and checks a copy back, 2,211,840 payload bytes per direction over 432
windows. A transient 128-row wake slice is copied into the pending
buffer at every step. Additional terminal charges per arm are 4,000
bytes of source indices and 4,000 nominal int64 position bytes.
The two Python maps measured 73,904 bytes shallow, the current task's
seen set 524,504 shallow. These exclude objects they reference. Training
data and label cache 154,000,000 bytes, optimizer momentum 44,695,848
bytes. These measurements do not sum to process peak memory.

Local key `phase19-logits/87` holds about 172 MiB. Each final model,
optimizer, RNG and memory file is 89,644,515 bytes. Each target sidecar
is 136,907 bytes serialized. Only terminal task-boundary states survive.
Manifests, arm reports, logs and thermal records stay local. The
sanitized tracked JSON contains endpoint summaries and file digests.

### Reproduction without training

The historical entry point was `python -m experiments.phase19_logits
--data-dir "$DATA" run --out "$LOCAL/87" --seed 87`. Do not relaunch
a completed seed. In the same environment use the first pipeline only
with trusted local snapshots. The second works from the tracked
artifacts and CIFAR-10 training files alone. Its output matched byte
for byte.

```bash
set -o pipefail
F=artifacts/phase19_logits
CUDA_VISIBLE_DEVICES='' python -m experiments.phase19_logits --data-dir "$DATA" verify "$F/87/summary.json" --local "$LOCAL/87" | cmp - "$F/87/cpu.json"
CUDA_VISIBLE_DEVICES='' python -m experiments.phase19_logits --data-dir "$DATA" summarize "$F/87" | cmp - "$F/partial_87.json"
```

Remaining orders are 88 DA, 89 AD and 90 DA in later allocations.

## Phase 19 seed 88

[CUDA summary](../artifacts/phase19_logits/88/summary.json) · [CPU audit](../artifacts/phase19_logits/88/cpu.json) ·
[Paired results through 88](../artifacts/phase19_logits/partial_87_88.json)

31 December 2026 IST, 07:34:10 start, order DA, 1193.980 s
internal. Sampled peak 49.78 °C and 712 MiB over 230 readings.
Local archive `phase19-logits/88` retains both final model and target
files, manifest, per-arm records, summary and CPU audit. CUDA governs.
CPU FP32 differences in counts (CPU minus CUDA, one-based pair numbers)
were D pair 1 correct -1, D pair 3 correct +1, D pair 2 cross +1, D pair 3 cross -1, A pair 3 correct -1, A pair 3 cross +1. All unlisted counts matched.

| Terminal outcome | ER6 A | Historical D | D−A |
|---|---:|---:|---:|
|Global %|45.24|25.00|-20.24|
|Earlier %|36.40|28.45|-7.95|
|Newest %|80.60|11.20|-69.40|
|Masked %|80.92|65.16|-15.76|
|Earlier→newest|599|63|-536|
|Newest→earlier|48|430|+382|
|Earlier→other earlier|584|1164|+580|
|Wrong pair|1231|1657|+426|
|Centered squared distance|1301.9203|242.3601|-1059.5602|
|Raw MSE|130.1989|24.2378|-105.9611|
|Incorrect targets, fraction|0.5525|0.7625|+0.2100|

| Pair order 1–5 | Global % | Masked % | Wrong-pair counts |
|---|---|---|---|
|A|30.4, 26.2, 39.2, 49.8, 80.6|85.2, 67.8, 75.8, 86.8, 89.0|345, 331, 262, 245, 48|
|D|65.0, 35.6, 12.6, 0.6, 11.2|74.6, 61.4, 63.2, 58.8, 67.8|71, 242, 419, 495, 430|

| Margin | A acquisition → final | D acquisition → final | Change difference D−A |
|---|---|---|---:|
|resident newest|21.2798 → 7.2471|11.4985 → 5.8650|+8.3993|
|resident within|3.2718 → 14.4516|1.7312 → 1.1088|-11.8022|
|dev newest|19.9012 → -0.2996|10.3462 → 3.9069|+13.7614|
|dev within|3.1327 → 5.9453|1.6688 → 0.5612|-3.9203|

| Arm | Arm s | Loop s | Target handling s | Resident s | Dev s | CUDA peak bytes | Train MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
|A|594.784|588.397|1.376|0.489|4.258|539,473,408|194.2993|
|D|595.508|588.925|1.231|0.491|4.309|536,589,824|55.5910|

### Paired estimates through 88

A positive value favors D for the four registered diagnostic advantages.
Distance and error reductions use A−D. Margin changes and accuracy use
D−A. Intervals are descriptive 95% t intervals across 2 paired seeds,
with 1 degree of freedom. The same split is shared throughout.

| Outcome | Values in seed order | Mean | Positive | 95% interval |
|---|---|---:|---:|---|
|Centered distance reduction|+492.187, +1059.560|+775.8734|2/2|[-2828.709, +4380.456]|
|Resident newest margin change|+8.581, +8.399|+8.4900|2/2|[+7.337, +9.643]|
|Dev newest margin change|+10.948, +13.761|+12.3545|2/2|[-5.522, +30.231]|
|Earlier→newest reduction|+414.000, +536.000|+475|2/2|[-300.078, +1250.078]|
|Global pp|+0.320, -20.240|-9.9600|1/2|[-140.580, +120.660]|
|Earlier pp|+4.200, -7.950|-1.8750|1/2|[-79.065, +75.315]|
|Newest pp|-15.200, -69.400|-42.3000|0/2|[-386.638, +302.038]|
|Masked pp|-3.560, -15.760|-9.6600|0/2|[-87.168, +67.848]|

The continuation started at 07:33:34. All frozen files matched
7772bf9. The same suite returned `Ran 59 tests in 14.346s` and `OK`.
Seed 87's partial reproduced byte for byte. At 59b5f8e we verified AC,
an idle RTX 3050 Laptop at 39.12 °C and 4 MiB, 160 GiB free, no prior 88
or competing job and 5,064 s to cutoff against 1,732 s required.
Launcher exit 07:54:13. CPU verification took 31.524 s.

Both arms matched the [seed 87 budget and accounting](#phase-19-seed-87)
including 2,160 updates, 276,480 wake, 55,296 old, 1,728 MSE batches,
7,500 dev and 800 resident evaluations per arm. Each used 500 slots
and 1,560,000 logical bytes. No skips or guard violations. Matched initial
state, hashes, rate sequence, augmentations and admissions. Independent
reconstruction from the wake plan confirmed every reservoir transition
hash, first occurrence, ordered replay and target stream, BN counts,
snapshot bytes and endpoint differences. Model and target reloads passed.
The frozen summary and paired intervals reproduced. With two seeds the
t intervals can exceed the possible range of accuracy differences.

All four diagnostic advantages were positive again. D ended with a
lower resident newest margin than A despite less erosion. D's incorrect
targets reached 305/400. Pair four fell to 0.60% globally. The combined
earlier→other earlier and newest→earlier errors rose by 962 while
earlier→newest fell by 536. No promotion or four-seed decision.

## Phase 19 seed 89

[CUDA summary](../artifacts/phase19_logits/89/summary.json) · [CPU audit](../artifacts/phase19_logits/89/cpu.json) ·
[Paired results through 89](../artifacts/phase19_logits/partial_87_89.json)

31 December 2026 IST, 07:55:51 start, order AD, 1194.268 s
internal. Sampled peak 49.91 °C and 712 MiB over 229 readings.
Local archive `phase19-logits/89` retains both final model and target
files, manifest, per-arm records, summary and CPU audit. CUDA governs.
CPU FP32 differences in counts (CPU minus CUDA, one-based pair numbers)
were D pair 5 cross +1. All unlisted counts matched.

| Terminal outcome | ER6 A | Historical D | D−A |
|---|---:|---:|---:|
|Global %|45.52|33.88|-11.64|
|Earlier %|36.60|35.00|-1.60|
|Newest %|81.20|29.40|-51.80|
|Masked %|79.72|73.48|-6.24|
|Earlier→newest|598|120|-478|
|Newest→earlier|41|311|+270|
|Earlier→other earlier|566|961|+395|
|Wrong pair|1205|1392|+187|
|Centered squared distance|663.5451|93.6757|-569.8694|
|Raw MSE|66.3585|9.3682|-56.9903|
|Incorrect targets, fraction|0.5825|0.6875|+0.1050|

| Pair order 1–5 | Global % | Masked % | Wrong-pair counts |
|---|---|---|---|
|A|31.6, 20.6, 34.0, 60.2, 81.2|85.4, 62.6, 74.4, 88.6, 87.6|335, 344, 300, 185, 41|
|D|58.0, 31.6, 19.4, 31.0, 29.4|77.4, 61.6, 70.8, 81.2, 76.4|135, 252, 367, 327, 311|

| Margin | A acquisition → final | D acquisition → final | Change difference D−A |
|---|---|---|---:|
|resident newest|19.2336 → 6.5527|9.2053 → 4.3039|+7.7796|
|resident within|3.1206 → 13.9681|2.0454 → 1.7457|-11.1472|
|dev newest|18.7776 → -0.5263|8.6289 → 2.4365|+13.1115|
|dev within|2.9688 → 5.5062|1.8939 → 0.9346|-3.4967|

| Arm | Arm s | Loop s | Target handling s | Resident s | Dev s | CUDA peak bytes | Train MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
|A|595.848|589.096|1.235|0.490|4.301|536,589,824|92.7241|
|D|594.883|588.355|1.379|0.488|4.257|539,473,408|20.0217|

### Paired estimates through 89

A positive value favors D for the four registered diagnostic advantages.
Distance and error reductions use A−D. Margin changes and accuracy use
D−A. Intervals are descriptive 95% t intervals across 3 paired seeds,
with 2 degrees of freedom. The same split is shared throughout.

| Outcome | Values in seed order | Mean | Positive | 95% interval |
|---|---|---:|---:|---|
|Centered distance reduction|+492.187, +1059.560, +569.869|+707.2054|3/3|[-56.941, +1471.352]|
|Resident newest margin change|+8.581, +8.399, +7.780|+8.2532|3/3|[+7.210, +9.297]|
|Dev newest margin change|+10.948, +13.761, +13.111|+12.6069|3/3|[+8.947, +16.267]|
|Earlier→newest reduction|+414.000, +536.000, +478.000|+476|3/3|[+324.407, +627.593]|
|Global pp|+0.320, -20.240, -11.640|-10.5200|1/3|[-36.170, +15.130]|
|Earlier pp|+4.200, -7.950, -1.600|-1.7833|1/3|[-16.880, +13.313]|
|Newest pp|-15.200, -69.400, -51.800|-45.4667|0/3|[-114.152, +23.218]|
|Masked pp|-3.560, -15.760, -6.240|-8.5200|0/3|[-24.447, +7.407]|

After publishing 88 and verifying 69ab262 remotely, the next preflight
confirmed AC, an idle RTX 3050 Laptop at 39.19 °C and 4 MiB, 160 GiB
free, no competing process or prior 89 archive and 3,763 s to cutoff
against the required 1,732 s. Launcher exit 08:15:50. CPU verification
took 31.014 s. No skips, nonfinite states or safety stops.

Each arm matched the [original costs and stream contract](#phase-19-seed-87)
including 2,160 steps, 276,480 wake and 55,296 replay presentations,
1,728 MSE batches, 7,500 dev and 800 resident evaluations and 500 slots
at 1,560,000 logical bytes. The original verifier and separate reservoir
reconstruction agreed on initialization, rates, augmented stream hashes,
admissions, first occurrences, stable IDs, delivered target hashes,
BN counts, checkpoint digests and all endpoint effects. The three-pair
summary and interval checks reproduced.

Despite 478 fewer earlier→newest errors, D made 187 more wrong-pair
predictions in total. It had 275 incorrect targets among the earlier
400 at admission. It gained on the first two pairs but lost on the last
three. One global win out of three leaves the required count unreachable.
Keep 90 DA to complete the registered record. No early decision.

## Phase 19 seed 90

[CUDA summary](../artifacts/phase19_logits/90/summary.json) · [CPU audit](../artifacts/phase19_logits/90/cpu.json) ·
[Paired results through 90](../artifacts/phase19_logits/complete.json)

31 December 2026 IST, 08:17:14 start, order DA, 1194.250 s
internal. Sampled peak 50.25 °C and 712 MiB over 229 readings.
Local archive `phase19-logits/90` retains both final model and target
files, manifest, per-arm records, summary and CPU audit. CUDA governs.
CPU FP32 differences in counts (CPU minus CUDA, one-based pair numbers)
were D pair 1 correct +1, A pair 1 correct -1, A pair 2 correct -1, A pair 1 cross +1. All unlisted counts matched.

| Terminal outcome | ER6 A | Historical D | D−A |
|---|---:|---:|---:|
|Global %|41.64|39.68|-1.96|
|Earlier %|31.60|34.15|+2.55|
|Newest %|81.80|61.80|-20.00|
|Masked %|80.40|74.36|-6.04|
|Earlier→newest|711|313|-398|
|Newest→earlier|43|143|+100|
|Earlier→other earlier|574|824|+250|
|Wrong pair|1328|1280|-48|
|Centered squared distance|646.3718|66.5005|-579.8713|
|Raw MSE|64.6403|6.6507|-57.9896|
|Incorrect targets, fraction|0.6000|0.7250|+0.1250|

| Pair order 1–5 | Global % | Masked % | Wrong-pair counts |
|---|---|---|---|
|A|25.4, 19.0, 29.4, 52.6, 81.8|78.2, 75.0, 71.2, 88.8, 88.8|373, 375, 317, 220, 43|
|D|35.6, 31.2, 32.2, 37.6, 61.8|68.8, 64.2, 72.6, 85.4, 80.8|278, 271, 288, 300, 143|

| Margin | A acquisition → final | D acquisition → final | Change difference D−A |
|---|---|---|---:|
|resident newest|17.3811 → 6.8750|12.1803 → 9.6239|+7.9498|
|resident within|2.8259 → 15.5941|2.3456 → 3.4195|-11.6943|
|dev newest|17.5107 → -1.1978|12.6059 → 2.6351|+8.7377|
|dev within|3.0255 → 5.9964|2.5804 → 1.3234|-4.2279|

| Arm | Arm s | Loop s | Target handling s | Resident s | Dev s | CUDA peak bytes | Train MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
|A|594.839|588.326|1.375|0.489|4.257|539,473,408|76.1257|
|D|595.477|588.693|1.240|0.490|4.307|536,589,824|10.9632|

### Paired estimates through 90

A positive value favors D for the four registered diagnostic advantages.
Distance and error reductions use A−D. Margin changes and accuracy use
D−A. Intervals are descriptive 95% t intervals across 4 paired seeds,
with 3 degrees of freedom. The same split is shared throughout.

| Outcome | Values in seed order | Mean | Positive | 95% interval |
|---|---|---:|---:|---|
|Centered distance reduction|+492.187, +1059.560, +569.869, +579.871|+675.3719|4/4|[+263.075, +1087.668]|
|Resident newest margin change|+8.581, +8.399, +7.780, +7.950|+8.1773|4/4|[+7.581, +8.774]|
|Dev newest margin change|+10.948, +13.761, +13.111, +8.738|+11.6396|4/4|[+8.015, +15.264]|
|Earlier→newest reduction|+414.000, +536.000, +478.000, +398.000|+456.5000|4/4|[+355.816, +557.184]|
|Global pp|+0.320, -20.240, -11.640, -1.960|-8.3800|1/4|[-23.425, +6.665]|
|Earlier pp|+4.200, -7.950, -1.600, +2.550|-0.7000|2/4|[-9.315, +7.915]|
|Newest pp|-15.200, -69.400, -51.800, -20.000|-39.1000|0/4|[-80.343, +2.143]|
|Masked pp|-3.560, -15.760, -6.240, -6.040|-7.9000|0/4|[-16.461, +0.661]|

| Four-seed average | ER6 A | Historical D |
|---|---:|---:|
|Global %|43.58|35.20|
|Earlier %|34.2375|33.5375|
|Newest %|80.95|41.85|
|Masked %|80.69|72.79|
|Incorrect targets %|57.9375|71.8125|
|Earlier→newest|657.75|201.25|
|Earlier→other earlier|571.00|940.75|
|Newest→earlier|43.75|251.00|
|Dev within-pair margin change|+2.9377|−1.0429|
|Resident within-pair margin change|+12.0866|+0.3924|

Internal time over the four pairs was 4,776.723 s.

The previous remote tip was verified at 66ac9f9 before launch. Fresh
preflight found AC on, RTX 3050 Laptop idle at 39.66 °C and 4 MiB,
160 GiB free and no competing process or 90 archive. Remaining time
was 2,480 s to cutoff versus the 1,732 s allowance. Launcher exit
08:37:12, 63 min 38 s after this allocation began. Seeds 88–90 took
3,582.498 s internal combined. CPU verification for 90 took 31.851 s.

Both arms matched the [original audit and budget](#phase-19-seed-87).
Each had 2,160 updates, 276,480 wake and 55,296 replay presentations,
1,728 MSE batches, 7,500 dev and 800 resident evaluations and 500 slots
at 1,560,000 logical bytes. The training order, initialization, BN
counters, rates, augmentation and stream hashes, target sidecars,
checkpoint and CPU reloads passed. The independent reservoir simulation
reconstructed first positions and ordered deliveries. No skips or guard
failures. All reported contrasts, seed intervals and nine gate conditions
were checked separately. Per-step training outputs cannot be regenerated
from scalar summaries. Keep original CUDA scores.

### Phase 19 closure

**Stop D at the registered dose. Keep ordinary ER6 as reference.**
Both resident diagnostics and both transfer diagnostics were positive
on 4/4 seeds. The global mean missed +1 pp, its positive count was 1/4
against ≥3, earlier mean gain missed >0 and the newest and masked means
both fell below −1 pp. These are decisions under the registered criteria.
Four seeds sharing one development split give wide intervals.

The global changes by true pair were +21.40, +9.25, −8.75, −24.70
and −39.10 pp. Earlier→newest errors fell by 456.50 on average, but
earlier→other earlier rose 369.75 and newest→earlier rose 207.25.
That leaves 120.50 more wrong-pair errors. Wrong-class predictions
within correctly predicted pairs rose from 138 to 227, adding another
89 errors. Together these account for all 209.50 extra errors per
2,500 images. The dev newest margin started at 18.332 for A and
10.179 for D, ending at −0.764 and 2.723 respectively. Its change
contrast of +11.640 is larger than the terminal gap. The dev within-pair
change contrast was −3.981, adverse on every seed.

Of 1,600 earlier resident records per arm summed across seeds, 927 A
and 1,149 D targets had a wrong argmax at acquisition. These are
trajectory-dependent records, not independent observations. Their
quality and logit scales are possible explanations to investigate.

All eight full arms used a combined 17,280 optimizer steps, 2,211,840
wake and 442,368 replay presentations, 4,423,680 scalar MSE residuals,
6,400 extra resident and 60,000 routine development readouts. Summed
arm seconds were 2,380.888 for A and 2,380.933 for D. Both paid for
the same graph and target bookkeeping. No estimate of slowdown against
an uninstrumented arm. No official test or further GPU experiment.

To reconstruct the decision from training files and tracked reports
in the pinned environment, run

```bash
set -o pipefail
F=artifacts/phase19_logits
CUDA_VISIBLE_DEVICES='' python -m experiments.phase19_logits --data-dir "$DATA" summarize "$F/87" "$F/88" "$F/89" "$F/90" | cmp - "$F/complete.json"
```

Local verification uses the [seed 87 pipeline](#reproduction-without-training)
with the appropriate seed directory and both trusted checkpoint files
per arm. The complete summary SHA-256 is
`63dd6357ec1843e45801076d55981fe56f38fec3fabfadde53ef29f8de97c658`.

## Phase 19 archive diagnostic

**Stopped at the memory-pressure limit. Inconclusive.** This read-only
diagnostic is exploratory and has no bearing on the failed Phase 19
advancement rule. [Frozen contract](phase19-rival-contract.md) ·
[Implementation](../experiments/phase19_rivals.py) ·
[Synthetic checks](../experiments/test_phase19_rivals.py) ·
[Sanitized stop record](../artifacts/phase19_logits/rival_status.json)

31 December 2026 IST. Started preflight at 08:42:46 on AC with 3,866 MiB
available, 11,690 MiB of swap occupied and 160 GiB disk free. Clean
research checkout at f60ee89. The Phase 19 sources and published
decision were unchanged. Froze the implementation and definitions at
8f039eb and verified that remote commit before diagnostic inference.

The synthetic suite covered the pairwise derivative with 15 numerical
differences including the −25 tie boundary, fixed rival selection,
tied maxima, unset strata, zero norms, shifts, rescaling, disjoint
class counts and complete-seed logic. No model or archived diagnostic
was used in the tests.

```text
Ran 6 tests in 0.023s

OK
```

The historical entry point was `python -m experiments.phase19_rivals`
with `--data-dir` set to the training directory, `--archive` to the
trusted Phase 19 folder and `--out` to a new local aggregate file.
The wrapper hid CUDA, limited thread pools and monitored system memory
PSI, available memory, process RSS, AC and elapsed time. No gradients,
optimizer updates, fitting, GPU work or official test access.

Before any forward the runner verified all four published summary and
CPU digests, all eight checkpoint and target files, manifests, ordered
wake plans, replay streams, first occurrences, target deliveries and
slot identities. All four pairs had byte-identical first-task targets.
Only the first 400 resident images per model were designated for
analysis. The 2,500 development images were disjoint. Output ended with

```text
Verified eight checkpoints and target streams. First targets match.
Seed 87 checked, 58 CPU forwards
allocation or resource stop
```

The monitor recorded 77 samples over 45.503 seconds, from 08:46:37.856
to 08:47:23.359. The 10-second average of full system memory pressure
reached 1.13%, crossing the 1% stop rule. The other limits held. At
the stop 3,222 MiB was available and process RSS was 954 MiB. Minimum
available was 2,951 MiB and highest sampled RSS was 1,086 MiB. These
are sampled values. The system-wide stall cannot be attributed to one
process. The wrapper ended only this diagnostic and exited 1. No system
settings or user applications were changed.

Of the planned 232 CPU forwards over 23,200 rows, 58 forwards over
5,800 rows are confirmed for 87. The exact number of further partial
forwards is unknown. The runner retains summaries in memory until all
seeds finish. No aggregate file or per-image dump was written. There
are no verified wrong-rival, normalized margin, class alignment,
newest→first or CPU versus CUDA effects to report for this diagnostic.
The local `phase19-rivals` folder retains the monitor, test and run logs.
No restart was attempted. A future attempt would need a new allocation
and would repeat at least the seed 87 inference. Preserve the original
stop evidence. Do not fill missing strata or pool incomplete records.

## Phase 20 preflight

31 December 2026 IST. [Frozen comparison](phase20-registration.md)
committed and verified on the research branch at
`1246fffe18c476a66774e1b65e559a0d535b6235` before implementation.
No overlap found for 91 RE, 92 ER, 93 RE, 94 ER or smoke 991 RE.
See the [source comparison and derivation](phase20-er-ace-proposal.md).

**Blocked before runtime testing.** The local `phase20-ace/preflight.txt`
contains 61 observations over 60.0003 seconds. SHA-256
`f5f3d9631ee1c7807a71f427f2c098c89f628a6e195b94373a57e316c7818c40`.

| Observed during the interval | Reading |
|---|---|
| Available host RAM | 3,568.11–3,853.05 MiB |
| Samples with at least 4,096 MiB available | 0/61 |
| Maximum full memory PSI avg10 | 0.18% |
| AC online | 61/61 |
| RTX 3050 maximum temperature | 36.41 °C |
| Sampled GPU use | 4 MiB and 0% utilization throughout |

The host must meet both the memory floor and full PSI below 0.2% for
60 seconds. No second attempt, app changes, training, forward pass,
torch import or checkpoint creation. The Phase 19 archive diagnostic
remains stopped. Zero completed Phase 20 pairs. No gate decision.

### Source verification and outstanding checks

Static compilation, symbol and relative import inspection covered
[protocol](../experiments/phase20_protocol.py),
[runner](../experiments/phase20_ace.py),
[supervisor](../experiments/phase20_guard.py) and
[tests](../experiments/test_phase20_ace.py) without importing them.
The two frozen document hashes, order, 17 regression module paths,
nine upstream source hashes, Phase 17 runner, verifier and registration
matched. The ten new synthetic test methods have **not run**. Neither
CUDA mechanics nor replay reconstruction, CPU reloads or the numerical
gradient identity have been validated in this implementation.

For a fresh authorized allocation, the entry point is
`python -m experiments.phase20_guard --data-dir "$DATA" --archive "$ARCHIVE" --started-unix "$START" ACTION`
in the existing research environment. Use the allocation's original
Unix start time for every command, the training-only CIFAR root and a
single private archive. Check for existing output first. Each action
includes its own host check. Stop the allocation on failure.

1. `--tests` runs the CPU regression list. The supervisor records
   source digests on success.
2. `--smoke` runs 991 RE and checks both final states on CPU. Exclude
   the smoke from the decision. Inspect safety logs before proceeding.
3. `--seed 91` is eligible only after the previous checks and a fresh
   timing estimate fit the cutoff. The historical planning input is
   595.42 s for Phase 19 arm A on seed 87. Compare its step cost with
   the slowest smoke task, charge 4,320 updates at 120% of the slower
   rate plus 120 s and stop training by minute 85.
4. `--through 91` checks the audited prefix. A single pair stays
   pending. Preserve private checkpoints and safety logs. Publish
   only sanitized verified summaries, CPU audits and status.

No official test, model selection, additional seed or repeat is
part of this allocation.

## Phase 20 smoke interruption

31 December 2026, allocation beginning 11:22:24 IST. Source
`78a5ab925e9c4343b661ad9369f3258fdc94b45b` was clean and matched
the remote research tip. The original registration at 1246fff applies.
Only the earlier preflight and start file existed in the archive.
No active compute process. The two fresh 60-second preflights passed
on AC with idle GPU. Independent host samples during these intervals
gave minimum available memory 5,533.04 MiB for regression and
6,131.49 MiB for smoke, maximum full PSI avg10 0.00% and 0.01%.

The guarded `--tests` action exited 0 across 17 modules including
all ten Phase 20 synthetic checks. The unittest footer was

```text
Ran 69 tests in 14.286s

OK
```

The guarded `--smoke` action ran 991 RE on the RTX 3050 Laptop GPU
with PyTorch 2.11.0+cu130. Both arms completed CUDA training and
in-process reload checks. The worker recorded 12.188 s total.

| Smoke arm | Seconds | Peak allocated MiB | Updates | Wake | Replay, older + current | Skips |
|---|---:|---:|---:|---:|---:|---:|
| R | 6.254 | 512.594 | 16 | 2,048 | 192 + 64 | 0 |
| E | 5.141 | 512.969 | 16 | 2,048 | 192 + 64 | 0 |

Each arm had 16 training forwards and backwards and three evaluation
forwards. The worker reconstructed admissions, writes, support and
draws. A separate file audit compared each arm with the summary,
recomputed source and checkpoint digests, checked initial identity,
both sets of 12 stream digests, slot digests, count and score arithmetic,
and the weighted bias identities. Maximum recorded identity error
was 1.11 × 10⁻¹⁶. The smoke has no advancement endpoint.

**The overall smoke action exited 1 before CPU verification.** Peak
sampled usage was 712 MiB at a maximum temperature of 40.38 °C.
During CUDA work, full PSI avg10 reached 0.72%, below the active
1% stop limit. The next preflight requires <0.2% and at least
4,096 MiB available. It returned `RuntimeError: host not recovered`.
The nearest independent sample at 11:25:22 IST recorded 0.32% and
6,340.39 MiB. The guard did not log its exact failing sample.
No CPU verifier process started, no `cpu.json` exists and no CPU
versus CUDA comparison is available. No retry or development launch.

[Sanitized stop evidence](../artifacts/phase20_ace/smoke_status.json)
includes the test and monitor hashes and matched task digests.
The CUDA summary's completion field covers the worker only. Keep
the original summary, checkpoints, per-arm records and logs private
in the local `phase20-ace` archive pending verification.

| Local smoke file | SHA-256 |
|---|---|
| summary.json | `e3c561c039b3388a0be079292111a647c27edef740e30db59400be50db7d96a8` |
| R.pt | `ae74cbdc19184e120bbac731f4b64dcccfc7fe8e18f21d488b814b5e477fa74f` |
| E.pt | `8833c8860512d187cdac8efa22aaa76127bf89e67c933062ee9caa51db9e24bf` |

**Resume verification only** in a fresh authorized allocation using
the existing archive, test stamp, unchanged sources, fresh allocation
start and the [guarded command](#source-verification-and-outstanding-checks)
with action `--verify 991`. Do not repeat `--smoke`. Seed 91 RE is
the first eligible development pair only after successful CPU audit,
a new preflight and a passing time estimate. No gate decision.

## Phase 20 seed 91

Seed 91 RE was the sole development pair in the 11:28:29 IST
allocation. Guarded training and CPU audit completed successfully.
Both arms used 2,160 updates, 276,480 wake rows and 55,296 replay
rows with zero skips and matching 12 stream hashes per task. R and E
each had 60 evaluation forwards and peak allocated VRAM below 513 MiB.
Both final checkpoint reloads matched their metadata and resident slots.

| Endpoint | R | E | E−R |
|---|---:|---:|---:|
| Global Class-IL | 47.04% | 48.12% | +1.08 pp |
| Earlier | 36.70% | 43.25% | +6.55 pp |
| Newest | 88.40% | 67.60% | −20.80 pp |
| Oracle masked | 83.68% | 83.56% | −0.12 pp |

Earlier→newest errors were 680 for R and 269 for E. Newest→earlier
errors were 20 and 132. Errors across other earlier pairs were 521
and 760. This is one paired development seed only. There is no gate
decision and no evidence for a four-seed advancement.

CPU reload counts matched CUDA exactly for R. For E the newest task
CPU count is 337/500 while the CUDA accuracy value multiplied by 500
and rounded by the existing verifier is 338. Other counts and all
cross-pair counts match. Preserve and disclose this one-example
rounding/precision discrepancy. No score was adjusted.

| Saved file | SHA-256 |
|---|---|
| Seed 91 CUDA summary | `a06d7f676c91b67bf0ede576a0ac39c1e786599a5cd12f364d5f96acc5fb1faf` |
| Seed 91 CPU audit | `4cd1b10bfd3852df1e5e160ca5c3e288f32b1fdfa42f8b816c1561d9ec3ecc73` |
| Smoke 991 CUDA summary | `e3c561c039b3388a0be079292111a647c27edef740e30db59400be50db7d96a8` |
| Smoke 991 CPU audit | `5afd182e293d6540cb7336a6e861f94169a60253f8c4b098557dfe9b35bb5cfe` |

Seed 92 ER is the next registered arm pair. No repeats or added seeds.

## Phase 20 seed 92 interruption

Seed 92 ER began in the 11:55:04 IST allocation after the published
seed 91 record. The existing guard stopped when full memory PSI avg10
reached 1.26%, above the registered 1% stop. Its last monitor sample
recorded 49.12 °C and 712 MiB GPU use. The surviving E arm record has
one task boundary: next_block=1, 432 updates, 55,296 wake examples,
zero replay examples and zero skips. E.json SHA-256
`a6983ab3174c011a912a8b7a8177aa24eee990d55dd6550713af0861eb04dc45`.
E.pt SHA-256
`007f5934e992c1246a60f923d57e6add20d1dfcb3d95a365207e59f282a13111`.
No R arm or completed pair exists. No seed 92 accuracy result is
reported or included in any decision.

The existing Phase 20 entry point has no resume option. Although the
task-boundary checkpoint contains optimizer and RNG state, the runner
initializes each arm from scratch and creates the seed archive with
exclusive creation. It cannot continue E from task 1 or launch the
missing R arm under the frozen run as written. Do not overwrite,
restart or hand-assemble a continuation. A future resume design would
need separate review against the original stream, optimizer, RNG,
checkpoint and arm-order invariants before any use. For this allocation
seed 92 remains interrupted and unresolved.

## Phase 20 closure

31 December 2026 IST. This decision supersedes the earlier pending
and continuation instructions. **Closed incomplete, advancement ruled
out.** One valid pair out of four. The verified smoke is excluded.
The [original registration](phase20-registration.md#locked-decision)
requires every seed's newest accuracy difference $d_s$ (E minus R,
percentage points) to be at least −3. For every possible completion,

$$
\min_{s\in\{91,92,93,94\}} d_s \le d_{91}
=100(338-442)/500=-20.8<-3.
$$

This uses the registered CUDA counts. The prior CPU reload measured
337 correct for E on that pair. The existing record does not identify
the numerical cause of that difference. The seed 91 result suffices to
exclude advancement. No four-seed mean, interval, sign test or judgment
on the separate protection prediction is available. The interruption
supplies no accuracy evidence. Preserve seed 92's first E boundary
(432 confirmed updates). Progress after it is unknown. Do not restart,
substitute, resume, or run 93–94. Retain the original ER6 reference.

[Next registration](frozen-ncm-registration.md) uses both completed
seed 91 arms. The metadata check matched summary and CPU file hashes,
final block numbers, slot fingerprints and holdout provenance. File
presence and archived fingerprints were checked without loading any
model. Checkpoint byte hashes and actual slot contents require a later
guarded verification. No diagnostic run or result.
