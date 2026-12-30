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
