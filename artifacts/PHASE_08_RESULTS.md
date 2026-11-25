> **Evidence update:** Per-run Kaggle logs and the executed runner were subsequently downloaded into `phase_08_kaggle_raw/`; some missing-provenance statements below reflect the earlier checkpoint-only audit. See [current project context](../CONTEXT.md) and the raw logs before drawing conclusions about effective arguments or the latest model.

# Phase 8 evidence audit — 2026-11-25

**This audit supersedes the earlier publication-ready verdict and Phase 8 table.** Raw checkpoints and the downloaded archive are preserved. Correcting the implementation does not retroactively validate historical results.

## What is recorded

- `artifacts/phase_08_kaggle_full.log` lines 39–40 reports **10 epochs/task**, not the 50 epochs claimed in the earlier paper table. Exact cloud arguments are not archived. Batch size, optimizer settings and backbone parity cannot be certified from these checkpoints.
- 90 per-run JSONs: **79 COMPLETED, 11 FAILED**. ER seed 43 failed; every SGD seed failed. Failure exit codes are recorded, but stderr is absent, so their root causes are unknown.
- Records contain method, seed, status, final accuracy and elapsed time. They contain **no measured FLOPs, forgetting matrix or replay counts**. The fixed GFLOP values previously published were reporting constants, not measurements from this experiment.
- The frozen configuration is an intended protocol, not proof of execution. Current method defaults differ from it. The method-specific `seq-cifar10/er_ace.yaml` also changes backbone and transforms; the final cloud configuration was not saved, so architecture/augmentation fairness remains unresolved.
- All five dated code bundles contain an identical older model (SHA-256 `2a3c62241caa0707027bd961b7a4bd1668d32f649aee8db2656a2be17f5aba0e`). It lacks the later dedicated sleep optimizer, freeze and early-exit changes. The cloud source revision cannot be established conclusively.

## Recomputed descriptive results

Mean ± sample SD, successful runs only. Runtime is recorded process elapsed time, not a controlled speed benchmark.

| Method | Successful N | Accuracy (%) | Mean elapsed (s) |
|---|---:|---:|---:|
| derpp | 10 | 51.64 ± 5.61 | 1405.0 |
| er | 9 | 56.70 ± 4.59 | 1500.9 |
| er_ace | 10 | 66.29 ± 5.55 | 906.6 |
| gdumb | 10 | 43.78 ± 1.14 | 170.6 |
| two_stage_cld | 10 | 61.45 ± 5.90 | 935.8 |
| two_stage_joint | 10 | 19.16 ± 0.22 | 534.5 |
| two_stage_mem | 10 | 19.11 ± 0.22 | 529.7 |
| two_stage_pud | 10 | 59.05 ± 4.94 | 1275.8 |

ER-ACE has the highest recorded mean accuracy and a shorter average runtime than either proposal. Protocol differences must be resolved before attributing these differences to the algorithms.

## Statistical interpretation

All-seed paired tests use only common successful seeds. PUD vs ER: n=9, p=0.1904; CLD vs ER: n=9, p=0.1361. These do not establish an accuracy improvement over ER.

For the explicitly exploratory four-contrast family (PUD/CLD × ER/DER++), all-seed Holm-adjusted p-values are 0.05585 for PUD vs DER++ and 0.02356 for CLD vs DER++. Both ER comparisons adjust to 0.27222. This family is narrower than the original preregistration and does not replace that plan.

The original evaluation subset (47–51, n=5) is also reported in `phase_08_audited_summary.json`: adjusted p=0.01269 (PUD vs DER++), 0.04485 (CLD vs DER++), and 0.07191 for both ER contrasts. These are exploratory: interim evaluation results were inspected while further method changes were being proposed. There is no verified external preregistration or immutable source/configuration record. A non-significant test does not prove equivalence or non-inferiority.

## Confirmed implementation issue and remaining risks

1. **Wake gradient overwrite, repaired:** both the archived model (lines 219–227) and pre-fix current model ran consolidation before the wake optimizer step. Burst gradient clearing/backpropagation replaced the wake gradients. The repaired model checks the trigger, applies the wake update, then consolidates. A deterministic regression fails before this fix and passes afterward. Existing cloud accuracies are not measurements of the repaired algorithm.
2. **PUD description:** implemented as a wake gradient-norm spike against an EMA, not an actual optimizer update-vector trajectory. Norm reductions and `.item()` have real arithmetic and synchronization cost. It avoids an additional network forward/backward pass; it is not literally zero compute.
3. **Probe state mutation:** CLD/joint monitoring forwards use training mode; BatchNorm running statistics may change during monitoring. `no_grad()` alone does not prevent this.
4. **Drift confounding:** cached logits come from one augmented view and later probes use fresh augmentations. CLD does not isolate model drift from view variation.
5. **Freeze/early exit:** parameter freezing does not freeze BatchNorm statistics; substring layer matching and the existing freeze test need strengthening. Early exit compares losses across different sampled batches, which does not demonstrate convergence.
6. **Matched controls absent:** periodic sample/compute-matched methods are declared but missing from this 90-run grid. Adaptive scheduling cannot be isolated from simply doing less/different replay.
7. **Low accuracy is not causal proof:** the joint/memory arms around 19% are observations. They do not alone establish detection latency or reciprocal forgetting as the cause.

## Prior work and defensible research question

- [Does Continual Learning Equally Forget All Parameters? (ICML 2023)](https://proceedings.mlr.press/v202/zhao23n.html): k-FPF already replaces every-step replay with periodic selective fine-tuning. Selective burst replay alone is not a new contribution.
- [Learn the Time to Learn: Replay Scheduling in Continual Learning (TMLR 2023)](https://openreview.net/forum?id=Q4aAITDgdP): learned replay schedules already exist.
- [Adaptive Memory Replay for Continual Learning (CVPRW 2024)](https://research.ibm.com/publications/adaptive-memory-replay-for-continual-learning): adapts memory sampling under compute constraints, albeit in a different full-history setting.
- [Budgeted Online Continual Learning by Adaptive Layer Freezing and Frequency-based Sampling (ICLR 2025)](https://arxiv.org/abs/2410.15143): explicitly compares total compute and memory budgets. Claims that prior literature universally ignores compute are unsupported.

- [Smart Replay: Adaptive Scheduling of Memory Rehearsal (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Smart_Replay_Adaptive_Scheduling_of_Memory_Rehearsal_for_Computational_Resource-Aware_CVPR_2026_paper.pdf): an additional close adaptive scheduling reference found in the official proceedings search; a full algorithm comparison is still required.

A defensible question remains: **does a low-overhead adaptive trigger improve the accuracy/resource trade-off over periodic replay at the same actual budget?** Novelty and publishability are not established by the current evidence.

## Repairs made and next experiment

- Reporting now excludes failed/nonfinite results, preserves zero accuracy, rejects conflicting duplicates, shows actual N, reports exploratory paired tests with Holm correction, and never supplies synthetic observations or guessed FLOPs.
- Wake-before-burst update ordering has a regression test. Runner repairs validate completion/provenance and propagate failures; see their focused tests.
- Before another large run: resolve probe/augmentation/freeze semantics, lock explicit effective configurations for every method, measure full monitoring/wake/replay cost, and run one-seed sanity checks. Then compare ER, ER-ACE, DER++, PUD/CLD and matched periodic controls on a new locked evaluation cohort. Keep 10-epoch pilot and 50-epoch study outputs separate.
- Do not erase failed records, retrofit a preregistration, or describe this corrected implementation as already benchmarked.

Reproduce the descriptive table and tests:

```bash
python3 scripts/generate_pareto_artifacts.py
python3 -m unittest scripts.test_generate_pareto_artifacts scripts.test_grid_runners
cd vendor/mammoth && python3 -m unittest tests.test_two_stage_pud
```

## Verification and rollback

- 23 focused CPU tests passed: 5 reporting integrity tests, 12 runner tests, and 6 model tests. Regression tests were observed failing before the relevant repairs. Python compilation, notebook JSON parsing, and embedded Bash syntax checks passed. No full framework suite, LaTeX rendering, cloud execution or new GPU benchmark was run.
- Resume covers completed runs only. In-flight model/optimizer state is not checkpointed; a killed run restarts. Identity includes command, source/config hash and Python version, but not dependency versions.
- Pre-edit report/paper/model backups: `/home/dux/Work/tries/.task-artifacts/adaptive-sleep-replay-audit-20261125/`. Runner/notebook backups: `/home/dux/Work/tries/.task-artifacts/adaptive-sleep-audit/runner-backup/`. Existing raw checkpoint files and downloaded result archive were not altered.
