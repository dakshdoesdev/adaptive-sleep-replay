# ASR research operating protocol

Follow [RESEARCH_STATE.md](../RESEARCH_STATE.md) and the newest research
branch, not main. Confirm effective source, data splits and raw artifacts
before choosing work. Keep paused, interrupted, negative and superseded
runs visible, with causes and evidence. University compute is unverified
until granted; use only authorized local/free-GPU resources and prefer a
small experiment that can distinguish two hypotheses.

## Per iteration

1. Write the scientific question, mathematical variables, assumptions and
   failure mode. Inspect primary papers and implementations; record
   publication status, equations, protocol and differences in the literature
   matrix. Read the strongest competing papers before making a novelty claim.
2. Freeze one meaningful change, comparator, data/split, seeds, effect metric,
   compute and memory cap and decision gate. Derive or test counterexamples
   before adding complexity. Change the evaluation protocol only transparently.
3. Check CPU mechanics and deterministic controls, then a GPU smoke, a
   bounded development screen, independent validation, a full benchmark,
   and finally other datasets only as warranted. Record effective commands,
   dependencies, hashes, runtime, failure rate and raw artifact references.
4. Audit outcomes from raw data. Training and threshold selection may not
   see official test data. Fit/calibrate/validate by whole independent
   trajectories. A fork is not a seed. Do not equate absence of significance
   to equivalence; preregister a practical non-inferiority margin if needed.
5. Publish one record of what was tried, what happened, what did not work and
   next decision. Keep research notes separate from the evolving manuscript.
   Do not state an unexecuted plan as a result or hide a negative result.
6. Ask a skeptical reviewer what would invalidate the claim. Do not advance
   to a deployed controller if it fails a frozen independent prediction
   gate. Do not choose favorable seeds or optimize a failing method forever.

## Measurement commitments

- Equal-dose timing: same pretrained state, optimizer, wake order,
  replay indices/augmentation and number of updates, and a common horizon.
  Distinguish path utility before both arms have paid for replay from the
  equal-dose endpoint. Report old benefit and current harm separately.
- Deployment: same backbone, loss, replay writer and quotas for timing
  controls; separately compare matched measured or estimated total compute.
  Reserve probe exemplars inside the memory cap; account for snapshot,
  synchronization, predictor and evaluation overhead. Do not infer zero
  overhead or lower compute from replay count alone.
- Report global, unmasked Class-IL separately from task-masked diagnostics,
  old/new, forgetting, backward transfer, per-task metrics, wall time,
  peak memory, replay work, FLOPs with measurement method, Pareto trade-offs.
- Planned controls include no replay, ER, ER-ACE, DER++, periodic, random,
  PUD and CLD, and stronger reproducible external baselines where appropriate.
  Verify cross-paper differences before comparison. The 80–90% aim is not
  permission to change a benchmark, hide failures or use test data to tune.
- Freeze a fresh, adequately powered confirmatory cohort only after pilots.
  Document methods, analysis, meaningful effect sizes, uncertainty by seed,
  multiple tests, limitations and reproducibility. Do not submit, publish a
  preprint, contact anyone or use paid compute without authorization.
