# Archive diagnostic • implementation contract

Frozen before any diagnostic readout. Adopt the [entire design](phase19-target-quality-diagnostic.md)
at f60ee89233607bfe18634cec8b186fd459743cb2. This is exploratory,
conditional on known Phase 19 results. Preserve its failed gate and
its original CUDA numbers. No training, gradients, fitting, additional
variant, GPU, official test access or adaptive choice of analysis.

## Definitions

- Use seeds 87–90 as four paired units in that order. Validate all
  eight state and target digests, the original manifest, streams and
  first occurrences before the first forward. Use the supplied CPU
  audit files as provenance. Do not run the historical reload scorer,
  which would add forwards. Reject missing files or changed identities.
- Earlier pairs are 0–1, 2–3, 4–5, 6–7. Take the 50 terminal slots
  of each class in class and slot order. Use A's first-presentation
  targets to fix correctness and highest non-true rival for both
  terminal models. Require first-pair A/D target bytes to be identical.
  For pairs two through four also report target argmax disagreement
  and each arm's target margin against the same A rival. Exclude pair
  five from resident diagnostics.
- Every argmax uses the lowest class index at a tie. Include ties in
  the resulting stratum. Count tied target maxima and tied highest
  non-true candidates separately. A wrong target means argmax differs
  from the true class. Evaluate the strict below −25 condition and
  report equality separately. For each model use its own stored
  target in the analytic λ=0.2 penalty term with the fixed A rival.
  This is hypothetical on A. Its actual loss coefficient was zero.
  Report the CE term and signed additive penalty separately.
- Within each pair compute (D−A on wrong) minus (D−A on correct).
  Use fractions for exact-rival wins. Apply the same operator to raw
  and centered-norm-scaled true-minus-rival margins. Use rows with
  nonzero centered norms in both models for the scaled contrast only.
  Keep all decisions and report zero counts. Empty required strata
  make that comparison inconclusive. No imputation or seed deletion.
- Evaluate all 2,500 held images in original pair order. Report
  global accuracy, oracle within-pair accuracy, incorrect decisions
  within a correctly predicted pair, wrong-pair counts and newest→first
  and newest→all earlier counts. Use A target counts on 50 residents
  and changes in predicted counts on 250 disjoint held examples per
  class. For the eight out-of-pair components u,v in class order the
  centered dot equals (8 sum(u v) − sum(u) sum(v)) / (8 × 50 × 250).
  Average the eight earlier class scores equally. Report the first
  two separately as an equal-weight pair. Preserve all class effects.
- For each predeclared paired outcome report seed values, mean,
  range, positive and negative counts, sample SD and descriptive
  mean ± 3.182446305284263 × SD / 2. Strict signs and the three-of-four
  rules in the proposal apply independently. Zero is not a win.
  No claim that the association identifies the cause of the loss.

## Resource envelope

Use only the CIFAR training files and archived A/D models on CPU in
eval mode with FP32 inference, unaugmented inputs and FP64 reductions.
Four resident and 25 dev forwards of 100 per model, 232 total. Check
unchanged state fingerprints and BN counters. Persist only aggregate
statistics, costs and hashes. One model at a time, two intra-op threads,
one inter-op thread. Stop on AC loss, less than 1,536 MiB available,
process RSS above 2,048 MiB, 10-second memory PSI full ≥1% or some ≥3%,
or allocation deadline. Monitor externally including startup. Allow
at most 40 minutes from 08:42:46 IST. No changes to other applications
or to system settings.
