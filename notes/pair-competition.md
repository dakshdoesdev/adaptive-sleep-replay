# Frozen-logit diagnostic and a proposed memory constraint

## Scope frozen before additional inference

Post-hoc analysis of **already known** Phase 15 seed 72 results. Evaluate
exactly the five archived terminal states in [manifest order](../artifacts/phase15_seed72/summary.json).
CPU FP32 in eval mode, deterministic smallest-index ties, 2,500 training-derived
holdout images each, 64 per batch (40 batches/model, 200 total, 12,500 image
forwards). Double precision on the resulting logits for reductions. One CPU
thread, zero optimizer steps, gradients, model writes or fitted parameters.
No examples used for adaptation. Save aggregate counts and losses only.
Check checkpoint digests, split and previous CPU correct counts. If any
disagree, flag the discrepancy and withhold affected numerical conclusions.
No threshold, seed or duration decision is changed by this diagnostic.

## Exact loss and error identities

With finite logits z, true label y, true pair G and A(S) = log ∑_{k∈S} exp z_k,

$$
 A(\mathrm{all})-z_y
 = \underbrace{A(G)-z_y}_{-\log p(y\mid G,x)}
 + \underbrace{A(\mathrm{all})-A(G)}_{-\log p(G\mid x)}.
$$

Both terms are nonnegative. The second is a soft probability-mass penalty.
The pair with largest *summed probability* can differ from the pair that
contains the largest individual logit. Never substitute a pair-mass argmax
for global top-1. This specializes the within-task and task-ID factorization
of [Kim et al., NeurIPS 2022, §3](https://arxiv.org/abs/2211.02633).
It is not a novelty claim.

Let W denote y winning inside G and B denote y outranking every outsider
using the same total order (higher logit, then smaller class index).
Global correctness is exactly W ∩ B, hence

$$
 A_{mask}-A_{global}=N^{-1}\sum_i 1\{W_i\land\neg B_i\}.
$$

Every case on the right predicts outside G globally. Other cross-pair errors
can also be wrong under the mask. The difference is exactly the number of
such doubly wrong cases divided by N. This partition says nothing by itself
about whether learned features were forgotten.

Any modification preserving each pair's winner leaves W fixed. Even a
sample-dependent common additive shift per pair can only win globally on
W, so masked accuracy is a ceiling. Seed 72 CUDA ceilings are 72.48% for
dedicated, 85.00% for mixed and 88.04% for ER2000. None can reach 90%
through pair shifts alone. Affine transforms require a positive common
slope within each pair and compatible tie handling for this conclusion.

### Stronger certificate for sample-independent pair offsets

For a within-pair correct example i from pair a, define
r(i,b) = max_{k in b} z_ik − z_iy. Making i correct with fixed shifts c
requires c_a − c_b ≥ r(i,b) for each b. For another within-pair correct j
from b, adding the reciprocal inequality gives 0 ≥ r(i,b) + r(j,a).
A strictly positive sum certifies at least one unavoidable error. Ignore
equality conservatively. For m **disjoint** contradictory pairs of examples,
every static offset vector therefore scores at most (∑ W − m)/N. No fitted
offsets, accuracy optimization or access to a test set is needed.

Construct a deterministic witness by traversing unordered task pairs in
lexicographic order. Within each pair, sort remaining eligible examples on
both sides by descending required offset, ties by original row. Match in
rank order until the sum is ≤1e−10. Never reuse a row. This gives a valid
upper bound that can be loose. It need not find the maximum matching or
detect longer contradictory cycles. Recompute conflicts from frozen logits,
never treat the witness as a training signal. Record both CE terms, global
and masked counts, cross-pair counts, recoverable-under-mask counts,
disjoint conflict counts and the resulting upper bound per arm.

## Observed certificate • archived CPU logits only

[Aggregate record](../artifacts/phase15_seed72/pair-competition.json) from
[code](../experiments/pair_competition.py). Scope specified at e04a6a5
after the original endpoint results. All previous CPU global counts matched.
Wall time 113.537 s at low priority with CUDA hidden. No parameter fitting.

| Arm | Global correct | Masked correct | All cross errors | Mask rescues | Disjoint conflicts | Static offset upper % |
|---|---:|---:|---:|---:|---:|---:|
| Joint |2149|2412|301|263|132|91.20|
| ER500 |1133|1983|1221|850|395|63.52|
| ER2000 |1549|2202|822|653|329|74.92|
| Mixed |1323|2125|1087|802|330|71.80|
| Dedicated |450|1812|2000|1362|627|47.40|

| Mean loss in nats | Within pair | Group mass | Global |
|---|---:|---:|---:|
| Joint |0.0872|0.3199|0.4072|
| ER500 |0.8476|2.2844|3.1320|
| ER2000 |0.2840|0.8431|1.1271|
| Mixed |0.3463|1.2878|1.6341|
| Dedicated |0.5466|2.6205|3.1671|

Maximum per-example identity residual below 4e−15. Example: of 2,000
cross-pair errors for dedicated, 638 also fail within the true pair.
The remaining 1,362 explain the entire 54.48 pp masked advantage. Among
1,812 masked-correct examples, disjoint contradictions force at least 627
errors with static pair shifts. Thus at most 1,185/2,500 can be correct.
These are **upper bounds**, not calibrated scores. The static bound does
not cover arbitrary per-class biases, different group slopes, feature
updates or nonlinear routing. CPU mixed has one fewer cross error than
CUDA despite equal correct counts. Keep the two readouts separate.

Reproduce with the original trusted local Phase 15 states:

```bash
CUDA_VISIBLE_DEVICES='' python -m experiments.pair_competition --archive "$PILOT" --data-dir "$DATA"
python -m unittest experiments.test_pair_competition
```
