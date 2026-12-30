# Phase 18 draft • what should a projected classifier step protect?

**Design only, no implementation or training.** Resolve provenance,
seed availability and execution guards in a separate registration before
any future run. Keep the [original proposal](memory-margin-proposal.md)
and [archived diagnostic](frozen-head-gradients.md) as prior work here.

## Question and motivation

Does protecting the probability mass of the correct class pair on the
current replay minibatch reduce cross-pair competition more than protecting
ordinary memory cross-entropy, and does this improve ten-way accuracy?

Phase 17 improved coverage but hurt earlier accuracy on four fresh seeds.
It gives no evidence that a particular head update caused the errors.
The seed 72 terminal-memory diagnostic found matching conflict signs for
full and group losses in all 15 dependent comparisons. A group constraint
could therefore be redundant. The decisive comparison is group versus
full CE at the **same** parameters, replay examples and proposed step,
followed by separate trajectories to test whether any advantage lasts.
Keep ordinary replacement ER6 and the original 500-slot budget. No cycle
sampler, duration change, teacher, task mask at inference or sleep phase.

### Prior art and scope

- [GEM, §3](https://arxiv.org/pdf/1706.08840) constrains gradients
  against multiple past tasks. [A-GEM, §4, equations 10–11](https://arxiv.org/pdf/1812.00420)
  uses one sampled memory gradient and a closed-form projection.
  Our full-CE control is an adaptation to a mixed ER update, the classifier
  alone and the applied optimizer displacement. It does not reproduce
  either algorithm end to end.
- [Kim et al., §3](https://arxiv.org/pdf/2211.02633) factor class
  prediction into within-task and task-ID terms. This motivates measuring
  both. [ER-ACE](https://arxiv.org/pdf/2104.05025) changes the incoming
  loss denominator. Keep the wake denominator fixed here to isolate
  reference choice. No novelty claim for projection or decomposition.

## One matched experiment with three arms

Candidate independent seeds 83–86, excluded from all previous evidence.
Proposed arm orders ABC, BCA, CAB, CBA respectively. Use all three arms
per seed and pair by name. No seed substitution or selection of earlier
states. No sweep. A is ordinary ER6 with all calculations described below
performed as a sham. B projects against mean full replay CE. C projects
against mean true-pair mass loss. A tests whether any projection helps.
B versus C isolates which loss defines the constraint.

Use the frozen [ER6 contract](phase17-coverage.md) with replacement draws.
Five adjacent class pairs, six passes per task, 47,500 training and 2,500
fixed development examples. Matching covers initialization, batch order,
128 wake and 32 replay rows when eligible, augmentations by position,
labels, IDs, admissions, learning rates, AMP and BN policy. At zero-based
task t>0 the ordinary training loss is (wake CE + t × replay CE)/(1+t).
Use the complete ten-logit denominator. All arms take the same prescribed
optimizer recursion, Nesterov .9, decay .0005, 32-step warmup, .08 peak
and window-constant cosine resetting over 432 task updates. Proposals
will differ after trajectories diverge. No image from the development
partition contributes to training, fitting, selection or calibration.
No official test access.

### Exact local operation

At each eligible update, cache the detached 32 replay feature rows from
the **same** training forward, appending a constant for bias. Hold these
rows F fixed only for this step's comparison. No feature cache persists
or extra BN forward occurs. Compute reference logits Z=FWᵀ in FP32
outside autocast using the pre-update affine head W. Disable TF32 for
these added matrix products in all arms. Let p be rowwise softmax on all
ten logits, q softmax restricted to the true pair and zero elsewhere,
and Y the one-hot targets. Define G as mean logsumexp(all) minus mean
logsumexp(true pair), H as mean full CE, and U=H−G as within-pair CE.

The reference gradients are h=(p−q)ᵀF/32 and b=(p−Y)ᵀF/32.
After the ordinary optimizer step, snapshot the proposed head W★.
Take g=W−W★, including actual LR, momentum and decay. For reference v use

$$
P_v(g)=g-\frac{\min(0,\langle v,g\rangle)}{\|v\|_F^2}v,
\qquad P_0(g)=g.
$$

This is the nearest displacement in the half-space ⟨v,d⟩≥0.
A retains W★, B uses W−P_b(g), C uses W−P_h(g). For an inactive
constraint retain W★ exactly to avoid round-trip noise. No second LR
factor. Compute both projections, including dot products and norms,
even on A. Use FP64 for reductions, cast candidate weights to FP32 and
evaluate actual rounded differences. Do not alter the optimizer buffer,
backbone step or scaler state. Use the same single final head copy for
each arm. On the first task there is no replay or correction.

### Why the guarantee can fail

For displacement d the group change is −⟨h,d⟩ plus curvature. At fixed
features each logsumexp Hessian in logit space is a covariance matrix
between 0 and I/2 in positive semidefinite order (absolute row sums
≤1/2). Their difference lies between −I/2 and I/2. Applying Taylor along
the segment gives

$$
|G(W-d)-G(W)+\langle h,d\rangle|
\le \tfrac14\operatorname{mean}_i\|d f_i\|_2^2.
$$

A boundary step cancels only the linear term. With four equal logits,
true pair {0,1}, and bias only, h=(−¼,−¼,¼,¼). Set d=(0,0,1,−1)
and g=d−h. Then ⟨h,g⟩=−¼ and P_h(g)=d. Group loss still **increases**
by log((1+cosh(1))/2) ≈0.240229 nats. Even first-order group protection
allows within-pair deterioration because the other gradient is b−h.
A pooled constraint can hide harm to one class. The actual backbone
update adds a separate first-order term and BN state evolves. Pair mass
and maximum individual logit are different statistics. Thus feasibility
alone predicts neither finite-step group gain nor global accuracy.

## Fixed accounting per arm

- 276,480 wake and 55,296 old image presentations, 2,160 backbone
  forward/backward batches and optimizer steps. No additional replay
  fetch, candidate ranking, teacher, probe or backbone pass.
- On each of 1,728 mixed updates execute six extra dense head products
  in **every** arm. One pre-step replay logit product, two reference
  gradients and three post-candidate replay logit products on F.
  That is 1,728 × 6 × 32 × 513 × 10 = **1,702,010,880 MACs** including
  567,336,960 for the two gradients. Also charge all softmax, projection,
  loss, reduction and logging operations. Use identical kernels and
  shapes including inactive cases. Time added work and whole arms.
- Logical 500-image uint8 plus int64-label payload 1,540,000 bytes.
  Record actual ID-backed storage separately. Temporary FP32 F is 65,664
  bytes and each 10 × 513 matrix is 20,520 bytes. Measure actual peak
  including casts, buffers and scratch. Use the same readouts in all arms,
  streaming aggregates only. Terminal loss diagnostics reuse evaluation
  logits. Charge evaluation separately.

## Prospective falsification and decision

1. **Local mechanism.** On the sham trajectory A, compute G at A, B and C
   candidates before choosing A. For each seed average G(C)−G(B) and
   G(C)−G(A) on the same frozen replay rows across **all** eligible
   steps including inactive ones. The proposed local advantage requires
   both equal-seed means strictly negative. A tie or reversal against
   either comparator falsifies this operational claim. Record intervention
   rate, norm removed, angle between b and h where defined, U and H changes,
   and the fraction of feasible steps with actual G increases. Never
   restrict the primary comparison to favorable or binding steps.
2. **Persistence.** Retain the earlier proposal's terminal rule. Require
   C to beat A and B separately by ≥1 pp mean ten-way global accuracy,
   positive on ≥3/4 seeds against each. Require lower mean G on the
   earlier eight classes and no loss greater than 1 pp in mean earlier
   or newest accuracy versus either. Score all ten logits, including for
   earlier examples. Report pairwise global and masked accuracy, full,
   within and group CE, old→new, new→old and old→other-old errors.
   A local G benefit without terminal gain closes this variant.
3. Require both tests and four valid matched triplets to advance. Summarize
   paired seed changes with signs, spans and descriptive t intervals.
   Windows do not increase sample size. Before training verify analytical
   gradients, the boundary counterexample, zero-reference behavior,
   unchanged momentum and a sham-equivalence smoke. Reject leaks, skipped
   or nonfinite updates, unequal budgets or stream mismatches. Preserve
   failures, stop on existing AC, temperature, memory or time guards, and
   withhold the decision on incomplete data. No adaptive retry or tuning.
