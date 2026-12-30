# Proposed head update constraint • design only

The [frozen-logit audit](pair-competition.md) rules out static pair shifts as
a complete repair of the observed dedicated collapse. It does **not** show
that a gradient constraint will work. Test whether preserving memory pair
mass during learning helps more than protecting average memory CE. No
new GPU run, empirical claim or novelty claim follows from this proposal.

## Prior art and distinction

| Source | Existing result or mechanism | Test implication |
|---|---|---|
| [Kim et al., NeurIPS 2022, §3](https://arxiv.org/abs/2211.02633) | Class prediction factors into within-task and task-ID probabilities. | Use the exact log-softmax identity as a diagnostic. Group mass is not the single maximum logit. |
| [ER-ACE, §4.3](https://arxiv.org/abs/2104.05025) | Restrict competition in the incoming-data denominator while retaining replay supervision. | A different wake loss can change interference. Keep unmasked CE fixed in the projection test. |
| [BiC, §3](https://arxiv.org/abs/1905.13260) | Two-parameter affine bias correction fitted on a validation subset. | Positive common slope preserves within-group ordering when the pair is wholly inside the transformed block. Our static certificate covers additive pair offsets only. Never fit on the development holdout. |
| [SS-IL](https://arxiv.org/abs/2003.13947) | Separated softmax and task-wise distillation alter training competition. | The audit uses no teacher. Any future teacher pass and storage must be budgeted. |
| [GEM, Eqs. 6–8](https://arxiv.org/abs/1706.08840) | Project against past task losses under multiple gradient constraints. | Closest family of mechanisms. Per-task gradients and QP cost cannot be silently discounted. |
| [A-GEM, §4](https://arxiv.org/abs/1812.00420) | One sampled average memory-loss constraint and closed-form projection. | Use a full-CE single-constraint control with identical scope and optimizer. A change of reference loss is an adaptation. |
| [Guo et al., CVPR 2023](https://arxiv.org/abs/2305.14657) | Addresses cross-task discrimination with adaptive gradient balancing. | Measure both directions of old/new confusion. Do not infer a first from this limited search. |
| [Layerwise Optimization by Gradient Decomposition](https://arxiv.org/abs/2105.07561) | Separates shared and task-specific gradient components by layer. | Constraining only the head does not protect changing representations. |

## Direction and guarantee

For a stored example let m = LSE(true pair) − LSE(outside). Use
C = mean softplus(−m) on the current old-memory minibatch. This equals
mean group-mass CE, with logit gradient p(all) − p(within pair), where
the conditional distribution is zero off pair. It is a smooth surrogate,
not a constraint on each individual margin or top-1 decision.

Consider the classifier head, augmented with its bias coordinate. Hold
features fixed for the local derivation. Let g be the **actual proposed
descent direction** for the head (including optimizer state and decay),
h the head gradient of C, η positive. The parameter step is −ηd.
Minimize the local proximal objective
½‖d‖² − ⟨g,d⟩ subject to ⟨h,d⟩ ≥ 0. The unconstrained minimizer is g.
If infeasible the multiplier is −⟨h,g⟩/‖h‖², hence

$$
d = g - \frac{\min(0,\langle h,g\rangle)}{\|h\|^2} h .
$$

Use d=g at h=0. With plain wake-only SGD and no decay this minimizes a
quadratically regularized linearized wake objective. With Nesterov and
balanced ER, g includes other terms and this is the nearest feasible
step to the proposed update. It does not minimize the raw wake loss.
Leave the momentum buffer on its ordinary recursion, project the applied
head step only. Log intervention frequency, step norm and conflict dot
products. Correcting a raw gradient before momentum would test another rule.

For L-Lipschitz gradient along the segment,

$$
 C(θ-ηd) - C(θ) \le -η\langle h,d\rangle + Lη^2\|d\|^2/2 .
$$

Each log-sum-exp Hessian is a categorical covariance of spectral norm
at most 1/2 (row absolute sums ≤2p(1−p)). For fixed augmented features
f, the difference of two such Hessians has norm at most 1 by the triangle
inequality. Thus L = mean ‖f‖² suffices for the linear head in Frobenius
norm. With a binding constraint the positive second-order term remains.
There is no guarantee of finite-step decrease. With backbone displacement
−ηu, the additional first-order term is −η⟨∇backbone C,u⟩, plus a joint
second-order remainder under smoothness. BN running statistics also change.
A single memory minibatch is not the entire past distribution.

## Prospective matched comparison and stop conditions

Separate proposal, not active. Before execution lock fresh seeds, hardware
and the chosen duration independently of any new outcomes. For the six-pass
template use the ER500 stream and objective from Phase 15. Compare (A)
unchanged update with sham reference calculation, (B) mean full-memory-CE
head constraint (A-GEM-style adaptation), and (C) group-mass head constraint.
Only train-derived old slots are eligible. No held labels in updates,
parameter selection, early stopping or correction. No additional validation
memory. Frozen held split for terminal reporting. Do not extend to other
durations without recalculating costs.

Per arm: 276,480 wake and 55,296 replay images, 2,160 mixed-or-wake forwards
and backwards, 2,160 optimizer steps. For each of 1,728 eligible steps reuse
the same 32 old feature rows, detached from the backbone. Compute **both**
reference head gradients analytically in every arm (3,456 extra head
gradient products over 110,592 feature rows), both candidate projections,
then choose the prescribed applied direction. No additional backbone
forward/backward, teacher or replay fetch. For a 513-dimensional augmented
feature and 10 classes this costs 567,336,960 additional multiply-accumulates
per arm for the two products, excluding normalization, dot products and
temporary storage. Report measured runtime, precision and peak bytes.
Count a 500-image uint8 + int64 buffer as 1,540,000 logical bytes.
All arms must match image/label streams, masks, augmentation, probes,
optimizer-step counts, initialization and update precision.

Screen only after a synthetic feasibility and zero-gradient test. Abort on
skip, divergence, leakage or mismatch. For four fresh paired seeds require
C to beat **both** A and B by ≥1 pp mean global, positive in ≥3/4 against
each, lower mean old group CE versus both and no >1 pp mean loss on old
or newest accuracy versus either. Otherwise stop, including a lower group
loss without a global gain. Do not use prior mixed/dedicated models as
training seeds. This proposal follows the duration decision, not a way to
revise a failed gate.
