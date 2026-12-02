# Adaptive Sleep Replay: does the timing of sleep matter?

## Hypothesis

The Phase 9 audit asked whether adding one replay update can help. A sleep
schedule asks a different question: should I spend the **same** replay
update now or after a few more wake updates? A replay-vs-no-replay gain
does not answer that question. The next audit changes only order.

## Primary estimand

At a score-blind checkpoint t, branch model parameters, optimizer,
normalization buffers and random state. Preselect one replay batch R.
Fork:

- Now: replay R, then run the next H wake batches.
- Delay k: run the first k of those same wake batches, replay R, then
  finish the shared wake sequence.

There is exactly one replay step in either branch. Disable other replays
inside the horizon. Use the same wake/replay augmentations and fix each
update's learning rate across branches, rather than tying it to its position.
Evaluate both on the same disjoint old/current diagnostic records after both
branches have spent the replay. With held-out CE losses O and C,

    D_t(k,H) = [O_delayed(H) - O_now(H)]
                - lambda * [C_now(H) - C_delayed(H)].

Positive D favors sleep now. The two bracketed effects should be reported
separately; an old-task gain cannot justify arbitrarily large current-task
harm. Fix lambda and H before looking at confirmatory results. Report
transient retention as a separate quantity, since prefixes before delayed
replay do not have equal expenditure. To report a matched-expenditure
trajectory average, use only times after the delayed replay.

## Why order can matter mathematically

For plain, deterministic SGD on two smooth objectives, write the wake and
sleep maps as W(theta)=theta−eta*g_W(theta) and
S(theta)=theta−rho*g_R(theta). With one step of each, sleeping now gives
W(S(theta)); delaying gives S(W(theta)). First-order terms cancel, giving

    W(S(theta)) - S(W(theta))
        = eta*rho * [H_W*g_R - H_R*g_W]
          + O(eta*rho*(eta+rho)).

Here H_W and H_R are the two loss Hessians, evaluated at the fork. For an
evaluation cost J=O+lambda*C, the leading sleep-now advantage is
−eta*rho times the inner product of grad(J) with the bracket.
[The optimization commutator itself has prior art](https://proceedings.mlr.press/v306/sweeney26a.html);
the research question is whether it tracks the causal timing effect of
equal-dose wake/replay consolidation.

Do not apply this expansion unchanged to momentum, Adam, stochastic batch
changes, or live BatchNorm. For example, under two ordinary momentum updates
with the same learning rate and momentum coefficient mu, the first gradient
contributes to the second update, so an order-dependent term
−eta*mu*(g_R−g_W) can survive even if both gradients are locally constant.
BatchNorm buffers also have their own order-dependent updates. A factorial
audit with fixed learning rates, matched replay identities, momentum on/off,
and BN update on/off can separate these hypotheses. The measured paired
finite difference remains the primary evidence.

## Test and decision rule

1. Fix the stream, exemplar identity, number of replay steps, and old/current
   weights before branching. Include no-effect checks (identical or commuting
   quadratic updates) and known signed order cases.
2. Compare k=1 and several predeclared delays at a common H. Check the effect
   of splitting an equal number of replay examples into a burst or spaced
   updates in a separate experiment; the equal-batch timing comparison does
   not isolate burst length.
3. Report both old and new loss changes, the fraction of decisions with a
   meaningful net effect, and variation across tasks and held-out seeds.
   Do not treat closely spaced checkpoints as independent seeds.
4. A candidate scheduler should learn the signed timing contrast, not raw
   forgetting, on separate trajectories. Its default is periodic. Only move
   a replay when the lower bound on timing utility exceeds measurement cost
   and a current-loss guardrail is met. Compare with equally budgeted random
   timing and periodic with saved probe compute.
5. If the measured effects are small, sign-unstable, or not forecastable,
   report that sleep timing did not offer a reliable control signal under
   the tested protocol. Do not infer that more replay or a different
   representation cannot help.

## Related work boundary

[SIESTA](https://openreview.net/pdf/8200ec3fe1da6e13755a7a35836b823eeadf8946.pdf)
already separates wake and offline consolidation. [Bazhenov et al.](https://arxiv.org/abs/2606.08447)
report delayed sleep effects. [Smart Replay](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Smart_Replay_Adaptive_Scheduling_of_Memory_Rehearsal_for_Computational_Resource-Aware_CVPR_2026_paper.pdf)
already adapts replay within training. The intended contribution here is a
controlled measure of the timing effect at equal dose, followed by a
validation of the conditions under which it is useful for scheduling.


## Candidate predictor: separate feature forgetting from classifier bias

For an old example with class y, let A be the log-sum-exp of the old-class
logits and B the log-sum-exp of the other logits. Its all-class
cross-entropy decomposes exactly into

    CE_all = (A - z_y) + softplus(B - A).

The first term measures discrimination within old classes. The second
measures competition between groups. They can move in opposite
directions even when total probe loss is unchanged. Track both separately
over recent wake steps and add recent current-task loss improvement as
a plasticity signal. Fit only to matched now-versus-delay labels on
separate development trajectories. Compare prediction against old loss,
elapsed time since replay, and position in the task, using entire seeds
as held-out groups. The decomposition is related to existing work on
[within-task and task-identification errors](https://proceedings.neurips.cc/paper_files/paper/2022/hash/20f44da80080d76bbc35bca0027f14e6-Abstract-Conference.html);
its use as a sleep-timing predictor is a hypothesis, not a result.
