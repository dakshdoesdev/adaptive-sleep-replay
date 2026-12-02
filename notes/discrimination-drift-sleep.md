# Discrimination-drift sleep replay: a testable scheduler

**Status:** development hypothesis and feasibility screen. No validated accuracy gain.

## 1. Measure two different errors

For an old example with true class y, let z be the unmasked logits, G the
old classes, A = logsumexp(z_G), and B = logsumexp(z_not_G). Then

    CE_all = [A - z_y] + softplus(B - A)
           = within-old discrimination loss + cross-group competition loss.

The first term asks whether the correct old class still beats other old
classes. The second asks how much probability mass moves outside the old
group. At intermediate tasks that complement includes as-yet-unseen
logits. For a finer diagnostic with Z_g = sum(exp(z_c)) over group g, the
competition term further decomposes into

    log(1 + Z_current / Z_old)
      + log(1 + Z_unseen / (Z_old + Z_current)).

This identity is not new. [GSA](https://arxiv.org/html/2305.14657#S5) explicitly
separates within- and cross-task discrimination in its training objective.
I use changes in the two terms as inputs to a different decision: whether
to move a replay update. The current implementation measures combined
competition against all other logits; the finer split is an ablation.

At two consecutive sparse probes within the same task, define

    dw = within(t) - within(t_previous)
    db = competition(t) - competition(t_previous).

Keep the probe sample identities fixed within the task and reset the
baseline when the old group changes. Include time since the last replay
and task progress in the controls. Probe examples come from training-derived
data disjoint from the training stream, replay items and outcome examples.
The diagnostic has extra probe data outside its 500-image replay memory;
a deployable experiment must reserve probe examples *inside* the total
memory cap and charge their forward passes to the compute budget.

## 2. Learn to predict when timing matters

At selected checkpoints fork an exact copy of the learning state. Run
the same wake batches and the same replay batch in both branches. One
branch replays now; the other waits four wake updates. Evaluate at the
same eight-wake endpoint, after both have paid for replay:

    D = (old_loss_delayed - old_loss_now)
        - lambda * (current_loss_now - current_loss_delayed).

Positive D favors earlier replay; log old benefit and current cost
separately. The preliminary screen fixes lambda=1. Report an average
during the learning path separately because those intermediate points do
not all have equal dose. The first paired GPU experiment had a positive
path effect on both development seeds but opposite endpoint signs.

Compare a cheap predictor that uses dw and db against total old loss or
its drift and clock-only features. Fit, calibrate and test on different
whole seeds. Never train a learned trigger on its own validation seed or
choose checkpoints because a trigger fired. [Fork Ledger](https://arxiv.org/abs/2609.10954)
uses matched update-versus-hold trajectories in continual world models;
here both branches replay the same amount, only at different times.
[Smart Replay](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Smart_Replay_Adaptive_Scheduling_of_Memory_Rehearsal_for_Computational_Resource-Aware_CVPR_2026_paper.pdf)
adapts replay mix. The specific hypothesis here is that error-component
drift predicts the value of **moving the same replay update**.

## 3. Only move replay when the prediction justifies it

Precommit one replay batch and one usual slot per window. Compare an
earlier candidate with the usual slot. Let D_hat be the predicted signed
benefit and q be a conservative correction estimated on calibration
trajectories. Spend the batch early only if

    D_hat - q > 0.

Otherwise use the usual periodic slot, preserving the one-update quota.
Too few independent calibration trajectories means no early actions,
rather than a falsely precise uncertainty claim. A future ablation can
also require an upper predicted current-loss cost below a predeclared limit.

**Decision rule for the research:** first show that component drift beats
training-progress and total-loss predictors on held-out seeds. Then run
the controller against periodic and random at equal budget from a
stronger class-balanced training baseline. Report overall class-IL,
older/newer class accuracy, forgetting, and probe cost. Only after a
frozen recipe, use the official test once. If the split signals cannot
predict timing utility, retain periodic as the control and report the
negative result rather than picking a threshold that flatters seed 42.
