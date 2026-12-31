# Were historical targets pulling the classifier toward wrong rivals?

**One proposed read-only analysis. No new experiment has run.** This
design follows the [closed Phase 19 study](EXPERIMENT_CHECKPOINTS.md#phase-19-closure).
It is exploratory because the four outcomes are already known. Preserve
the failed decision, λ and all checkpoints. No training, parameter fitting,
new seed, model selection, calibration, threshold search or official test.

## Why this question

D made fewer earlier→newest errors on all four seeds. It also lost
masked accuracy on every seed and acquired more wrong targets. A raw
logit penalty rewards retaining both correct and incorrect preferences.
There is a competing explanation. A reduction in logit scale or general
suppression of later classes could change the same measurements even
without preferential preservation of wrong labels. The two explanations
make different predictions about the **identity of the rival class**.

The comparator is the archived class-balanced label-only ER6 sham A.
It is stronger globally here and matches D in every planned exposure,
model call, update and target-handling cost. No new comparator is needed
to compare the exact same image under the two archived models.

## A checkable prediction in logit space

For one earlier replay row let $a$ denote the stored target, $z$ the
model output, $p$ its softmax, and $y$ the label. Compare $y$ with a
fixed rival $j$. Write $m=z_y-z_j$, $m_a=a_y-a_j$, $K=10$. The replay
objective before the positive old-task multiplier is

$$
L=-\log p_y+\frac{\lambda}{K}\|z-a\|^2.
$$

For a direct negative gradient direction in logit space the change
in this margin per unit step is

$$
-(e_y-e_j)^\top\nabla_zL
=1-p_y+p_j-\frac{2\lambda}{K}(m-m_a).
$$

At a tie, CE contributes exactly 1. A wrong target ($m_a<0$) then
opposes correction, but only $m_a<-25$ reverses the total direction
at λ=0.2. Equality gives zero. This boundary follows from the loss,
without fitting. Common additive shifts leave the calculation unchanged.
The model uses shared features, other rows, BN, decay and momentum, so
this is a diagnostic of forces at a particular logit vector. It cannot
recreate any optimizer step or prove that an admission error persisted.

## Archive and measurements

1. Verify every [summary and CPU digest](../artifacts/phase19_logits/complete.json)
   and each local model and target file against its summary. Load trusted
   final states on CPU in evaluation mode, FP32 without augmentation or
   gradients. Reconstruct training-only IDs, labels, slot sequence and
   first occurrences. Require matching IDs and disjoint development
   images. Reject changed hashes or missing state. No reconstruction
   of intermediate logits from terminal weights.
2. **Primary comparison.** Use the 100 first-task residents per seed.
   Their admission precedes the first replay intervention. Require
   byte-identical targets in A and D for each ID. Set $j$ to the
   largest non-true admission logit, using the lowest index on ties.
   Partition by wrong or correct admission argmax, reporting tied
   maxima separately. Use the same $j$ for both terminal predictions.
   For every row record whether the terminal argmax is exactly $j$,
   the raw margin, and its scale-adjusted value $m/\|Pz\|_2$ where
   $Pz=z-\operatorname{mean}(z)\mathbf{1}$. Report zero-norm rows as
   undefined for the normalized metric and retain their decisions.
3. Compute, per seed, the D−A difference in the fraction predicting
   that fixed rival among wrong targets, minus the same difference
   among correct targets. Positive means D retained the admission
   rival disproportionately on originally wrong rows. Report the two
   denominators and both rates. Also compute the corresponding
   difference-in-differences in normalized margin, expected negative.
   Report raw margins, logit norms, tie counts, and the fraction with
   $m_a<-25$. Calculate the displayed penalty and CE terms on each
   model's terminal output. Never backpropagate. Empty strata make
   the primary comparison inconclusive. Do not pool seeds to fill them.
4. **Scope check.** Show the same quantities separately for the other
   three earlier tasks, fixing rivals and strata from A for both models.
   Also list disagreement between A's and D's stored argmax and their
   acquisition margins. These are descriptive because the histories
   already differ. Exclude the newest task's own admission targets from
   this analysis. They were never replayed after admission.
5. **Disjoint readout.** On all 2,500 development images measure global,
   within-pair and wrong-pair outcomes with the original ten-way head.
   For the 500 newest images count predictions into the first pair and
   separately into all earlier pairs. For each earlier true class,
   form a fixed list of eight out-of-pair rivals. For each rival compare
   its share of wrong out-of-pair admission wins among the 50 resident
   targets of that class with D−A change in prediction rate for the same
   rival on the 250 held images of that class. Use counts divided by
   **all** 50 and 250 rows respectively. Subtract each vector's mean
   across its eight rivals, then take their dot product. Average these
   dot products equally across the eight earlier classes within a seed.
   Use A admission vectors for both models. Report the first pair
   separately. This fixed statistic tests rival alignment beyond a
   uniform increase in errors. No resident target is assigned to a
   development image and no predictor is fitted.

## Interpretation fixed before this diagnostic

Use the four paired seeds as the units. Report every value, mean, range,
sign count and descriptive paired t interval. Require the primary rival
contrast to be positive and the normalized margin contrast negative on
average and on at least three seeds each for the wrong-rival signature.
Otherwise set aside this explanation for the first-task residents.
A pure positive rescaling cannot change an argmax or a normalized
margin. A change only in raw margins is weak evidence for rival retention.

Require a positive mean alignment and at least three positive seed values
to describe a corresponding dev signature. Separately require an increase
in newest→first-pair errors in at least three seeds and on average to
link the observed pattern descriptively to impaired newest acquisition.
Report all discordant patterns and class effects. Difficulty, augmentation
at admission, fixed class order and shared parameter drift remain
confounders. Even all three signatures together cannot establish that
wrong targets caused the loss. No diagnostic changes the registered gate.

## Resources and related work

With batches of 100 use four resident and 25 development forwards per
model. Across eight archived models that is 232 CPU forwards over 23,200
rows, zero training or BN updates, no extra replay or GPU job. Load one
model at a time. Keep per-row diagnostic data transient and publish only
aggregate counts and hashes. Record CPU wall time, peak RAM and numeric
differences from CUDA separately.

[Buzzega et al.](https://arxiv.org/pdf/2004.07211) motivate historical
logits plus label supervision. [Boschini et al., X-DER](https://arxiv.org/abs/2201.00766)
investigate revising replay memory and anticipating future classes.
[Caccia et al., ER-ACE](https://arxiv.org/pdf/2104.05025) instead change
which labels compete on incoming data. The [pinned Mammoth ER-ACE code](https://github.com/aimagelab/mammoth/blob/0be9c9aa1e4334fa54b70ccef783d71117d48f39/models/er_ace.py#L52-L77)
uses an incoming mask and a separate replay forward. Swapping in that
recipe would change label support and BN exposures. Phase 10's custom
mask is also a different comparison. The matched A/D archives isolate
the effect of enabling the historical penalty under this recipe while
leaving target quality itself observational.
