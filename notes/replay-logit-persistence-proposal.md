# Can historical replay targets preserve earlier class margins?

**Proposal only.** No implementation, registration, seed allocation or
training. Keep the [Phase 18 decision](EXPERIMENT_CHECKPOINTS.md#phase-18-closure)
closed. This is one prospective ordinary replay comparison, with no sleep
arm, capacity change or timing intervention.

## Why test this

On all four seeds the group-mass head candidate improved local group
loss on A's fixed replay features. Its local within-pair CE increased
on every seed. Across trained trajectories C sent an average 23.5 more
earlier examples into the newest pair than A, even though total wrong-pair
errors were equal on average. Those directional observations are
exploratory. They could reflect unstable representations, changing head
weights, sampling noise or a mismatch between the two losses.

For a fixed image in evaluation mode, absorb bias into the head and let
$f$ include a constant coordinate. Across two checkpoints,

$$
z_1-z_0=(W_1-W_0)f_0+W_1(f_1-f_0).
$$

Only the first term appears in a fixed-feature head comparison. Changing
features and BN state can reverse its effect. Moreover, the gradient of
mean pair-mass loss can cancel across rows and does not control which
member of the pair wins. We therefore propose testing a historical
ten-logit target whose gradient passes through the backbone as well.

For true label $y$ and a competitor set $S$ excluding $y$, define
$m_S(z)=z_y-\max_{j\in S}z_j$. For a stored target $a$ and current
logits $z$, write $P=I-\mathbf1\mathbf1^\top/10$. Then

$$
|m_S(z)-m_S(a)| \le \max_{j\in S}|(e_y-e_j)^\top P(z-a)|
\le \sqrt{2}\,\|P(z-a)\|_2 \le \sqrt{2}\,\|z-a\|_2.
$$

The first bound follows by comparing minima of the pairwise margins.
If $m_S(a)>0$ and the centered bound is strictly smaller, that image
remains ahead of every competitor in $S$. This holds for the within-pair
rival and for the newest pair separately. A mean raw MSE can instead
fall by removing common shifts or fitting a few easy images. Early
targets can be wrong. The bound says nothing directly about unseen images.

## One paired comparison

Use the [replacement ER6 contract](phase18-head-comparison-draft.md)
with the same training-only split, adjacent pairs, augmentation streams,
500 slots, class-wise admission over unique IDs, six passes, Nesterov,
AMP, warmup and per-task cosine. Drop the entire projection apparatus
from **both** arms. A new matched ordinary control is needed. Historical
Phase 18 accuracies provide context only.

At first presentation capture the ten pre-update logits for each wake
row from the existing augmented forward. Store detached FP32 values when
that ID enters the reservoir at the window boundary. Replace atomically
on eviction, never refresh on repeat visits. Both arms perform the same
operations and use their own trajectory targets. At task $t>0$, use

$$
L_\lambda=\frac{\mathrm{CE}_{128}^{wake}
+t\big(\mathrm{CE}_{32}^{old}+\lambda\,\mathrm{MSE}_{32\times10}(z,a)\big)}
{1+t}.
$$

Use global CE throughout, mean squared error over all 320 entries in
FP32, and wake CE alone at task zero. Set $\lambda=0$ for ER6 and
$\lambda=0.2$ for the historical-target arm. Compute both terms and
backpropagate the same graph in both, using a tensor coefficient.
Check the zero-weight sham against ordinary ER6 in mechanics tests.
The single nonzero coefficient is the middle value in the Sequential
CIFAR-10 DER++ alpha grid in [Buzzega et al., Algorithm 2 and appendix,
p. 24](https://arxiv.org/pdf/2004.07211). The class weights here change
its effective scale. Do not select a coefficient from this holdout.

This is a **shared-batch DER++ adaptation**. The
[pinned Mammoth implementation](https://github.com/aimagelab/mammoth/blob/0be9c9aa1e4334fa54b70ccef783d71117d48f39/models/derpp.py#L28-L54)
samples separately for MSE and label CE and performs two replay forwards.
Here both losses use the same 32 old images in one mixed training forward,
with a balanced old-only pool. This preserves the existing BN exposures
and labels. A canonical reproduction would have a different sampling,
weighting and cost contract. See the [accounting comparison](RESEARCH_ROADMAP.md#future-der-control--proposal-only).
No numerical result from the paper is a target for this protocol.

## Matched cost per arm

- 2,160 training forwards, backwards, optimizer and BN updates.
  432 wake-only batches of 128 and 1,728 mixed batches of 128 + 32.
  Total 276,480 wake and 55,296 replay images. Match all ordered ID,
  label, tensor, rate and admission hashes and initial weights.
- 552,960 scalar MSE residuals and their backward work. No teacher,
  additional training pass or extra replay draw. Match target storage,
  arithmetic and graph even in the sham. Time training, target handling,
  diagnostics and evaluation separately. Measure peak allocation and
  elapsed time. Equal nominal work does not guarantee equal runtime.
- 500 × (3,072 uint8 image bytes + 8 label bytes + 40 target bytes)
  = 1,560,000 logical bytes per arm. Both spend 20,000 more bytes than
  uninstrumented label-only ER6. Allow 20,480 transient bytes for 512
  pending FP32 targets. Charge actual indices, ID maps, RNG state, transfer
  buffers, full data cache and optimizer separately.
- At the end of tasks 1–4, evaluate the 100 newly resident images once
  in one batch. Repeat those same four batches after task 5. No augmentation,
  no gradients, evaluation BN, restore training mode and RNG. This adds
  exactly eight evaluation forwards and 800 training-derived presentations
  in each arm. Keep only scalar summaries by pair. Reuse the five regular
  development readouts (7,500 images total) for held-out diagnostics.
  No adaptation from any evaluation, no official test access.

## What would discriminate the explanations

Use one observation per fresh paired seed. Before any run, lock four
unused seeds, alternating order and a fixed no-replacement stopping rule.
Require CPU and CUDA sham, target association and eviction tests, a
matching budget audit and final checkpoint verification. Apply the
existing safety limits and stop on any skip, nonfinite or mismatch.
Exclude all prior pilots from the new estimates.

1. **Does the penalty stabilize decision-relevant quantities?** On the
   400 stable earlier residents, measure terminal mean squared centered
   distance to their own admission targets, and report raw MSE and
   fraction initially wrong separately. For the same images measure
   change from their acquisition-task endpoint to the final endpoint in
   $m_{\{8,9\}}$ and within-pair margin. Use all residents, including
   initially misclassified ones. Require lower mean terminal centered
   distance and less mean newest-margin erosion than the sham, with a
   strictly positive paired advantage on each measure in at least three
   seeds. Failure rejects this stabilization prediction at the fixed dose.
2. **Does stability transfer?** On the disjoint 2,000 earlier development
   images compare the same newest-margin change and terminal earlier→new
   error count. Require better mean change and fewer mean errors, each
   favorable on at least three seeds. If only the resident test passes,
   report memory-specific stability without transfer. If only development
   improves, the proposed explanation lacks its predicted intermediate
   evidence. Report within-pair margins and all pairs regardless.
3. **Would it be useful?** In addition to both tests, require mean global
   gain ≥1 pp, positive on at least three seeds, mean earlier gain >0,
   newest and masked mean changes each ≥−1 pp. Report all paired effects,
   ranges and seed-level intervals. Ties never count as wins. No extension
   on failure. A pass would motivate independent replication as a baseline.

This design tests whether the added historical target helps at matched
cost. Even joint success would leave the separate roles of head drift,
feature drift and BN unresolved. It cannot establish a sleep mechanism.
