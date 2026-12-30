# Frozen head gradients • no intervention

## Scope fixed before computing gradient statistics

Post-hoc CPU diagnostic on the three seed 72 terminal models with 500 slots:
er500, mixed and dedicated. They must have identical terminal slot IDs and
the archived training split. Use only the 400 earlier and 100 newest
**training** images still in these slots, once per model. No development
images, test files, fitting, parameter updates, projection runs or BN updates.
Use normalized images without augmentation and eval-mode features. One CPU
thread, CUDA hidden, 8 forward batches of ≤64 images per arm. Compute
analytical final affine head gradients using FP64 reductions over FP32
features, including bias. Check sums against direct head autograd.
Budget 1,500 image forwards in total. Per model: three old gradient
products over 400 rows and one newest product over 100, plus head-only
autograd checks of the three old terms. No backbone backward.

Use the newest-memory full CE gradient g as a **proxy** wake direction.
It is neither a live gradient at task arrival nor the Nesterov step.
Compare its signed dot product and cosine with each of the three loss
gradients on exactly the same old rows, first pooled, then per old pair.
Positive dot means first-order descent for that old objective under −ηg.
A zero norm has undefined cosine. Require max absolute analytic vs autograd
error <1e−10 and the same tolerance for the additive identity. Report all
signs, including null cases. These are highly dependent, in-sample model
diagnostics. No efficacy, independence or advancement claim.

## Why group protection need not protect discrimination

With z = Wf including the constant feature for bias, let p be global
softmax, q the true-pair softmax padded by zeros and e the one-hot label.
Per-row gradients for within, group and full CE are respectively
(q−e)fᵀ, (p−q)fᵀ and (p−e)fᵀ. The third is the sum of the first two.
They need not be orthogonal. Averaging preserves the identity, but not
individual signs. Denote averaged within and group gradients by w and h.

A-GEM's single memory half-space uses the full loss gradient. Restricting
to the head and testing the proposed applied step instead of a raw SGD
gradient already changes scope. Swapping w+h for h rotates that half-space.
For d satisfying ⟨h,d⟩ ≥ 0, the directional change of full CE under −ηd
is −η(⟨h,d⟩ + ⟨w,d⟩) to first order. It can be positive. In the binding
case, projection of g onto the group boundary changes the within dot to
⟨w,g⟩ − ⟨h,g⟩⟨w,h⟩/‖h‖². When the last two inner products are negative,
within descent can get worse. Conversely a full-CE constraint can spend
within improvement on group deterioration.

For a concrete bias-only example take four logits log(3,1,2,2), true class
0 and pair {0,1}. Then w=(−.25,.25,0,0), h=(−.375,−.125,.25,.25).
For d=(0,−1,0,0), the group dot is +.125 but the within dot is −.25 and
the full dot is −.125. Reversing d makes full CE feasible but group CE
infeasible. Thus neither constraint contains the other. A finite step
also incurs the [Taylor remainder](memory-margin-proposal.md). This
algebra is a reason to measure both components under matched exposure,
not evidence for adding another constraint.

## Archived diagnostic results

[Raw dots and cosines](../artifacts/phase15_seed72/head-gradients.json) ·
[CPU implementation](../experiments/frozen_head_gradients.py).
Scope fixed at 77605ae after the earlier logit analysis. Elapsed 19.600 s,
CUDA hidden. Identical ordered slot digest for all three models. Maximum
absolute autograd difference <7e−16 and additivity residual <5e−16.

Cosines with the newest proxy, rounded to four decimals:

| Model | Earlier labels | Within | Group | Full |
|---|---|---:|---:|---:|
| ER500 | pooled |−.0684|−.7477|−.7476|
| |0,1|−.1343|−.5386|−.5386|
| |2,3|−.0044|−.2648|−.2648|
| |4,5|−.0156|−.3356|−.3346|
| |6,7|−.1248|−.6779|−.6775|
| Mixed | pooled |−.0543|−.5241|−.4839|
| |0,1|−.0565|−.3411|−.3404|
| |2,3|+.0077|−.0189|−.0185|
| |4,5|−.0534|−.0378|−.0461|
| |6,7|−.0282|−.1460|−.1473|
| Dedicated | pooled |+.0159|−.9032|−.9036|
| |0,1|+.0222|−.6380|−.6417|
| |2,3|+.0076|−.6047|−.6059|
| |4,5|+.0043|−.6487|−.6526|
| |6,7|−.0063|−.7769|−.7763|

The group and full tests agree on conflict in all 15 dependent rows.
Within-pair signs differ. In dedicated, the pooled within dot is +0.000389
but pair 6,7 has −0.000258. The pooled group dot is −0.4294 and dominates
the full dot of −0.4290. Agreement in sign does not imply identical
directions or correction sizes. The observations do not establish an
advantage over A-GEM or warrant a training run. The models have already
trained on these examples. No generalization claim follows.

Reproduce on the original trusted seed 72 archive with:

```bash
CUDA_VISIBLE_DEVICES='' python -m experiments.frozen_head_gradients --archive "$PILOT" --data-dir "$DATA"
```
