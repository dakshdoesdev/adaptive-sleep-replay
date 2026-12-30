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
