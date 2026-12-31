# Frozen nearest-class-mean diagnostic • registration

31 December 2026 IST. Freeze before any new feature extraction. This
is an exploratory readout comparison chosen after seeing Phase 20
training results. It changes no [Phase 20 rule](phase20-registration.md).
The [closure](EXPERIMENT_CHECKPOINTS.md#phase-20-closure) stands regardless
of this diagnostic.

## Question and cohort

Can the same frozen representation classify more earlier examples
when each class is represented by its resident images? A learned head
can favor recent classes even when an older class still forms a useful
cluster. A cosine classifier also changes vector lengths, offsets and
decision geometry, so a gain alone cannot isolate bias.

Take **every** completed, locally verified five-task Phase 20 pair at
[540a210](https://github.com/dakshdoesdev/adaptive-sleep-replay/tree/540a210f54e631436ea5376da7b884d4bca5a7de).
That fixes seed 91, final R then final E, one seed unit. R is observed-class
ER, E is the matched ER-ACE adaptation. Both must qualify. Exclude smoke,
interrupted 92, intermediate checkpoints and other studies. No fallback
cohort or selection by score. Only archive metadata and the earlier CPU
audit were inspected for registration. No weights, features or resident
ID arrays were read for this decision.

| Local record or field | Required SHA-256 |
|---|---|
| 91 summary | `a06d7f676c91b67bf0ede576a0ac39c1e786599a5cd12f364d5f96acc5fb1faf` |
| 91 CPU audit | `4cd1b10bfd3852df1e5e160ca5c3e288f32b1fdfa42f8b816c1561d9ec3ecc73` |
| R checkpoint | `d47b0c5d7b5fc5190073c073ab80fe5f5769e830e6e82053e5967d5af3a4d41b` |
| E checkpoint | `9498b2d265025daf0aa27d28646647ea93f7811cb76cdb13e29f1707047abe6d` |
| Both final slot fingerprints | `9d487e8e86619fb5fbf5d45e8d183216b4978bc1a15c84a7123d7421fceb7be1` |
| Ordered holdout | `258b66dd19753d594617f4b022190a4c794627209cfdcecca1ddfc66e4a0a8dc` |

## Preconditions for a later allocation

- Pin this document, implementation, upstream sources and environment.
  Verify the prior CPU audit links to the summary, both complete arm
  records, stream equality, 2,160 updates per arm, zero skips, final
  block 5 and identical holdout. Check file hashes before restricted
  CPU loading. Verify model fingerprints against the summary and
  checkpoint metadata. Follow the [existing CPU audit](../experiments/audit_phase17.py#L61-L83).
- Recreate the training-only CIFAR-10 partition with the original
  `split_indices` seed 987143 and verify its ordered digest. Require
  47,500 candidates and 2,500 disjoint dev rows, 250 per class.
  Verify each class's ordered resident IDs against the other arm,
  label by label and slot by slot, plus the slot digest. Require
  50 distinct training IDs per class, 500 distinct overall, no dev
  overlap, all labels correct. No replacement or sampling. Stop
  inconclusive on any mismatch or missing class. No official test.
- Before each action require AC, an idle GPU, ≥4,096 MiB host memory
  available and full memory PSI avg10 <0.2% for 60 continuous seconds.
  CPU only, serial, two compute threads and one interop thread, a
  single model at a time, no loader workers, ≤20 minutes total.
  Monitor at least once per second. Stop on AC loss, available memory
  <1,536 MiB, full PSI avg10 ≥1%, temperature ≥85 °C, GPU memory
  ≥3.5 GiB, competing GPU job, time limit or failed audit. Preserve
  stop evidence. No retries, app changes or partial decision.
- Before archive use, verify synthetic cases for normalization order,
  zero vectors, missing labels, ties, contamination and transition
  identities. No additional real-data pilot or training.

## One readout change

Use CPU FP32 inference mode, unchanged evaluation preprocessing, no
augmentation, frozen parameters and BN running statistics. Capture
the 512-dimensional input to `fc` on the same forward that produces
the original logits $Wh+b$. Verify unchanged model and BN state after
both passes. Keep checkpoints read-only.

For each arm separately, traverse the resident rows by ascending
class then saved slot. Define $u(h)=h/\|h\|_2$. Accumulate the unit
vectors in that order in FP64, divide by 50 and normalize the mean
again in FP64. Round the unit prototype once to FP32 for storage.
Normalize query features in FP64 and round to FP32 for cosine scoring.

$$
p_c=u\left(\frac{1}{50}\sum_{i\in M_c}u(h_i)\right),\qquad
s_c(x)=u(h(x))^\top p_c .
$$

Use FP32 dot products. Unit-vector squared distance is $2-2s_c$
in exact arithmetic. Stop inconclusive for any zero norm, nonfinite
input, intermediate or score. Count exact maximum ties and select
the smallest eligible label for either readout. No epsilon adjustment,
temperature, calibration, dev-derived centering, augmentation or
prototype updates. Compute all prototypes before assessment.

Score each dev image once per arm. Compare original ten-way argmax
with ten-way cosine argmax. Also restrict each readout to the true
adjacent class pair for oracle diagnostics only. Reproduce the earlier
CPU **head** counts below, using five successive groups of 500 dev
rows in the archived order, splitting each group at 64. Stop on
disagreement. E's archived CUDA newest count was 338 versus CPU 337.
Use paired CPU predictions throughout this diagnostic.

| Arm | Correct by pair | Wrong pair by true pair |
|---|---|---|
| R | 173, 136, 157, 268, 442 | 324, 336, 317, 224, 20 |
| E | 234, 159, 189, 283, 337 | 257, 298, 266, 208, 132 |

## Endpoints and decision

Primary endpoint in each arm is final unmasked Class-IL accuracy
change in percentage points, NCM minus head, over all 2,500 images.
Report both levels and changes for global, earlier (classes 0–7,
2,000), newest (8–9, 500), each pair (500), and the same masked
metrics. For each pair and pooled group, tabulate the 3×3 transitions
from head to NCM among correct, wrong within true pair and wrong
outside pair. Require totals and margins to reconcile to the two
confusions. Report earlier→newest, earlier→other earlier pair and
newest→earlier counts under each readout. For masked predictions
tabulate correct/wrong transitions. Check
$\Delta A=100(\text{fixed}-\text{broken})/N$ on each denominator.

The specific prediction is a useful recovery of earlier information
without a large newest loss. Advance **only to independent validation**
if, in **each** arm, the global change is ≥1 pp (25 net repairs),
earlier accuracy strictly increases, earlier wrong-pair count strictly
decreases, newest change is ≥−3 pp and overall masked change is ≥−1 pp.
These prospective screening thresholds require a net benefit and
bound redistribution. A valid miss in either arm ends this diagnostic
line. A failed integrity check leaves it inconclusive. Publish both
arms and adverse transitions regardless. No threshold search or
winner selection. Neither thousands of rows nor two related models
supply independent seed replication. No significance or causal claim.

A pass would motivate a new preregistration with fresh training seeds,
a separately reserved unseen validation partition and counterbalanced
class orders before training. Since the current checkpoints have
already used the other training rows, a new split requires new models.
The reused development set and fixed order cannot provide confirmation.
A miss could reflect poor prototypes or multimodal geometry even with
useful features. Neither outcome identifies a sleep effect.

## Cost and alternatives

Per model, the extra resident pass costs 500 image forwards in 8
batches of up to 64. Assessment costs 2,500 image forwards in 40
batches shared by both readouts. The pair totals 6,000 image forwards
in 96 calls, zero backward passes, zero updates. Include the native
head on all 3,000 rows per arm (15,360,000 weight MACs) and the extra
12,800,000 cosine MACs on dev per arm, plus normalization and
accumulation. Report wall time by stage, peak RSS, minimum available
RAM and peak PSI. Ten FP32 prototypes cost 20,480 bytes per active
model plus 40,960 transient bytes for FP64 sums, counts, batch
workspace and the existing 500 slots. Stream aggregates only. Keep
images, IDs, individual predictions, weights and prototypes local.

- [Mai et al., CVPRW 2021](https://arxiv.org/abs/2103.13885) compare
  buffered class means and softmax heads, then train representations
  with supervised contrastive replay. Only the readout question is
  addressed here. [Lin et al., CVPR 2023, Table 1](https://arxiv.org/pdf/2304.04408#page=6)
  report 54.9% ER-ACE and 56.8% ER-ACE-NCM on online Split CIFAR-10
  at 500 slots. Their protocol differs in training and does not set a target
  effect size for our six-pass adaptation.
- [Logit adjusted softmax](https://arxiv.org/abs/2311.06460) changes
  the training denominator via $z_c+\tau\log\pi_c$. With separate
  wake and replay means the effective label mass at a step in task $t>0$ is
  $\pi_c=(n_{w,c}/128+t\,n_{r,c}/32)/(1+t)$. This generally differs from the pooled row
  frequency. At task index 4 the wake loss has weight 1/5 although
  wake rows are 4/5 of the batch. A future adaptation would need
  explicit history, zero-count handling and support conventions.
  This marginal alone cannot undo E's missing wake competitors.
- A BN recalibration probe changes the representation and adds
  data passes. First hold BN fixed to isolate the readout comparison.
  Neither alternative is part of this registration.
