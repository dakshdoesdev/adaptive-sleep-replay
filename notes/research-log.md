# Adaptive Sleep Replay: research log

## Evaluation target

The target is **80–90% final mean class-incremental accuracy** on the five-task Split-CIFAR-10 benchmark. Predictions use one shared classifier without a task ID or a test-time class mask. Development scores from a fixed training holdout remain separate from official test results. Replay timing comparisons hold the stream, replay examples, memory budget, and number of wake and replay updates fixed. We will log compute separately, rather than treating equal example counts as equal FLOPs.

## 2026-12-03 · Phase 9 findings and Phase 10 calibration

**Question.** Does a cheap replay-timing score improve the stability–plasticity trade-off when replay exposure is held fixed?

**What we tried.** I compared periodic, random and adaptive timing on a Tesla T4, using a ResNet-18 on Split-CIFAR-10. Each arm processed 47,360 wake examples and 1,536 replay examples in 48 replay updates, with up to 500 retained examples. The controls ran the same probes and ignored the scores. Separately, I ran 64 paired replay/no-replay interventions across two development trajectories to measure how often a replay step helped older examples without harming the current task.

**What happened.** On the single Kaggle development seed, periodic scored 27.84%, random 27.88%, and adaptive 28.52%. Periodic had less mean forgetting than adaptive (3.15 vs. 5.10 percentage points). The adaptive arm with the interference penalty disabled produced the same final accuracy and forgetting as the full score. On the paired diagnostic, old-probe cross-entropy ranked net replay utility better than the proposed head-only score on both development seeds by above-median average precision. This is exploratory and does not establish an adaptive advantage.

**What did not work.** The gradient-interference term did not change the ranking in either diagnostic trajectory. A more expensive directional score performed worse on the trajectory where it was evaluated. The Kaggle comparison was roughly one pass over the stream, with no augmentation and a low replay dose. It can check timing mechanics, but it does not answer whether a stronger training recipe or more replay can improve final accuracy.

**What I am testing next.** Phase 10 first compares a joint-training reference with a stronger continual replay baseline under crop/flip augmentation, momentum, weight decay, and a longer schedule. This separates a weak base training recipe from forgetting. Once the baseline is sound, I will test new timing policies at fixed budget against periodic and within-window random controls. I will report unsuccessful trials as well as improvements, and freeze the setup before testing independent seeds.

**Benchmark context.** Original [DER++](https://papers.neurips.cc/paper_files/paper/2020/file/b704ea2c39778f07c617f6b7ce480e9e-Paper.pdf), Table 2, reports 72.70% class-incremental accuracy at a buffer of 500 and 92.20% for joint training. [OCD-Net](https://ijcai.org/proceedings/2022/0446.pdf), Table 1, reports 81.28% at a buffer of 500 in a much longer task-sequential setup. These are context, not comparisons to the one-pass pilot. Task-incremental numbers with a task ID are not comparable to the target above.

## 2026-12-03 · Phase 10 implementation and sleep-timing estimand

**Training calibration.** I added the [Phase 10 runner and protocol](phase10-training-calibration.md). It separates the joint reference, an ACE-style continual arm and three timing controls. I am evaluating the recipe on a development holdout before committing a longer remote sweep. This arm is not a reproduction of published ER-ACE.

**Mechanism.** I will compare sleep now with the same replay batch delayed by k wake updates. Both branches use the same checkpoint, wake sequence and replay dose. The difference in old and current held-out loss is the [paired timing effect](sleep-timing-mechanism.md). I derived why the leading difference for plain SGD depends on curvature and update order, not on the first-order gradient magnitude. I will test whether a cheap separation of within-class forgetting and cross-group logit bias helps predict that effect. No mechanistic result is claimed here.

## 2026-12-03 · Matched 500-memory calibration completed

**What I tried.** Two passes per task with augmented CIFAR ResNet-18, momentum SGD, cosine decay, a 500-example reservoir, and 18,432 old replay examples per continual arm. Current exposure matched at 92,160 examples. Periodic, random and old-loss trigger used the same 144 replay calls and 9,216 monitor examples. This changed the training regime from Phase 9 and is not a single-variable comparison to it.

**What happened.** The shuffled joint reference reached **72.36%** development accuracy, but its inputs included all classes throughout. The custom masked continual arms reached **18.92%** (continuous), **20.28%** (periodic), **20.60%** (random), and **19.64%** (old-loss trigger). All four scored **0% on the final task** under the shared classifier. The budget checks passed and no AMP updates were skipped. This is a real failure mode of this implementation, not a result about published ER-ACE. See the [raw development summary](../artifacts/phase_10_dev42_two_epoch_m500/summary.json).

**What did not work.** More exposures and replay did not rescue the asymmetric-loss setup. The results make it uninformative to spend a longer GPU sweep on that setup unchanged. Masked wake training and unmasked replay may pull the shared classifier toward old classes; the outcome does not prove that mechanism. I am testing unmasked and class-balanced alternatives and comparing shared-classifier accuracy with a task-aware oracle diagnostic to distinguish bias from a feature-learning failure.

**Sleep mechanism implementation.** I added the equal-dose now-versus-delay runner and tests. Synthetic checks confirm the order and dose, the sign convention, state isolation, and the exact split of logit loss into discrimination and class-group competition. These tests do not establish a real-data timing effect.

## 2026-12-03 · Class-balanced replay loss

**What I tried.** With the same two-pass development stream, 500 memory slots and replay exposure, I compared the masked loss, unmasked sample-count weighting, and unmasked weighting that balances the old and current classes. For zero-indexed task t, the balanced continuous arm uses (CE_current + t × CE_old)/(t+1). The balance formula allocates equal total weight per seen class in expectation. I also tested periodic grouping with the same replay examples.

**What happened.** The masked arm reproduced 18.92% global accuracy and scored 0.00% on the final task globally, but 85.00% when predictions were restricted to its two labels. The restricted number uses task identity and is a diagnostic only. Unmasked sample-count weighting gave 13.56% global accuracy and shifted the failure toward old classes. Class-balanced continuous reached **35.96%**, up **17.04 percentage points** versus the masked reference at matched examples and memory; class-balanced periodic reached **26.88%**. These are single-seed development results. See the [method and commands](phase10b-balance.md) and [recorded metrics](../artifacts/phase_10b_dev42_two_epoch_m500/summary.json).

**Interpretation.** The two-way diagnostic shows the masked model could distinguish the newest pair but failed to select them against all classes. Balancing the unmasked loss partly corrected that trade-off. It did not establish a timing advantage: the continuous arm outperformed the periodic grouping, and the two calculate gradients at different points. A private Kaggle run now measures the separate now-versus-delay contrast on two development seeds.

## 2026-12-03 · Equal-dose sleep timing on two Kaggle T4 trajectories

**Question.** What changes if I move the same replay update four wake batches earlier? I used a split-CIFAR-10 ResNet-18, 500 saved examples, a training-only holdout, a common endpoint at eight wake batches, and a unit current-loss penalty. The two branches reused the same replay batch, wake batches and starting state. The GPU smoke passed before development. Each seed completed 32 score-blind pairs; each branch arm processed 32 replay steps and 256 future wake steps across its pairs.

| Development seed | Endpoint old loss advantage | Endpoint current loss cost | Endpoint net D | Path-average net D | Positive endpoint pairs |
|---|---:|---:|---:|---:|---:|
| 42 | −0.01784 | +0.01769 | −0.03553 | +0.08180 | 13/32 |
| 43 | +0.02674 | −0.03140 | +0.05814 | +0.08000 | 19/32 |

All values are average cross-entropy effects, not percentages. Positive advantage means earlier replay gave lower old loss; positive cost means earlier replay gave higher current loss. Net D is advantage minus cost. Path average is a separate online metric and includes intermediate points before the delayed branch has spent its replay.

**What happened.** Earlier replay improved utility along the path in both trajectories, but the final equal-dose effect reversed across seeds. At the endpoint, the old-class contrast was mostly within-group discrimination on these trajectories, while the current-class contrast was mostly between-group logit competition. That decomposition is descriptive, not an identification of the training mechanism.

**What did not work.** “Always sleep earlier” is not supported. I will keep a fixed schedule as the control and test whether pre-replay within-group loss drift and between-group competition predict the timing effect on new trajectories. I will verify these against old loss alone and task position, not optimize the delay on the two trajectories reported here.

## 2026-12-03 · Six-epoch replay comparison

**What I tried.** I increased the class-balanced training recipe to six passes. All four arms processed 276,480 wake examples and 55,296 replay examples with 500 memory slots. The three sleep timing arms had the same 432 replay calls and 27,648 monitor examples. The continuous control grouped the same replay examples into 1,728 smaller calls, so it is a stronger reference rather than a timing-only match. Evaluation remained a 2,500-image development holdout with no task ID and no official test results.

| Policy | Final Class-IL | Older classes | Latest classes |
|---|---:|---:|---:|
| Continuous class-balanced | **46.24%** | 37.40% | 81.60% |
| Periodic sleep | 41.56% | 35.60% | 65.40% |
| Random sleep | 42.64% | 37.40% | 63.60% |
| Total-old-loss-triggered sleep | 39.44% | 31.00% | 73.20% |

**What happened.** Continuous gained 10.28 points relative to its two-pass run, still on one development seed. The 81.60% result is for the newest classes only; it is not the overall target. The full [development summary](../artifacts/phase_10b_dev42_six_epoch_m500/summary.json) includes matched budget checks and per-task metrics.

**What did not work.** The old-loss trigger was 3.20 points below random and 2.12 points below periodic at matched timing work. Moving to a more selective trigger requires evidence that it predicts when replay is useful, not simply that it detects a loss spike.

**Next hypothesis.** Before spending a replay slot, measure whether loss came from losing discrimination *within old classes* or from changing score competition *between old and new classes*. Use sparse training-only probes disjoint from replay, wake updates and evaluation. Measure recent changes separately, then test whether they predict the same-dose now-versus-delay contrast on entirely held-out seeds. Baselines are current total old loss, time since replay and task position. If the split signal cannot beat these controls, do not deploy it. If it can, learn a conservative gate that falls back to periodic when expected timing benefit is small or uncertain, and test it against equal-budget random and periodic schedules.

## 2026-12-03 · Discrimination-drift gate, frozen screen

**What I built.** The [equation and paper rationale](discrimination-drift-sleep.md) separate within-old-class loss from competition with all other logits. I test whether their recent changes predict the same-replay now-versus-delay benefit, beyond age, task position and total old loss. The [code and reproduction commands](sleep-drift-risk-gate.md) reserve independent probe and outcome images, use preselected checkpoints, and fit, calibrate and test on separate full seeds.

**What happened so far.** The real CIFAR-10 CUDA smoke verified the measurement and fork mechanics. Ten tests passed. The frozen four-seed screen is running (seeds 44–47; 24 pairs each; four-wake delay; eight-wake endpoint; no official test). This is a predictor screen, not a deployed scheduler comparison. With one calibration seed per rotation the conservative gate must abstain at the predeclared risk level, so the screen tests ranking, not the controller’s final accuracy.

**What could rule it out.** If component drift does not improve out-of-seed ranking relative to total-loss and clock controls, it does not justify moving the replay slot. A later online experiment must match replay and probe work and count probe storage inside the memory cap.

## 2026-12-03 · Audited Phase 10D and froze Phase 11

**Result.** I audited all 96 raw matched pairs and independently reproduced
the held-seed ranking. The separated loss drift averaged −0.0622 Spearman /
.5873 AP versus −0.0102 / .6178 for the simple clock. It did not beat both
old-loss controls on AP on any seed. The calibrated policy abstained by
design; this was not a deployed policy trial. I will not tune or promote
that gate from these data.

**Next.** I froze a single-change [applied classifier-displacement screen](phase11-displacement-protocol.md)
against the clock on new development seeds 48–51. Displacement is inspired
by prior work, not claimed as new. The [research state](../RESEARCH_STATE.md)
records exact evidence, failures and outstanding objections.

**Implementation checkpoint.** Phase 11 sources and [reproduction notes](phase11-head-displacement.md)
are available. A real CIFAR-10 RTX 3050 smoke preserved Phase 10D paired exposure,
replay identities, and clock covariates; 14 tests passed. I launched the four
frozen development seeds after registering the decision rule. No full result yet.

**End-to-end control prepared.** I registered [Phase 12](phase12-fixed-replay-placement.md)
on development seeds 52 and 53. A four-wake window moves the same batch from
offset 0 to 3 on the six-epoch class-balanced backbone, with equal within-window
LR, matched update counts, and no sensing probes. CPU mechanics passed. The
full run waits for GPU release and a real CUDA smoke. No result is claimed.

## 2026-12-03 · Phase 11 missed the frozen gate; Phase 12 started

Four new development trajectories (48–51) completed 96 paired forks. Clock
rank correlation averaged +.18609; adding measured head displacement raised
it to +.22826 (mean paired gain +.04217). It helped on three of four seeds,
but missed the preregistered +.05 threshold. Per-seed gains were +.04435,
−.02000, +.02000 and +.12435. AP was .70389 vs .70720, descriptive only.
The risk gate made zero early calls. No forward probes or extra images were
used; timed host instrumentation was about 1.06–1.07 s/seed and the GPU
feature blocks about .030–.042 s. That is not an end-to-end deployment cost.
See the [audit manifest](../artifacts/phase_11_screen/audit-summary.json).
I will not retune or deploy the displacement trigger under this recipe.

After Phase 11 released the GPU, the separately registered Phase 12 CUDA
smoke completed with matching initialization, transformed batches, rates,
exposures and actual update counts, no probes and no AMP skips. The six-epoch
fixed early/late comparison on seeds 52–53 is running. No final Phase 12
result is claimed.

## 2026-12-03 · Phase 12 fixed-placement pilot

Both six-epoch RTX 3050 development pairs completed. Each arm used 2,160
wake/optimizer steps, 276,480 wake exposures, 432 mixed replay events, 55,296
replay exposures, and 500 final memory slots; neither used probes or skipped
an AMP update. The model initialization, wake order, wake augmentation RNG
boundaries, replay payload, and wake/replay learning-rate hashes matched
within each pair. The CUDA smoke additionally verified the actual augmented
tensor hashes; the full runs did not collect those hashes. No official test
was loaded.

| Seed | Placement | Final global Class-IL | Older classes | Newest task | Mean forgetting |
|---|---|---:|---:|---:|---:|
| 52 | Early | 38.76% | 33.85% | 58.40% | 35.00% |
| 52 | Late | 40.16% | 30.65% | 78.20% | 49.95% |
| 53 | Early | 37.92% | 32.60% | 59.20% | 38.40% |
| 53 | Late | 36.20% | 28.55% | 66.80% | 44.05% |

**Decision.** Early minus late on the primary endpoint was −1.40 and +1.72
percentage points (mean +0.16). Neither part of the overnight follow-up rule
was met: consistent nonzero direction and at least 1 point absolute mean.
Early placement reduced forgetting in both runs but also reduced newest-task
accuracy. This is a descriptive trade-off. The mixed update changed which
wake minibatch was paired with replay, as well as its position in optimizer
and normalization history. This experiment does not isolate any one of
those pathways, and two seeds cannot establish their generality. Do not
escalate to official testing on these results.

**Evidence.** [Protocol](phase12-fixed-replay-placement.md) ·
[Audit](../artifacts/phase_12_fixed_placement/audit-summary.json) ·
[Smoke](../artifacts/phase_12_fixed_placement/smoke.json) ·
[Seed 52](../artifacts/phase_12_fixed_placement/seed-52.json) ·
[Seed 53](../artifacts/phase_12_fixed_placement/seed-53.json).

## 2026-12-03 · Phase 13A frozen; Phase 12 error audit

The saved Phase 12 predictions show a larger penalty across tasks than
within the newest pair. Restricting prediction to the newest pair changed
early-minus-late from −19.80 to −4.20 points on seed 52 and from −7.60 to
+0.60 on seed 53. This is a diagnostic using task identity, not a deployable
prediction rule. See the [error audit](phase12-newest-task-errors.md).

I froze the [momentum × placement comparison](phase13-momentum-protocol.md)
before any Phase 13A training. Two existing Phase 12 tests and two Phase 13A
synthetic tests passed, including all six pairwise checks across the four
arms. The full CUDA experiment has not started. No threshold, seed,
normalization layer, or replay weight was changed.

## 2026-12-03 · Compared follow-up methods

Across the eight post-initial task checkpoints from the two Phase 12 seeds,
early replay raised new→old misclassification in all eight and lowered
old→new misclassification in seven. These are repeated checkpoints, not
independent seeds. Published a [ranked follow-up](asr-methods-after-phase12.md)
and a CPU scorer for a one-offset classifier diagnostic. Five synthetic
tests and the CLI smoke passed. Phase 12 count summaries lack logits;
no CIFAR accuracy result for calibration is claimed.

## Phase 14-FP32-v1 laptop seed 62

On 3 December 2026 the laptop completed the strict FP32 retry of seed 62. The seed and controller both exited 0. The four arms used the same initial weights, wake IDs, replay IDs and learning-rate sequence. Each arm recorded 276,480 wake examples, 55,296 replay examples, 2,160 optimizer updates and 2,160 training forwards. Each finished with 500 retained images. Evaluation used 250 held-out training images per class and left the official test split untouched.

| Replay target | Final global Class-IL | Older tasks | Newest task | Mean forgetting |
| --- | ---: | ---: | ---: | ---: |
| Balanced replay (label loss only) | 45.96% | 36.25% | 84.80% | 45.95 pp |
| Full logits | 39.68% | 36.25% | 53.40% | 19.50 pp |
| Seen logits, uncentered | 20.00% | 21.50% | 14.00% | 24.60 pp |
| Seen logits, centered | 42.36% | 36.40% | 66.20% | 34.40 pp |

Centering improved final accuracy by 22.36 percentage points relative to uncentered seen logits. Compared with balanced replay, centering gained 0.15 points on older tasks and lost 18.60 points on the newest task, leaving final accuracy 3.60 points lower. These are paired differences within a single development seed. The advancement gate requires four valid seeds, so there is no advancement.

The interrupted first FP32 attempt saved balanced and full only. Its summary is incomplete and it has no seed exit record. The table uses all four arms from the completed retry alone. All 19 entries in the frozen checksum manifest verified, including the source, training input files and strict FP32 wrapper. That wrapper disables TF32 and checks gradients before each step and parameters and momentum afterward. The retry controller differs from the frozen controller only in limiting its loop to smoke and seed 62. The audit records both controller hashes. The stream hashes cover IDs and learning rates. Augmented tensors and final weights were not archived in the seed summary.

The original AMP cohort remains stopped. Seed 63 was rejected in the seen arm at zero-based task 1, step 60 after an AMP skip. At the time of this laptop audit, the separate Kaggle FP32 seed 63 was reported queued. Its [completed cloud audit](#phase-14-fp32-v1-kaggle-seed-63) follows. All numbers above come from the laptop FP32 cohort alone. [Seed 62 audit](../artifacts/phase14_fp32_v1_seed62_audit.json) · [Four-arm definitions and gate](phase14-centered-replay.md#frozen-decision).

## Phase 14-FP32-v1 Kaggle seed 63

On 4 December 2026 we audited the original output files for both notebook versions. Version 1 stopped at a stage-selector assertion during startup and produced no seed summary. Version 2 completed the four-arm FP32 smoke and seed 63 on Tesla T4 hardware. The full seed summary contains the original per-arm records for each of five task boundaries. We recomputed global accuracy from the five final task accuracies, older-task accuracy from the first four, and forgetting from the earlier task maxima and final accuracies.

| Replay target | Final global Class-IL | Older tasks | Newest task | Mean forgetting |
| --- | ---: | ---: | ---: | ---: |
| Balanced replay (label loss only) | 47.08% | 37.35% | 86.00% | 46.80 pp |
| Full logits | 34.20% | 34.00% | 35.00% | 18.45 pp |
| Seen logits, uncentered | 16.68% | 15.70% | 20.60% | 26.35 pp |
| Seen logits, centered | 40.28% | 33.30% | 68.20% | 34.00 pp |

Centering gained 23.60 percentage points over uncentered seen logits. Balanced replay led centered replay by 6.80 points overall, 4.05 on older tasks and 17.80 on the newest task. Only seed 63 contributes to this cloud block. The four-seed advancement criterion remains unmet. The laptop FP32 and original AMP records retain their separate cohort histories.

All four arms shared the initialization, wake-ID, replay-ID and learning-rate hashes. Each recorded 276,480 wake examples, 55,296 replay examples and 2,160 optimizer updates and training forwards. All eight exported runner dependencies matched the pinned source revision. The strict wrapper disables TF32 and checks gradients, parameters and momentum. It restricts the CIFAR loader's integrity checks to training shards. The run used the training holdout and reported no official-test access.

The export includes task-level accuracies and prediction histograms. It contains no checkpoints, archived target tensors or per-example logits for retrospective rescoring. The ID-stream hashes do not attest to augmented-pixel equality. [Sanitized seed 63 audit](../artifacts/phase14_fp32_v1_kaggle_seed63_audit.json) · [Registered gate](phase14-centered-replay.md#frozen-decision).

## Phase 14-FP32-v1 post hoc newest-task error diagnostic

At the final evaluation, which labels did the model choose for the newest task? Each hardware block uses 500 held-out **training** images, 250 each from true classes 8 and 9. The evaluator checks the true task before counting the ten-way predictions, so the final histogram row is conditioned on these 500 images.

| Hardware and seed | Replay arm | Ten-way correct | Newest-pair masked correct | Predicted old (0–7) | Wrong within newest pair | All ten-way errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Kaggle T4 · 63 | Label only | 430/500 (86.0%) | 443/500 (88.6%) | 25/500 (5.0%) | 45/500 (9.0%) | 70/500 (14.0%) |
| Kaggle T4 · 63 | Centered | 341/500 (68.2%) | 414/500 (82.8%) | 104/500 (20.8%) | 55/500 (11.0%) | 159/500 (31.8%) |
| Laptop RTX 3050 · 62 | Label only | 424/500 (84.8%) | 445/500 (89.0%) | 29/500 (5.8%) | 47/500 (9.4%) | 76/500 (15.2%) |
| Laptop RTX 3050 · 62 | Centered | 331/500 (66.2%) | 426/500 (85.2%) | 121/500 (24.2%) | 48/500 (9.6%) | 169/500 (33.8%) |

On Kaggle seed 63, centered replay had 89 more ten-way errors than label-only replay. The net increase comprised 79 more old-class predictions and 10 more wrong predictions within the newest pair. Separately, restricting predictions to the newest pair reduced the accuracy gap from 17.8 to 5.8 percentage points.

On laptop seed 62, the 93 additional ten-way errors comprised 92 more old-class predictions and one more wrong prediction within the newest pair. The accuracy gap under the pair mask was 3.8 points, compared with 18.6 points for ten-way predictions.

These are aggregate differences within each hardware block. The task mask supplies the true task at prediction time. Its accuracy is a separate readout and does not enter the error partition. The saved records cannot identify which individual images changed predictions between arms, establish what features were retained, or estimate what a fitted calibration procedure would recover. This post hoc comparison does not change the study gate. [Counts and source digests](../artifacts/phase14_fp32_newest_task_errors.json) · [Evaluation code](../experiments/phase10_balance.py).

## Matched placement pilot, 21 December 2026 (laptop clock)

Separate development question, independent of the stopped Phase 14 gate.
[Protocol](matched-placement.md) frozen at f33b4b0 from 957421f, audit bcf851f.
The old Python environment was absent. Rebuilt Python 3.12 with torch 2.11.0,
torchvision 0.26.0 and scipy in ~/Work/tries/.task-artifacts/matched-placement/env.
From the matched-placement worktree with that environment active:

```
python -m unittest experiments.test_phase13_momentum experiments.test_phase14_distillation
Ran 6 tests in 0.485s

OK
python -m unittest experiments.test_matched_placement
Ran 1 test in 0.000s

OK
verified per arm 16 wake 8 replay
```

Full regression stdout/stderr in tests.log under the same artifact root.
CUDA smoke via the actual CLI passed ordered event and stream checks,
16 wake and 8 replay steps per arm, peak allocated 1,213,259,776 bytes.
Smoke metrics excluded. No concurrent training. Commands with A set to that root:

```
python -m experiments.matched_placement --data-dir ../../../adaptive-sleep-replay/data --out "$A/smoke" --smoke
python -m experiments.test_matched_placement "$A/smoke/summary.json"
python -m experiments.matched_placement --data-dir ../../../adaptive-sleep-replay/data --out "$A/seed71"
python -m experiments.test_matched_placement "$A/seed71/summary.json"
```

Seed 71, RTX 3050, 1857.75 s training plus evaluation, including final task
on reduced GPU power. Peak allocation 1,213,786,112 bytes. Audit output:

```
verified per arm 2160 wake 1728 replay
```

All ordered stream digests matched. Each arm saw 276,480 wake and 55,296
replay examples, 3,888 updates. Last equal-dose window of each task,
unmasked Class-IL percent (aggregate / old / newest):

| Task | Alternating | Grouped |
|---|---|---|
| 1 | 92.40 / — / 92.40 | 92.40 / — / 92.40 |
| 2 | 50.60 / 77.40 / 23.80 | 50.80 / 80.20 / 21.40 |
| 3 | 45.40 / 55.30 / 25.60 | 45.40 / 56.50 / 23.20 |
| 4 | 48.85 / 49.20 / 47.80 | 46.40 / 49.67 / 36.60 |
| 5 | 49.08 / 45.90 / 61.80 | 47.28 / 47.60 / 46.00 |

Final grouped minus alternating −1.80 / +1.70 / −15.80 points. No advancement.
One paired seed cannot establish superiority or persistence. No additional runs.
Local SHA-256 records under the artifact root:

```
03a03d47352b47ec16b7f0ddfe6ceabf33b28b5d759dcf552bbe156b121858e6  smoke/summary.json
8884c6a331eb7c365d6834a78b1cf4501ff8c7c8c87a397d52c62cbb9e208488  seed71/summary.json
8eb14cc19ef869016aa04f70d6ddabf3a53dd68854fb472df8ce20b7cc9e2962  tests.log
```

## Phase 13A CUDA mechanics only, 27 December 2026

[Seed 913 report](../artifacts/phase13a_cuda_smoke_913.json) from e4147b2,
RTX 3050 Laptop GPU, torch 2.11.0+cu130, AMP. Registered CLI with --device cuda
--smoke, 18:40:08–18:40:14 IST (5.629 s wall). Two CPU tests passed in 0.359 s.
Separate audit matched source hashes, initialization, per-task stream, augmentation
and LR hashes, memory sizes 20/40, and second-task slots [0,4] versus [3,7].
Each arm completed 16 optimizer updates, 256 wake and 32 replay examples
(two mixed replay steps), zero skips or probes. No model checkpoints saved.
The CLI loops through all four registered seeds without a single-seed option.
Stopped after smoke. No development result or gate decision.

## Phase 13A staged execution, 27 December 2026

Run control only. The optional --seed selector skips other entries after
canonical enumeration. Unchanged default, protocol, training, AMP rejection,
whole-seed FP32 retry and decision. The per-seed complete flag describes four
arms only. A selected run is marked partial_study and study complete is false.
Three CPU tests passed in 0.308 s, including mocked CLI equivalence for all
four positions. No development seed found in local archives before seed 54.

### Seed 54 only, partial study

At 2fb52ee ran python -m experiments.phase13_momentum with --device cuda
--seed 54 and the training-only development partition. [Arm records](../artifacts/phase13a_seed54/seed.json)
and [partial decision](../artifacts/phase13a_seed54/study.json). Protocol SHA-256
f86f2d6e80a610cdfaa6947002e7bb2c0569515607c568afc89927ef79e2330b.
RTX 3050 Laptop, torch 2.11.0+cu130, AMP, 18:42:50 IST start, 517.231 s wall.
No skips, retries, probes or model checkpoints. Independent audit verified
source hashes, initialization, available stream and LR hashes, replay slots,
memory, final metrics and 126 matching flags. Transformed batch hashes
were smoke-only. Each arm used 2160 updates, 276480 wake examples and
55296 replay examples in 432 mixed steps. Peak allocation 750549504 bytes.

| Arm | Overall % | Old % | Newest % | Training s |
|---|---:|---:|---:|---:|
| Reference early |39.40|30.55|74.80|128.071|
| Reference late |39.88|32.25|70.40|127.922|
| Plain early |42.12|34.75|71.60|126.827|
| Plain late |41.72|35.05|68.40|126.831|

Newest early minus late +4.4 and +3.2 pp, interaction −1.2 pp.
The recipes differ in momentum and Nesterov. No isolated causal attribution.
Seeds 55–57 remain unrun. Neither gate flag is true with this partial study.

### Seed 55 only, 29 December 2026

At f093dda ran python -m experiments.phase13_momentum with --device cuda
--seed 55 on the development partition. [Raw arms](../artifacts/phase13a_seed55/seed.json)
and [two-seed partial summary](../artifacts/phase13a_seed55/partial.json).
RTX 3050 Laptop, torch 2.11.0+cu130, AMP, 18:09:57–18:48:36 IST,
2318.562 s wall. No rejected attempts, skips, probes or model checkpoints.
Peak allocation 751598080 bytes. Independent audit confirmed all 126 flags,
source and protocol hashes, holdout, initialization, per-task wake order,
augmentation RNG boundaries, replay content, LR hashes, placement and
memory counts. Full runs omit transformed tensor hashes. Per arm 2160
updates, 276480 wake and 55296 replay examples in 432 mixed replay steps.

| Registered order | Overall % | Old % | Newest % | Training s |
|---|---:|---:|---:|---:|
| Reference late |40.76|32.30|74.60|579.228|
| Plain early |42.40|34.00|76.00|568.157|
| Plain late |42.60|35.25|72.00|568.117|
| Reference early |40.04|31.60|73.80|578.465|

Newest early minus late in points, reference −0.8, plain +4.0,
plain minus reference +4.8. Means across 54 and 55 are +1.8, +3.6
and +1.8 respectively. Incomplete study. No gate conclusion or causal
attribution to momentum alone. Seeds 56 and 57 remain unrun.

### Seed 56 only, 30 December 2026

At 1329fa0 ran python -m experiments.phase13_momentum with --device cuda
--seed 56 on the development partition. [Arm records](../artifacts/phase13a_seed56/seed.json)
and [three-seed partial summary](../artifacts/phase13a_seed56/partial.json).
RTX 3050 Laptop, torch 2.11.0+cu130, AMP, 19:11:00–19:49:43 IST,
2322.658 s wall. No rejected attempts, skips, probes or model checkpoints.
Peak allocation 750549504 bytes. Independent audit confirmed all 126 flags,
source and protocol hashes, holdout, initialization, per-task wake order,
augmentation RNG boundaries, replay content, LR hashes, placement and
memory counts. Full runs omit transformed tensor hashes. Per arm 2160
updates, 276480 wake and 55296 replay examples in 432 mixed replay steps.

| Registered order | Overall % | Old % | Newest % | Training s |
|---|---:|---:|---:|---:|
| Plain early |43.48|36.20|72.60|570.414|
| Plain late |43.12|36.60|69.20|569.153|
| Reference early |40.76|33.60|69.40|579.030|
| Reference late |38.88|32.75|63.40|578.935|

Newest early minus late in points, reference +6.0, plain +3.4,
plain minus reference −2.6. Means across 54–56 are +3.20, +3.53
and +0.33 respectively. Seed 57 remains unrun. The study is incomplete.
Only one reference contrast is negative, so the registered requirement
of three negative contrasts in four cannot be met. No change to the gate.

### Phase 13A complete, 30 December 2026

Seed 57 ran from a3dead0 via experiments.phase13_momentum --device cuda
--seed 57, unchanged protocol. RTX 3050 Laptop, torch 2.11.0+cu130, AMP.
19:55:53–20:34:33 IST, 2319.684 seconds wall. Highest sampled GPU
temperature 49.66 °C, peak allocation 750549504 bytes. No AMP rejection,
retry or model checkpoint. The temperature logger initially rejected decimal
readings, corrected while the same process continued. One monitoring
disconnect, no interruption of training. The frozen torchvision loader checks
file integrity including test_batch MD5, but deserializes and scores only
training-partition data. No test predictions, tuning or test labels used.

| Seed 57 order | Overall % | Old % | Newest % | Masked newest % | Forgetting pp | Train s |
|---|---:|---:|---:|---:|---:|---:|
| Plain late |41.76|33.10|76.40|88.0|42.60|569.711|
| Reference early |41.24|32.85|74.80|85.6|43.10|578.980|
| Reference late |42.56|35.15|72.20|84.8|43.10|578.962|
| Plain early |41.88|33.50|75.40|87.2|45.65|569.148|

[Seed record](../artifacts/phase13a_seed57/seed.json) and
[combined decision and source record digests](../artifacts/phase13a_seed57/complete.json).
Each study.json is the partial CLI output for that invocation. The combined
report uses all four records in canonical order. Recomputed final metrics,
effects and matching flags from task records. All 504 checks passed across
16 arms. Each arm had 2160 updates, 276480 wake examples and 55296 old
examples in 432 mixed updates, no probes or skips. Matched initialization,
ordered wake, raw replay, augmentation RNG boundaries, LR and memory size
within seed. Only smoke hashed actual transformed batches.

| Seed | Reference early/late newest % | Plain early/late % | d(.9) | d(0) | Interaction pp |
|---|---|---|---:|---:|---:|
|54|74.8 / 70.4|71.6 / 68.4|+4.4|+3.2|−1.2|
|55|73.8 / 74.6|76.0 / 72.0|−0.8|+4.0|+4.8|
|56|69.4 / 63.4|72.6 / 69.2|+6.0|+3.4|−2.6|
|57|74.8 / 72.2|75.4 / 76.4|+2.6|−1.0|−3.6|
|Mean|||+3.05|+2.40|−0.65|

Reference penalty required ≤−2 pp and ≥3 negative signs, observed +3.05
and one negative. Interaction required ≥+2 and ≥3 positive signs after
reference replication, observed −0.65 and one positive. Neither passed.
No retuning. Changing Nesterov and momentum together cannot isolate a cause.

## Phase 15 calibration • 30 December 2026

[Predeclared diagnostic](phase15-calibration.md) frozen at 90affc5.
Implementation 3c4eef0. Initial smoke stopped before training because
make_schedules returns a list of arrays. Converted the schedule to an array
for the multiset check, added CLI regression, reran the unchanged smoke
design. CUDA seed 972 passed all arms and restored checkpoint states.
CPU suite passed 21 tests in 14.156 s. Separate CPU verifier loaded
all five smoke checkpoints. [Run ledger](EXPERIMENT_CHECKPOINTS.md).
The existing browser showed Kaggle Login and Sign Up. No Kaggle job or
quota consumed. All work in this block used a single laptop GPU serially.

### Seed 72 • diagnostic complete

[Five-arm results and independent checks](EXPERIMENT_CHECKPOINTS.md#seed-72--completed-30-december-2026)
from 3c4eef0. Joint reached 85.92%, continuous class-balanced ER500 45.32%
and ER2000 61.96%. In the separate equal-compute comparison, mixed reached
52.92% and dedicated 18.00%. All dedicated predictions were in the last pair,
also verified by independently reloading terminal weights on CPU. Report the
full failure, including zero old-task accuracy. Only the memory flag passed.
The joint readout selects a future duration diagnostic. No extra seeds,
test tuning or representation claim. See [next decision](RESEARCH_ROADMAP.md#decision-after-seed-72).

## Phase 16 • seed 73 and parallel frozen-model analysis, 30 December 2026

Registered at eaff356 and trained from db9c6b6 using the training-only loader.
25 CPU regression tests passed. CUDA smoke 973 passed. The four-arm pilot
took 54m59s internal, below its 80-minute cutoff. The
[complete duration ledger](EXPERIMENT_CHECKPOINTS.md#seed-73--duration-pilot-complete-30-december-2026)
reports paired hashes, exact doses, checkpoint verification, first-two-pair
declines and CPU discrepancies. Joint +3.08 pp, ER +2.16 pp. Replication
flag only. No retuning, extra seed or official test. No authenticated Kaggle
session in the connected browser. No Kaggle or paid resources consumed.

A separate post-hoc [seed 72 diagnostic](pair-competition.md) on CPU alone
checked the loss and error identities and bounded fixed pair shifts.
No weights were updated or fitted. The [head constraint](memory-margin-proposal.md)
remains a proposed future experiment. No novelty claim.

## Phase 16 • ER500 replication 74 and 75, 30 December 2026

Froze seeds 74–77 and the aggregate decision in 1c74987 before smoke or
training. Staged one pair at a time from d335e2a with unchanged pilot
training code. Smoke 974 and both paired seeds passed the CLI and
local state audits. Serial internal time including smoke was 3,581.011 s.
[Checkpoint ledger](EXPERIMENT_CHECKPOINTS.md#first-allocation--two-of-four)
records budgets, hashes, resource readings and all CPU count discrepancies.

Two of four registered seeds complete. Extra duration gave +1.86 pp mean
global accuracy with +9.8 pp on newest and −0.125 pp on earlier pairs.
Both earliest pairs declined twice. No advancement, no extension to this
allocation. Run 76 then 77 after fresh preflight in a later allocation
regardless of these results. No pilot repeats, test use, Kaggle session,
paid compute or changes to the gate.

The [separate CPU diagnostic](frozen-head-gradients.md) used 1,500
training-memory image forwards and no updates. Group and full CE gave the
same conflict sign on the archived models despite distinct constraints.
Within-pair signs varied. No training intervention or selection followed.

CPU regression output before smoke was `Ran 27 tests in 14.480s`, `OK`.
The expanded post-run command returned `Ran 37 tests in 14.362s`, `OK`.

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest experiments.test_phase16_replication \
  experiments.test_phase16_duration experiments.test_phase15_calibration \
  experiments.test_phase10_training experiments.test_phase10_balance \
  experiments.test_phase12_fixed_placement experiments.test_phase13_momentum \
  experiments.test_phase14_distillation experiments.test_matched_placement \
  experiments.test_memory_margin_math experiments.test_pair_competition \
  experiments.test_group_offset_calibration
```

## Phase 16 • duration replication closed, 31 December 2026

Used the same 60a415f checkout for both remaining seeds after verifying
the registered sources, first two archives and partial aggregation.
The expanded CPU regression command above returned `Ran 37 tests in 14.321s`
and `OK`. Only 76 then 77 trained, er6 then er12 on each. No repeats,
external compute or test access. Their combined internal time was
59m26s. [Raw summaries and state checks](EXPERIMENT_CHECKPOINTS.md#second-allocation--31-december-2026)
include the one-count CPU discrepancy at the seed 77 midpoint.

The [four-seed gate](EXPERIMENT_CHECKPOINTS.md#four-seed-decision) passed
on the registered CUDA endpoints and on independent count arithmetic.
Mean global gain +2.80 pp at double the updates. Seed 77 accounted for
more than the total earlier gain. Both earliest pairs declined on average.
Retain twelve passes as a higher-cost comparator. The
[cost review](RESEARCH_ROADMAP.md#duration-cost-and-benefit) explains
why six passes remain the reference. No new training in this allocation.

## Phase 17 • seed 78, 31 December 2026

The existing class-balanced draw uses replacement within label. Registered
[window coverage and exposure bounds](phase17-coverage.md) at 224db41
and ran from 4cd4e9b. CPU tests before CUDA returned
`Ran 42 tests in 14.433s`, `OK`. The command was

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest experiments.test_phase17_coverage \
  experiments.test_phase16_replication experiments.test_phase16_duration \
  experiments.test_phase15_calibration experiments.test_phase10_training \
  experiments.test_phase10_balance experiments.test_phase12_fixed_placement \
  experiments.test_phase13_momentum experiments.test_phase14_distillation \
  experiments.test_matched_placement experiments.test_memory_margin_math \
  experiments.test_pair_competition experiments.test_group_offset_calibration
```

CUDA smoke 978 passed with both CPU state checks. Only the seed 78
development pair followed. It took 19m49s internal. See the
[checkpoint ledger](EXPERIMENT_CHECKPOINTS.md#phase-17-window-coverage)
for verification, adverse effects and cost. With 55,296 old images per
arm, cycles cut within-window repeats from 13,935 to 3,024. Draw calls
took 0.137 s versus 0.107 s. Global +1.76 pp, earlier +1.80 and newest
+1.60. All five global pairs improved but masked changes were −2.0,
−1.2 and −0.2 pp on the final three pairs. The pilot flagged
[replication only](RESEARCH_ROADMAP.md#phase-17-replication-proposal).
No further seed, sleep intervention, paid compute, Kaggle or test access.

## Phase 17 • fresh replication 79–81, 31 December 2026

Registered at 97a20e4 and trained via d5447da on the unchanged pilot
sampler and training loop. CPU regression command was the preceding
Phase 17 command with experiments.test_phase17_replication added.
Output was `Ran 45 tests in 14.363s` and `OK`. Reverse-order smoke 979
and all six development arms passed reconstruction and checkpoint audits.
Serial development time 59m30s internal. See the [ledger](EXPERIMENT_CHECKPOINTS.md#phase-17-replication)
for all endpoints, CPU discrepancies, costs, uncertainty and commands.

The sampler changed coverage as intended but global differences were
−0.24, −1.40, +0.64 pp. Earlier accuracy declined in every pair of runs.
Neither required positive count remains attainable. Study incomplete.
No change to criteria, no pilot pooling and no advancement. Finish 82
only after a separate preflight, then record the complete decision.
No other experiments, test access, Kaggle or paid resources.

## Phase 17 • complete, 31 December 2026

Seed 82 ran cycle first then replacement at cde3d99, unchanged sources
and gate. The previous allocation's regression command returned
`Ran 45 tests in 14.178s` and `OK`. Prior partial aggregation reproduced
exactly. Seed 82 took 19m49s internal. Both terminal FP32 reloads added
one correct and removed one wrong-pair prediction relative to CUDA.
See the [closure audit](EXPERIMENT_CHECKPOINTS.md#phase-17-closure).

All four coverage manipulations worked. The frozen gate failed.
Global −0.77 pp, earlier −1.6625 pp (0/4 positive), newest +2.80 pp.
The second pair failed its safeguard. Stop shuffled-window replay.
No new training, test access or external compute followed.

[Next protocol draft](phase18-head-comparison-draft.md) specifies a
matched sham, full CE and group-mass head comparison, local falsification
test and terminal criteria. A scalar arithmetic check of its four-logit
counterexample gave pre-projection dot −0.25, projected dot 0 and actual
group-loss increase 0.2402290139 nats. This is a mathematical example,
with no trained model. No projection experiment was run.

## Phase 18 • registration, smoke and first triplet, 31 December 2026

Protocol at e8e9a4b and implementation at 5891e27. Before CUDA,
the CPU command below returned `Ran 51 tests in 14.263s`, `OK`.

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest experiments.test_phase18_head \
  experiments.test_phase17_replication experiments.test_phase17_coverage \
  experiments.test_phase16_replication experiments.test_phase16_duration \
  experiments.test_phase15_calibration experiments.test_phase10_training \
  experiments.test_phase10_balance experiments.test_phase12_fixed_placement \
  experiments.test_phase13_momentum experiments.test_phase14_distillation \
  experiments.test_matched_placement experiments.test_memory_margin_math \
  experiments.test_pair_competition experiments.test_group_offset_calibration
```

CUDA smoke 983 and seed 83 ABC passed mechanics and checkpoint checks.
See [the ledger](EXPERIMENT_CHECKPOINTS.md#phase-18-head-comparison) for
timing, state provenance, the one-count CPU difference, rounding and
the limits of first-order feasibility. C had lower local group loss
than both alternatives on A, yet finished 0.96 pp below A globally and
0.006158 nats higher on earlier group loss. C beat B by 1.76 pp globally
and lost 1.80 pp on newest. No inference or advancement from one triplet.
Leave 84–86 for later allocations. No other training, official test
access, paid or Kaggle run.

## Phase 18 • seeds 84 and 85, 31 December 2026 IST

Rechecked all source digests at 5e418b7 and reproduced the previous
partial. The seed 83 regression command returned `Ran 51 tests in 15.755s`
and `OK`. BCA then CAB ran serially, 3,602.524 seconds internal.
[Ledger](EXPERIMENT_CHECKPOINTS.md#phase-18-second-allocation) contains
terminal scores, all adverse effects, matched budgets, state discrepancies,
rounded feasibility counts and seed-level uncertainty. No change in
runner or gate. A precision check on the reporting calculation caught
a rounded t critical value. The supplement uses the exact df=2 expression.

C was locally favorable on A versus both alternatives on all three
seeds. It beat A globally only on 85 and B only on 83. The registered
three-win counts cannot be reached. No promotion, no method change.
Leave 86 CBA for the next allocation. No official test or additional
training, Kaggle access or paid compute.

## Phase 18 closure • 31 December 2026 IST

Recovered the original seeds 84 and 85 without training. Recomputed
the three-seed partial and verified remote e1afe0e before the last run.
The CPU suite returned `Ran 51 tests in 14.463s` and `OK`. Seed 86
ran CBA from 06:23:28 to 06:53:39 on the idle-at-launch RTX 3050 Laptop.
Internal duration 1,801.641 s, sampled peak 49.62 °C and 712 MiB.
No skips or guard violations. See the [ledger](EXPERIMENT_CHECKPOINTS.md#phase-18-closure)
for complete execution, hashes, counters and CPU differences. Seed 86
CUDA global results were C 43.44%, B 42.08%, A 42.80%. The CPU reload of
A had one fewer correct and one more wrong-pair error on pair three.

The [decision](../artifacts/phase18_head/complete.json) reproduced
exactly. The [independent contrasts](../artifacts/phase18_head/intervals_83_86.json)
agreed on every gate condition. C improved frozen-feature group loss
on all four seeds against both alternatives, but its global changes
were only +0.02 pp vs A and +0.45 pp vs B with two wins each. Earlier
group loss increased on average in both comparisons. Stop this variant.
Retain ordinary ER6. Documented one [follow-up](replay-logit-persistence-proposal.md)
without running it. No other training or official test access.

## Phase 19 • registration, smoke and seed 87, 31 December 2026 IST

Registered 87 AD, 88 DA, 89 AD and 90 DA at 7772bf9. Verified the
research branch at 716d896 including [CUDA smoke 987](EXPERIMENT_CHECKPOINTS.md#phase-19-mechanics)
before the first full pair. CPU regression returned `Ran 59 tests in
14.466s` and `OK`. The matched shared-batch DER++ adaptation retains
the class-balanced ER6 objective and adds a 0.2 old-logit penalty
inside the old loss. The control computes the same graph at zero weight.

[Seed 87](EXPERIMENT_CHECKPOINTS.md#phase-19-seed-87) ran AD only,
07:08:43–07:28:46 IST. Internal time 1,194.225 s. Peak sampled 49.78 °C
and 712 MiB. Zero skips. Model and target reloads passed. Independent
reservoir, target, count and endpoint calculations agreed. The CPU and
CUDA terminal correct and wrong-pair counts matched for both arms.

All four stability and transfer signs were favorable. The global
change was +0.32 pp, earlier +4.20, newest −15.20 and masked −3.56.
Keep all adverse effects. The [partial decision](../artifacts/phase19_logits/partial_87.json)
is pending. Do not promote from one seed. No additional seed, official
test access, paid compute or remote GPU job.

## Phase 19 • seed 88, 31 December 2026 IST

Verified the unchanged registration and source. The 59 CPU tests
passed in 14.346 s. Ran 88 DA in 1,193.980 s internal. D scored 25.00%
versus A 45.24%. Newest accuracy fell 69.40 pp. The gate is pending at
two pairs. CPU count differences are disclosed, CUDA results retained.
Preserve the full registered order and publish this pair before 89.

[CUDA, CPU, costs and paired uncertainty](EXPERIMENT_CHECKPOINTS.md#phase-19-seed-88) ·
[Decision](../artifacts/phase19_logits/partial_87_88.json)

## Phase 19 • seed 89, 31 December 2026 IST

Ran 89 AD after publication of 88, with 1,194.268 s internal time.
A scored 45.52% and D 33.88%. D lost 51.80 pp on the newest task and
6.24 pp masked. CPU verification differed only by one extra wrong-pair
prediction for D on pair five. CUDA results retained. The three-seed
report is pending. Only 90 DA remains.

[CUDA, CPU, costs and paired uncertainty](EXPERIMENT_CHECKPOINTS.md#phase-19-seed-89) ·
[Decision](../artifacts/phase19_logits/partial_87_89.json)

## Phase 19 • seed 90, 31 December 2026 IST

Completed 90 DA at unchanged 7772bf9 sources after verifying the
three-pair remote. Internal time 1,194.250 s. A 41.64%, D 39.68%.
Preserved all CPU differences and CUDA endpoints. Four seeds now
complete. Diagnostic signs favored D on every seed, yet mean global
Class-IL fell from 43.58% to 35.20%. All five accuracy conditions
failed including newest −39.10 pp. Stop this variant and keep ER6.
No retuning, extra seed, paid compute or official test.

[CUDA, CPU, costs and paired uncertainty](EXPERIMENT_CHECKPOINTS.md#phase-19-seed-90) ·
[Decision](../artifacts/phase19_logits/complete.json)

After verification of b703af1, documented a single [read-only design](phase19-target-quality-diagnostic.md).
The analytic logit direction agreed with 15 synthetic finite-difference
checks including the tie boundary. No new model inference, checkpoint
diagnostic or training was run for this proposal.

## Phase 19 wrong-rival diagnostic • 31 December 2026 IST

Verified remote 8f039eb before inference. Six synthetic tests passed
in 0.023 s. The [archive checks and stop record](EXPERIMENT_CHECKPOINTS.md#phase-19-archive-diagnostic)
confirm all eight archived checkpoints, target streams and first-pair
target equality. After 87 completed its 58 CPU forwards the external
monitor stopped the job at 1.13% full memory PSI over 10 s. No saved
diagnostic estimates. No retry, training, GPU work or official test.
Documented one [ER-ACE adaptation proposal](phase20-er-ace-proposal.md)
based on the original study and source comparison. The interrupted
diagnostic supplies no evidence for choosing or promoting a baseline.

## Phase 20 registration and host stop • 31 December 2026 IST

Verified the paper and pinned implementation against the
[proposal](phase20-er-ace-proposal.md). Froze the [protocol](phase20-registration.md)
at 1246fff before writing the comparison. E changes the incoming
denominator only. Replay includes admitted current examples in both
arms. The weighted incoming bias sum on E is zero, but replay's sign
depends on predicted pair mass minus its actual label fraction.
The separate prediction concerns earlier→newest errors.

[Preflight and static checks](EXPERIMENT_CHECKPOINTS.md#phase-20-preflight)
record 0 of 61 samples reaching the memory floor. Stopped at source
verification without executing the new code. Regression, CUDA smoke
and 91 RE all remain pending. No change to the Phase 19 decision or
inconclusive diagnostic.

## Phase 20 regression and CUDA smoke • 31 December 2026 IST

[Smoke interruption and hashes](EXPERIMENT_CHECKPOINTS.md#phase-20-smoke-interruption).
The 17-module CPU regression passed all 69 tests in 14.286 s. Both
991 RE CUDA arms completed 16 updates each with zero skips. The next
host check blocked CPU verification. Full memory PSI avg10 was 0.32%
at the nearest sample, above the preflight limit. Preserved both
states, verified the saved digests and stopped. No seed 91 run, no
change to gates or reference. Next eligible action is `--verify 991`
on the existing states after a fresh preflight.

## Phase 20 seed 91 • 31 December 2026 IST

Smoke 991 CPU reload passed with exact CUDA count agreement. Seed 91
RE completed and its local audit passed. E−R final global was +1.08 pp,
earlier +6.55 pp, newest −20.8 pp and masked −0.12 pp. E's CPU
newest count was 337 while rounded CUDA count was 338. This paired
seed remains partial evidence, with no advancement decision.
[Checkpoint ledger](EXPERIMENT_CHECKPOINTS.md#phase-20-seed-91)
contains hashes, resource totals, counts and full confusion directions.

## 31 December 2026 IST • Phase 20 closed incomplete

The [individual newest floor](EXPERIMENT_CHECKPOINTS.md#phase-20-closure)
rules out advancement on the only complete pair. Preserve the seed
92 stop and end the study at 1/4. [Frozen NCM registration](frozen-ncm-registration.md)
selects both final seed 91 models by completion and prespecifies one
paired comparison per model. Archive review used metadata only.
No training, checkpoint load, inference or new outcome.
