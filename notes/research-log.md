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
