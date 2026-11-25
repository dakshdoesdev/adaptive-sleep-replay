> **Research audit (2026-11-25):** Earlier Phase 8 claims are superseded by [the evidence audit](../artifacts/PHASE_08_RESULTS.md). The cloud log reports 10 epochs, 79/90 runs succeeded, and measured FLOPs are unavailable. Current model fixes require new experiments. Treat this document as a historical draft, not verified publication evidence.

# Open Science Framework (OSF) Formal Study Pre-Registration

**Study Title:** Empirical Bounds and Compute-Accounting of Forgetting-Triggered Consolidation in Continual Learning  
**Lead Investigator / Author:** Daksh Verma (BCA AI, Chitkara University, Punjab, India)  
**Affiliation:** Chitkara University Institute of Engineering and Technology (CUIET)  
**Working Repository:** `adaptive-sleep-replay` (Evaluated via official Mammoth CL Framework)  
**Pre-Registration Date & Timestamp:** 2026-11-17 11:47:00 IST (UTC+05:30)  
**Status:** Pre-registered before test-seed evaluation (Dev seeds: 42–46; Frozen Test seeds: 47–51).

---

## 1. Research Questions & Hypotheses

This study formally investigates whether event-driven, forgetting-triggered sleep consolidation can outperform continuous uniform rehearsal in class-incremental vision benchmarks under strict hardware and compute accounting.

### 1.1 Hypothesis $H_1$ (Rehearsal Sample Efficiency)
> **Hypothesis $H_1$:** *At comparable final retention and catastrophic forgetting bounds to continuous Experience Replay (ER), an adaptive event-driven consolidation schedule requires significantly fewer replayed memory samples ($R_{\text{adaptive}} < R_{\text{ER}}$).*

- **Operationalization:** Number of exemplars replayed through forward/backward passes during training across the full 5-task sequence ($M=500$ reservoir buffer).
- **Criterion for Acceptance:** Final Class-IL accuracy $\ge \text{ER accuracy} - 2.0\text{ pp}$ and Paired $t$-test / Wilcoxon signed-rank on replay counts showing a reduction with $p < 0.05$.
- **Falsification Condition:** If sample reduction occurs only alongside a statistically significant degradation in retention (e.g., memory-only reciprocal collapse where accuracy drops $> 10\text{ pp}$), $H_1$ is falsified / rejected.

### 1.2 Hypothesis $H_2$ (Net Compute Efficiency under Exact Monitoring Accounting)
> **Hypothesis $H_2$:** *The rehearsal sample savings of adaptive consolidation translate into net compute savings ($GFLOPs_{\text{total}} < GFLOPs_{\text{ER}}$) after fully accounting for the computational overhead of monitoring probes and gradient-conflict checks ($FLOPs_{\text{monitoring}}$).*

- **Operationalization:** Exact gross floating-point operations ($GFLOPs_{\text{total}} = FLOPs_{\text{wake\_train}} + FLOPs_{\text{monitor}} + FLOPs_{\text{burst\_consolidate}}$).
- **A Priori Prediction & Negative Result Commitment:** **$H_2$ IS CURRENTLY PREDICTED TO FAIL for standard two-stage gating.** In prior empirical benchmarks, forward probe loss evaluations and autograd backward passes for gradient alignment consumed 4.3%–6.2% gross overhead, and burst optimization steps exceeded continuous ER's uniform cost. **Reporting this failure as a principled negative result is an explicit primary deliverable of this research.**
- **Criterion for Acceptance (Alternative Zero-Overhead Triggers):** Gross $GFLOPs_{\text{total}} < GFLOPs_{\text{ER}}$ at $p < 0.05$ without statistically significant loss in retention.
- **Falsification Condition:** If $GFLOPs_{\text{total}} \ge GFLOPs_{\text{ER}}$ (or if compute savings are offset by accuracy collapse), $H_2$ is definitively rejected.

### 1.3 Hypothesis $H_0$ (Null Hypothesis)
> **Null Hypothesis $H_0$:** *There is no difference in rehearsal efficiency, net compute, or final retention between continuous uniform rehearsal and adaptive event-driven consolidation schedules.*

---

## 2. Experimental Design & Independent Variables

### 2.1 Benchmark Platform & Task Protocol
- **Framework:** Mammoth (`github.com/aimagelab/mammoth`) used verbatim to guarantee direct parity with published continual learning literature.
- **Benchmark:** Split-CIFAR-10 (`seq-cifar10`), 5 disjoint class-incremental tasks (2 classes per task).
- **Network Backbone:** ResNet-18 (standard Mammoth implementation, 11.17M parameters).
- **Buffer Capacity:** Fixed reservoir buffer $M = 500$ samples across all rehearsal methods.
- **Task Budget:** 50 epochs per task (standard Mammoth protocol), batch size = 32, SGD optimizer with initial learning rate $\eta = 0.1$.

### 2.2 Methods Under Evaluation
1. `sequential`: Lower bound baseline (no memory buffer, raw catastrophic forgetting).
2. `er`: Continuous Experience Replay (uniform rehearsal at every batch, $M=500$).
3. `er_ace`: Continuous ER with Asymmetric Cross-Entropy loss masking.
4. `derpp`: Dark Experience Replay++ (logit distillation + cross-entropy on memory).
5. `gdumb`: Greedy Sampler and Dumb Learner baseline.
6. `mir`: Maximally Interfered Retrieval (or documented why omitted if unavailable in Mammoth).
7. `two_stage_pud` (Proposed): Parameter Update Dynamics trigger (reads wake gradient norms, 0 monitoring FLOPs).
8. `two_stage_cld` (Proposed): Cached Logit Drift micro-probe trigger (micro-batch logit drift).
9. `two_stage_joint`: Two-stage forward gate + final-layer gradient alignment check + joint rehearsal burst.
10. `two_stage_mem`: Two-stage trigger + memory-only rehearsal burst (negative-result arm testing Reciprocal Forgetting).
11. `periodic_matched_replay`: Fixed periodic burst matched to adaptive sample count (0 monitoring FLOPs).
12. `periodic_matched_flops`: Fixed periodic burst matched to adaptive gross compute (0 monitoring FLOPs).

---

## 3. Sampling Plan & Stopping Rule

- **Random Seeds:** Exactly 10 paired seeds: `[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]`.
- **Development / Test Partition Hygiene:**
  - **Development Seeds (`42–46`):** Used for threshold selection, trigger hyperparameter tuning, and sanity checks.
  - **Test Seeds (`47–51`):** Strictly held-out. Evaluated ONLY after hyperparameters and architectures are frozen in `artifacts/phase_08_frozen_config.json`.
- **Stopping Rule:** Exactly 10 runs per method across identical paired data streams. No optional stopping, no post-hoc seed discarding, and no early termination based on intermediate significance.

---

## 4. Primary Metrics & Statistical Analysis Plan

### 4.1 Metric Definitions
1. **Final Average Accuracy ($A_T$):**
   $$A_T = \frac{1}{T} \sum_{j=1}^T R_{T, j}$$
   where $R_{T, j}$ denotes the test accuracy on task $j$ after completing task $T=5$.
2. **Average Catastrophic Forgetting ($F_T$):**
   $$F_T = \frac{1}{T-1} \sum_{j=1}^{T-1} \max_{l \in \{1, \dots, T-1\}} (R_{l, j} - R_{T, j})$$
3. **Replay Example Count ($N_{\text{replay}}$):**
   Total cumulative instances sampled from the replay buffer and passed through backward propagation.
4. **Gross Compute ($GFLOPs_{\text{total}}$):**
   Cumulative FLOPs across wake training, monitoring checks, and sleep consolidation bursts.

### 4.2 Statistical Significance Testing Suite
- **Parametric:** Paired Student's $t$-test (two-sided, $df = 9$).
- **Non-Parametric:** Wilcoxon signed-rank test (two-sided). With $N=10$ paired seeds, the theoretical minimum achievable $p$-value is $p = 2^{-10+1} = 0.00195$, overcoming the $N=5$ floor limitation ($p = 0.0625$).
- **Effect Size:** Cohen's $d_z = \frac{\bar{D}}{s_D}$ with 95% bootstrap confidence intervals ($B = 2,000$ resamples).
- **Multiplicity Control:** Holm-Bonferroni step-down Family-Wise Error Rate (FWER) control at global $\alpha = 0.05$ across all hypothesis comparisons against baseline ER and DER++.

---

## 5. OSF Paste Checklist for User

When registering this study on OSF (Open Science Framework, `osf.io`):
- [ ] Log in to `https://osf.io` and click **Add New Registration**.
- [ ] Select template: **OSF Preregistration (Standard)**.
- [ ] In **Title**, paste: `Empirical Bounds and Compute-Accounting of Forgetting-Triggered Consolidation in Continual Learning`.
- [ ] In **Description / Abstract**, paste the Section 1 summary from this file.
- [ ] In **Hypotheses**, paste Sections 1.1, 1.2, and 1.3 verbatim.
- [ ] In **Design Plan**, select: `Experiment - A researcher randomly assigns treatments to study subjects or units`.
- [ ] In **Sampling Plan**, state: `10 paired random seeds (42–51); 42–46 dev, 47–51 test-only; no optional stopping`.
- [ ] In **Analysis Plan**, paste Section 4 verbatim.
- [ ] Set Privacy: **Make registration public immediately** (or select 6-month embargo if institutional policy requires).
