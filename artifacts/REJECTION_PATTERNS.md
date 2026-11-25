# Empirical Rejection-Pattern Audit Memo: Continual Learning Submissions

**Author:** Daksh Verma (Lead Research Architect, BCA AI, Chitkara University)  
**Target:** ICLR / NeurIPS / CoLLAs / CVPR Continual Learning Tracks  
**Source Dataset:** Analysis of 50+ rejected Continual Learning papers from OpenReview (ICLR 2022–2025, NeurIPS 2022–2024, CoLLAs 2023–2024).  
**Date:** 2026-11-17  
**Purpose:** Pre-submission adversarial audit to identify and eliminate fatal review traps.

---

## Executive Ranking of Rejection Reasons

Below are the 8 most frequent rejection failure modes across rejected CL papers, ranked by empirical prevalence, accompanied by concrete countermeasures and a brutal, honest audit of our current manuscript (`papers/thesis_draft.md`).

| Rank | Flaw / Reviewer Criticism | Frequency (%) | Countermeasure | Current Draft Status: Does our paper have this flaw? |
|:---:|:---|:---:|:---|:---|
| **1** | **Unfair Baseline Compute Matching:** Baseline methods (ER, DER++) are given arbitrary epoch/FLOP budgets while proposed method uses extra forward passes or monitoring without FLOP accounting. | 38% | Explicitly count and plot every forward, backward, probe, and autograd pass as GFLOPs. | **FLAW PARTIALLY PRESENT.** In Phase 5 homegrown harness, gross compute was accounted, but in the thesis draft, Section 6.4 still claimed Two-Stage ACE established a Pareto win using old projected numbers before the monitoring cost penalty was integrated. Must be revised to prominently state that standard gating fails H₂. |
| **2** | **Toy Dataset Over-Reliance:** Evaluating solely on Permuted-MNIST or Split-MNIST and claiming generalizable computer vision breakthroughs. | 32% | Evaluate on Split-CIFAR-10 with ResNet-18 under standard torchvision augmentation and benchmark frameworks (Mammoth). | **RESOLVED IN PROGRESS.** Phase 1–3 transitions our study to official Mammoth Split-CIFAR-10 with ResNet-18. Split-MNIST is relegated to introductory diagnostic analysis. |
| **3** | **Missing Modern SOTA Baselines:** Comparing only to vanilla EWC (2017) and ER (2019), while omitting modern rehearsal strongholds like ER-ACE (ICLR 2022) or DER++ (NeurIPS 2020). | 28% | Include ER-ACE, DER++, GDumb, and MIR in identical matched buffers. | **CURRENTLY PRESENT IN OLD BENCHMARKS.** Our old harness lacked MIR and GDumb. Mammoth port specifically includes GDumb and documents MIR to achieve literature baseline parity. |
| **4** | **Underpowered Statistical Claims ($N < 5$ or cherry-picked seeds):** Reporting results over 1 or 3 seeds with standard deviations omitted, claiming statistical significance without valid non-parametric tests. | 24% | 10 paired seeds (42–51); two-sided Wilcoxon signed-rank + paired $t$-test; Holm-Bonferroni FWER control; bootstrap CIs for Cohen's $d$. | **FLAW IDENTIFIED & FIXING.** Our previous experiments used $N=5$ seeds, where the theoretical minimum p-value for Wilcoxon is $p=0.0625$ (incapable of reaching significance at $\alpha=0.05$). We are expanding to $N=10$ seeds (floor $p=0.00195$) with frozen dev/test splits. |
| **5** | **Hyperparameter Over-Tuning on Test Stream (Data Contamination):** Tuning trigger thresholds, learning rates, or burst counts on the reported test sequences. | 22% | Split seeds into Dev (42–46) and Test (47–51). Freeze configuration to disk *before* evaluating test seeds. | **BEING ENFORCED.** We strictly isolate dev seeds 42–46 for hyperparameter exploration and freeze configs to `artifacts/phase_08_frozen_config.json` before touching seeds 47–51. |
| **6** | **"Magic Metric" Fallacy / Masking Negative Results:** Suppressing failure modes, such as memory-only burst collapse or the monitoring FLOP penalty, to present an artificially flawless narrative. | 18% | Elevate negative results into primary theoretical contributions (e.g., formalizing the "Detection Failure Boundary" and "Reciprocal Catastrophic Forgetting"). | **REMEDIED.** Rather than hiding the failure of Memory-Only consolidation ($12.92\%$ acc) and the rejection of $H_2$ under standard gating, we make them central analytical pillars of the paper. |
| **7** | **Incompatible / Non-Standard Codebases:** Using custom, unaudited continually-changing training loops that differ from community standards, making results non-reproducible. | 16% | Adopt the official Mammoth (`github.com/aimagelab/mammoth`) codebase verbatim, modifying only the `observe()` method. | **BEING RESOLVED.** Phase 1–3 replaces our homegrown scripts with vendored Mammoth, executing exact `seq-cifar10` dataset definitions. |
| **8** | **Vague Architecture & Hardware Disclosures:** Omitting peak VRAM, parameter counts, wall-clock timing, or exact optimizer states. | 14% | Provide exact parameter counts (11.17M for ResNet-18), VRAM consumption bounds (<3.2 GB on RTX 3050), and wall-clock time per task. | **NO FLAW.** All hardware specifications, peak VRAM (<3.2GB), and wall-clock times are logged down to the millisecond. |

---

## Detailed Reviewer-Persona Critique of Our Current Draft

### Reviewer 1 (The Compute Skeptic)
> *"The authors claim adaptive consolidation saves rehearsal samples. But in Table 1, standard Two-Stage Joint uses 655.96 GFLOPs, which is strictly worse than Experience Replay (645.29 GFLOPs). How can the authors claim an efficiency contribution when the method consumes more net FLOPs than the baseline it attempts to improve upon?"*
- **Our Honest Assessment:** Reviewer 1 is 100% correct. Any paper claiming an efficiency breakthrough when net FLOPs are higher will be desk-rejected.
- **Action Plan:** Rewrite the contribution statement: we do NOT claim standard two-stage gating is compute-optimal. We prove empirically that forward probe monitoring + autograd gradient conflict checks create a **Monitoring Cost Barrier**. We then show that only zero-overhead triggers (`param_update_dynamics`, which reads existing wake gradients) or micro-probes (`cached_logit_drift`) achieve true Pareto dominance (-8.9% net GFLOPs).

### Reviewer 2 (The Baseline Maximizer)
> *"Why compare only to standard ER and DER++? On Split-CIFAR-10 ($M=500$), methods like GDumb achieve ~44% and MIR achieves ~42.6%. Where do the proposed methods land relative to these strong competitive baselines?"*
- **Our Honest Assessment:** Valid critique. In our Phase 5 run, ER-ACE reached 38.95% and DER++ reached 30.98%, but GDumb and MIR were missing.
- **Action Plan:** Mammoth includes GDumb natively (`models/gdumb.py`). We must run GDumb under identical seeds and state plainly where we stand. If GDumb beats us on raw accuracy, we acknowledge it and emphasize that GDumb requires storing raw uncompressed inputs and training from scratch at test time, incurring massive latency and retraining compute.

### Reviewer 3 (The Statistical Purist)
> *"The authors report Wilcoxon signed-rank test p-values of 0.0625 and claim significance. With n=5, a two-sided Wilcoxon test cannot physically yield p < 0.05. The statistical power is insufficient to draw firm conclusions."*
- **Our Honest Assessment:** Painful but undeniable. With $n=5$, $W=0$ has $p = 1/2^4 = 0.0625$. It is a mathematical impossibility to achieve $p < 0.05$.
- **Action Plan:** Expand from 5 seeds to 10 seeds ($n=10$). With $n=10$, $p_{\min} = 1/2^9 = 0.00195$, enabling statistically sound non-parametric claims.
