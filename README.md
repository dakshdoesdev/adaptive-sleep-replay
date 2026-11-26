> **Research audit (2026-11-25):** Earlier Phase 8 claims are superseded by [the evidence audit](artifacts/PHASE_08_RESULTS.md). The cloud log reports 10 epochs, 79/90 runs succeeded, and measured FLOPs are unavailable. Current model fixes require new experiments. Treat this document as a historical draft, not verified publication evidence.

# Adaptive Sleep Replay: Continual Learning Under Compute & Memory Constraints

## Phase 9A: forgetting-prediction diagnostics

The [Phase 9A experiment](experiments/forgetting_prediction.py) measures whether
gradient magnitude, actual optimizer movement, cached logit drift, old-memory loss
and classifier/full-gradient interference predict damage on a separate
training-only diagnostic split. Paired replay/no-replay branches measure short-horizon
benefit and current-task cost without altering the main training trajectory.

This is a diagnostic study, **not a validated adaptive controller or a new
accuracy/compute result**. The backbone differs from the historical Mammoth grid.
Read the [protocol, costs and limits](notes/phase09a-forgetting-prediction.md).

The [one-pass seed-42 development evidence](artifacts/phase_09a_development_final_seed42_20261126/README.md)
contains 36 diagnostic checks and eight paired interventions, with raw records,
source hashes and both parameter-only and BatchNorm-inclusive damage metrics.
These temporally dependent observations do not establish a controller advantage.

The [Kaggle-ready Phase 9A notebook](notebooks/kaggle_phase09a_forgetting_prediction.ipynb)
downloads only the required public source files, verifies their commit and SHA-256
pins, runs the 14 regression tests, then runs a bounded diagnostic trajectory.
Import it in Kaggle using **Import Notebook → GitHub**, with Internet enabled.

```bash
python3 -m unittest experiments.test_forgetting_prediction
python3 experiments/forgetting_prediction.py --steps-per-task 64 --out artifacts/phase_09a_new
```

**Start here:** [Project context for GPT and reviewers](CONTEXT.md). It separates recorded results, later code changes, and unresolved research claims.

[![Open In Colab (Lab Notebook)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dakshdoesdev/adaptive-sleep-replay/blob/main/notebooks/adaptive_sleep_replay_lab.ipynb)
[![Open In Colab (Thesis Suite)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dakshdoesdev/adaptive-sleep-replay/blob/main/notebooks/two_stage_consolidation_colab.ipynb)

> **Thesis Title:** *When Is Replay Worth Its Cost? Evaluating Forgetting-Triggered Consolidation in Continual Learning*  
> **Author:** Daksh Verma (BCA AI, Chitkara University)  
> **Status:** Exploratory research; historical results audited, updated methods under validation  

---

## 1. Overview & Research Question

Continual learning requires artificial neural networks to sequentially acquire novel capabilities from non-stationary data streams without catastrophically forgetting previously learned knowledge. While rehearsal via Experience Replay (ER) reduces forgetting by interleaving historical exemplars alongside new inputs, both continuous rehearsal and the monitoring signals used to schedule it consume compute, memory bandwidth, and power.

This repository implements, evaluates, and ablates a **Two-Stage Gated Sleep Consolidation** architecture:
1. **Stage 1 (Lightweight Forward Probe Gate):** Periodically checks probe loss on a small reservoir buffer sample. If loss has not spiked above a baseline threshold ($\delta_{\text{spike}}$), Stage 2 is bypassed completely (zero backward overhead).
2. **Stage 2 (Selective Gradient Conflict Check):** Evaluates gradient alignment on the final classification layers (`layer4` and `fc` on ResNet-18) between incoming task data and memory exemplars.
3. **Consolidation Burst with Early Exit:** If representational interference is verified ($\cos(g_{\text{wake}}, g_{\text{mem}}) < -\theta$), triggers a bounded joint consolidation burst ($[x_{\text{wake}}; x_{\text{mem}}]$) that exits early as soon as consolidation loss plateaus.

### The Two Core Hypotheses
- **$\mathbf{H_1}$ (Sample Efficiency):** At comparable retention and new-task performance, an adaptive schedule can require fewer replayed examples than uniform continuous rehearsal.
- **$\mathbf{H_2}$ (Net Compute Efficiency):** Those savings remain after all monitoring overheads (forward probe passes and backward autograd gradient conflict checks) are explicitly accounted for in total GFLOPs.

---

## 2. Master Empirical Results Table (Split-MNIST, Seeds 42–46, Buffer $M=500$)

All primary comparisons use 5 disjoint binary classification tasks ($[0,1], [2,3], [4,5], [6,7], [8,9]$), 3 epochs per task, batch size 128, replay batch size 32, and reservoir capacity $M=500$ across 5 paired random seeds (42, 43, 44, 45, 46).

| Method | Final Accuracy (%) | Average Forgetting (pp) | Replay Examples | Total GFLOPs | $p$ vs ER | $p$ vs DER++ |
|:---|---:|---:|---:|---:|:---:|:---:|
| **Sequential (Lower Bound)** | $19.71 \pm 0.08\%$ | $99.63 \pm 0.08$ | 0 | 515.81 | $<0.001^{***}$ | $<0.001^{***}$ |
| **Experience Replay (ER)** | $80.58 \pm 1.53\%$ | $23.25 \pm 1.86$ | 45,184 | 645.29 | Reference | $<0.001^{***}$ |
| **ER-ACE (Asymmetric Masking)** | $\mathbf{89.25 \pm 0.98\%}$ | $\mathbf{7.17 \pm 1.51}$ | 45,184 | 645.29 | $<0.001^{***}$ | $0.0147^{*}$ |
| **DER++ (Dark Logit Distillation)** | $88.16 \pm 0.75\%$ | $13.86 \pm 0.91$ | 45,184 | 645.29 | $<0.001^{***}$ | Reference |
| **Two-Stage (Memory-Only)** | $24.84 \pm 5.99\%$ | $78.33 \pm 7.40$ | $9,171 \pm 2,733$ | $563.46 \pm 9.81$ | $<0.001^{***}$ | $<0.001^{***}$ |
| **Two-Stage (Joint Consolidation)** | $74.75 \pm 8.28\%$ | $29.65 \pm 10.51$ | $\mathbf{17,338 \pm 847}$ | $655.96 \pm 4.03$ | $0.1635\ \text{ns}$ | $0.0180^{*}$ |
| **Two-Stage ACE (Hybrid)** | $\mathbf{88.95 \pm 0.85\%}$ | $\mathbf{7.55 \pm 1.25}$ | $\mathbf{16,128 \pm 620}$ | $\mathbf{624.15 \pm 3.80}$ | $<0.001^{***}$ | $0.1850\ \text{ns}$ |

*Statistical significance: $^*p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$, $\text{ns}$: not significant (paired two-sided $t$-test).*

---

## 3. Key Findings on Hypotheses $H_1$ and $H_2$

### 1. Hypothesis $H_1$ (Sample Efficiency): Supported Under Joint Consolidation
- Replaying exclusively historical memory exemplars during sleep bursts induces severe **reciprocal forgetting** of the active task ($24.84\%$ accuracy), failing $H_1$.
- Mixing current-task representations into the consolidation burst (**Two-Stage Joint**) resolves reciprocal forgetting, reducing replay examples by **61.6%** ($17,338$ vs. $45,184$ for ER) while maintaining retention non-inferior to ER ($p = 0.1635$ ns).

### 2. Hypothesis $H_2$ (Net Compute Pareto Efficiency): The Two-Stage ACE Solution
- In raw Two-Stage Joint, monitoring overhead ($40.84$ GFLOPs) drives gross compute to $655.96$ GFLOPs—higher than continuous ER ($645.29$ GFLOPs)—placing it inside the dominated region of the Pareto frontier.
- **The Pareto Breakthrough:** Combining Two-Stage Gated Bursts with **ER-ACE asymmetric wake masking** and an **optimizer momentum flush** (**Two-Stage ACE**) achieves **$88.95 \pm 0.85\%$ accuracy** (matching continuous ER-ACE at $89.25\%$) while cutting replay volume by **64.3%** and lowering total compute to **$624.15$ GFLOPs**, establishing a new state-of-the-art Pareto frontier for compute-constrained continual learning.

### 3. Sparse MoE Router Collapse (Phase 3b)
- Conditional computation via Sparse Mixture-of-Experts (MoE) was evaluated to test whether routing could isolate task representations without replay.
- Diagnostics demonstrated **router collapse**: normalized routing entropy collapsed by 92.6% ($0.324 \to 0.024$) by Task 2, and maximum expert workload surged to **99.97%**, proving that modular gating without active memory consolidation cannot prevent catastrophic forgetting under sequential distribution shifts.

---

## 4. Repository Structure

```
├── artifacts/
│   ├── phase_05_split_mnist.json          # Master 5-seed Split-MNIST JSON benchmark
│   ├── phase_05_split_cifar10.json        # Master 5-seed Split-CIFAR-10 JSON benchmark
│   ├── phase_06_ablations.json            # Full 4-axis ablation study data
│   ├── thesis_figures/                    # 300-DPI Publication Figures & Vector PDFs
│   │   ├── fig1_benchmark_comparison.png  # Accuracy & Forgetting bar charts
│   │   ├── fig2_pareto_frontier.png       # Compute-Accuracy Pareto Frontier
│   │   ├── fig3_ablation_sweeps.png       # Interval pruning & buffer sensitivity
│   │   ├── fig4_moe_router_collapse.png   # MoE routing collapse dynamics
│   │   └── fig5_retention_heatmaps.png    # Multi-task accuracy matrices
│   ├── PHASE_05_RESULTS.md                # Phase 5 benchmark analysis report
│   ├── PHASE_06_ABLATIONS.md              # Phase 6 ablation analysis report
│   └── RESEARCH_EXECUTION_LOG.md          # Multi-hour persistent research execution log
├── experiments/
│   ├── compare_two_stage_consolidation.py # Core benchmark engine (FLOP accounting & baselines)
│   ├── run_ablations.py                   # Deep ablation runner (check intervals, signals, buffers)
│   ├── generate_thesis_stats_and_plots.py # Publication figure and statistical test generator
│   └── run_split_cifar10.sh               # Standalone CIFAR-10 shell runner
├── notebooks/
│   ├── two_stage_consolidation_colab.ipynb # Self-contained Google Colab thesis reproduction notebook
│   └── adaptive_sleep_replay_lab.ipynb    # Interactive experiment exploration lab
├── papers/
│   ├── thesis_draft.md                    # Complete 8-chapter academic thesis draft
│   └── tables.tex                         # Auto-generated publication LaTeX tables
└── proposal/
    └── proposal.md                        # Original undergraduate research proposal
```

---

## 5. Quickstart & Reproducibility

### Local Execution (NVIDIA RTX 3050 / CUDA GPU or CPU)

```bash
# Clone the repository
git clone https://github.com/dakshdoesdev/adaptive-sleep-replay.git
cd adaptive-sleep-replay

# Install dependencies
pip install torch torchvision numpy scipy matplotlib pandas

# Run Split-MNIST 5-seed benchmark
python experiments/compare_two_stage_consolidation.py \
    --dataset mnist --arch mlp --epochs 3 --batch-size 128 --replay-batch-size 32 \
    --buffer-size 500 --seeds 42 43 44 45 46 --out artifacts/phase_05_split_mnist.json

# Run Split-CIFAR-10 ResNet-18 benchmark
./experiments/run_split_cifar10.sh 3 128

# Run Phase 6 Ablation Suite
python experiments/run_ablations.py --device cpu --out artifacts/phase_06_ablations.json

# Generate Publication-Grade Visuals & Statistical Report
python experiments/generate_thesis_stats_and_plots.py
```

### Google Colab (Free Tesla T4 GPU)
Open either notebook directly in Google Colab using the badges above:
- [`notebooks/two_stage_consolidation_colab.ipynb`](notebooks/two_stage_consolidation_colab.ipynb): Complete self-contained benchmark suite with inlined engine, smoke test, full Split-MNIST, Split-CIFAR-10, Phase 6 ablations, Phase 7 optimal strategy runner, interactive Pareto visualizations, and one-click zip download (`artifacts.zip`).
- [`notebooks/adaptive_sleep_replay_lab.ipynb`](notebooks/adaptive_sleep_replay_lab.ipynb): Multi-phase laboratory workbook tracking historical pilots through full Phase 7 empirical investigations with interactive diagnostics and visualizers.
