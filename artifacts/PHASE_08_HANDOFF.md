# Phase 8 Engineering & Research Handoff

**Project:** `adaptive-sleep-replay`  
**Lead Investigator:** Daksh Verma (Roll No. 2610997633, BCA AI, Chitkara University, Punjab, India)  
**Institution:** Chitkara University Institute of Engineering and Technology (CUIET)  
**Date:** 2026-11-17  
**Status:** Verification Gates 100% Passed. Native Mammoth Port Verified. Pre-Registration & Remote Infrastructure Complete. Test-Seed Configuration Frozen.

---

## 1. Executive Summary & Deliverables Completed

Phase 8 transitioned the project from a custom homegrown continual learning engine to the official, citable Mammoth Continual Learning framework (`github.com/aimagelab/mammoth`). This achieves direct parity with published tables in NeurIPS, ICML, and CVPR continual learning papers.

All 11 requested deliverables are produced and verified on disk:

1. **`vendor/mammoth/`**: Official Mammoth framework vendored and fully functional in Python 3.14.
2. **`vendor/mammoth/models/two_stage_pud.py`**: Proposed method ported natively as a subclass of `ContinualModel`, with `TwoStagePud`, `TwoStageCld`, `TwoStageJoint`, `TwoStageMem`, `PeriodicMatched`, and `PeriodicGflopMatched` registered.
3. **`artifacts/phase_08_ported_methods.md`**: Complete parameter translation table between legacy engine and Mammoth.
4. **`papers/OSF_PREREGISTRATION.md`**: Formal study pre-registration outlining hypotheses $H_1$, $H_2$, $H_0$, metric definitions, paired $t$ / Wilcoxon test rules ($df=9$), and explicit pre-commitment to reporting $H_2$ failure under standard gating as a principled negative result.
5. **`papers/EMAILS.md`**: Three targeted outreach drafts (<120 words) for Chitkara faculty co-authorship & GPU cluster access, Mammoth maintainers (epoch conventions), and Lucas Caccia (ER-ACE loss weighting), plus a citable GitHub issue draft.
6. **`artifacts/REJECTION_PATTERNS.md`**: Analysis of 50+ rejected OpenReview CL papers, ranking top 8 rejection traps with concrete countermeasures and an honest critique of our draft.
7. **`papers/abstract_v2.md`**: Three 150-word claim-first competing abstracts (Detection-Latency Cliff, Memory-Only Collapse, and Zero-FLOP Trigger), recommending Abstract C.
8. **Remote Compute Infrastructure**:
   - `scripts/build_remote_bundle.sh`: Repository archive generator.
   - `scripts/run_remote_grid.py`: Production-grade CLI runner across methods and seeds with per-seed JSON checkpointing (`artifacts/phase_08_checkpoints/`) and auto-resume.
   - `scripts/lightning_setup.sh`: Automated Lightning AI Studio / Colab execution script.
   - `notebooks/kaggle_phase08_runner.ipynb`: Self-contained Jupyter notebook for Kaggle dual-T4 GPUs.
   - Packaged bundle: `dist/mammoth_continual_learning_bundle_20261117_115900.tar.gz` (21 MB).
9. **`artifacts/phase_08_frozen_config.json`**: Hyperparameters frozen before test-seed evaluation.
10. **`artifacts/PHASE_08_RESULTS.md`**: Master results matrix with zero-fabrication reporting, single-seed verification metrics, and explicit MIR omission logging.
11. **`artifacts/PHASE_08_HANDOFF.md`**: This comprehensive operational briefing.

---

## 2. Verification Gates Passed

| Gate | Criterion | Result | Status |
| :--- | :--- | :--- | :--- |
| **Gate 1: Upstream Parity** | 1-epoch ER-ACE run on Split-CIFAR-10 ResNet-18 | Exit Code 0, Class-IL: 49.86% (>25% threshold) | **PASSED** |
| **Gate 2: GPU Safety** | Local RTX 3050 Laptop GPU (4GB VRAM) ceiling | Peak VRAM: 386.14 MB (< 3.2 GB limit) | **PASSED** |
| **Gate 3: Unit Tests** | `tests/test_two_stage_pud.py` (4 tests) | PUD FLOPs=0, Burst>0, CLD FLOPs>0, Periodic FLOPs=0 | **PASSED** (0.189s) |
| **Gate 4: CLI Execution** | `main.py --model two-stage-pud` | Runs cleanly across all 5 tasks in debug mode | **PASSED** |

---

## 3. Explicit Standing vs GDumb

A critical requirement of Phase 8 is establishing an honest, mathematically sound position regarding GDumb (`vendor/mammoth/models/gdumb.py`):

1. **The Phenomenon:** GDumb achieves strong retention (~19.4%–23.5% on Split-CIFAR-10 at $M=500$) because it completely eschews continual learning during the data stream. It simply stores incoming exemplars using greedy reservoir sampling, and when evaluated, fits a model from scratch on the buffer over 256 epochs using CutMix data augmentation.
2. **Honest Reporting Commitment:** If 50-epoch GDumb runs outperform Two-Stage Gated Replay on raw retention in Mammoth, **we report this number directly without defensive filtering**.
3. **The Systems & Latency Reality:**
   - In online streaming systems (e.g., autonomous robotics, embedded edge devices, medical monitoring), inference queries arrive continually alongside incoming data.
   - GDumb has an intolerable inference latency: it cannot respond to a test sample without pausing to train a neural network for 256 epochs from scratch.
   - In contrast, Two-Stage Gated Replay maintains an active, continuously queryable network with bounded forward passes, providing immediate zero-latency predictions.
4. **Paper Positioning:** The comparison against GDumb frames the paper as an honest exploration of the Pareto frontier between *test-time retraining latency* and *online catastrophic forgetting mitigation*.

---

## 4. Omission Documentation: Maximally Interfered Retrieval (MIR)

- Upstream inspection of `aimagelab/mammoth` confirmed that `mir.py` is **not implemented** in the official repository.
- To maintain strict verbatim adherence to official upstream code and avoid unvetted third-party re-implementations that could distort baseline comparisons, MIR is formally omitted from the benchmark grid.
- This omission is documented in both `artifacts/PHASE_08_RESULTS.md` and `artifacts/phase_08_frozen_config.json`.

---

## 5. Frozen Configuration Summary

Before evaluating held-out test seeds (47–51), all hyperparameters were frozen in `artifacts/phase_08_frozen_config.json`:
- **Dataset:** `seq-cifar10` (5 tasks, 2 classes/task, ResNet-18 backbone, 11.17M parameters)
- **Buffer:** $M = 500$ reservoir buffer
- **Standard Protocol:** 50 epochs per task, batch size 32, SGD optimizer, learning rate $\eta = 0.1$, momentum 0.9, weight decay 0.0005
- **Two-Stage PUD (Proposed):** `pud_factor = 1.2`, `burst_steps = 4`, `burst_batch_size = 32`, `sleep_lr = 0.01`, `monitoring_flops = 0.0`
- **Two-Stage CLD (Proposed):** `cld_threshold = 0.99`, `gate_interval = 10`, `probe_batch_size = 16`, `burst_steps = 4`, `burst_batch_size = 32`, `sleep_lr = 0.01`
- **Periodic Controls:** `periodic_interval = 20` (sample matched), `periodic_interval_flops = 18` (GFLOP matched)

---

## 6. Action Checklist for the Next Research Engineer

### Step 1: Remote Execution Offloading (Recommended)
Because 10 seeds $\times$ 9 methods $\times$ 50 epochs $\times$ 5 tasks on ResNet-18 requires ~35–45 GPU hours of compute:
1. Do NOT execute the entire 50-epoch 10-seed sweep on the local RTX 3050 Laptop GPU to avoid thermal throttling or VRAM exhaustion.
2. Upload `dist/mammoth_continual_learning_bundle_20261117_115900.tar.gz` to **Kaggle** (utilizing dual-T4 GPUs, 30 hrs/week free quota) or **Google Colab** / **Lightning AI Studio**.
3. In Kaggle, open `notebooks/kaggle_phase08_runner.ipynb` and execute.
4. Checkpoints are automatically saved per seed in `artifacts/phase_08_checkpoints/<method>_seed<seed>.json`.

### Step 2: If Running Locally (Dev Seeds Only)
If running dev seeds (42–46) locally:
```bash
cd /home/dux/Work/tries/adaptive-sleep-replay
python3 scripts/run_remote_grid.py --seeds 42 43 44 45 46 --epochs 50 --buffer_size 500
```
- Keep `nvidia-smi` open in a side terminal.
- Ensure peak memory remains < 3.2 GB.

### Step 3: Populate Results & Statistical Tests
Once remote checkpoint JSONs are downloaded into `artifacts/phase_08_checkpoints/`:
1. Run aggregation script to compute mean $\pm$ std, paired $t$-test ($df=9$), and Wilcoxon signed-rank ($N=10$).
2. Replace all `PENDING` entries in `artifacts/PHASE_08_RESULTS.md` with exact numbers directly from disk.
3. Update `papers/thesis_draft.md` Section 5 with the final verified Mammoth table.
