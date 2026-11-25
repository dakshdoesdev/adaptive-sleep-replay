# Phase 8 Method Port & Parameter Mapping Documentation

**Project:** Evaluating Forgetting-Triggered Consolidation in Continual Learning  
**Author:** Daksh Verma (BCA AI, Chitkara University)  
**Framework:** Official Mammoth (`aimagelab/mammoth`) Continual Learning Engine  
**Target:** ResNet-18 on Split-CIFAR-10 (`seq-cifar10`)  
**Date:** 2026-11-17  

---

## 1. Architectural & Interface Mapping

In our previous homegrown benchmark engine (`experiments/run_phase05_benchmark.py` and `experiments/run_phase07_optimal_triggers.py`), custom classes were instantiated manually inside a standalone training harness.

To achieve exact parity with published benchmarks (Buzzega et al., Caccia et al.), we ported all adaptive consolidation methods directly into Mammoth's standardized architecture under `vendor/mammoth/models/two_stage_pud.py`.

### 1.1 Class Hierarchy & Lifecycle Methods

| Component / Hook | Homegrown Engine (`experiments/`) | Mammoth Framework (`vendor/mammoth/`) | Audit Notes |
|---|---|---|---|
| **Base Class** | Custom `nn.Module` wrapper | `models.utils.continual_model.ContinualModel` | Inherits standard buffer, optimizer, and loss bindings. |
| **Model Registration** | Hardcoded `if args.method == ...` | `NAME = 'two_stage_pud'` / dynamic import | Registered in Mammoth via `c.NAME`. |
| **CLI Arguments** | Custom `argparse.ArgumentParser` | Static method `get_parser(parser)` | Injects method-specific flags into Mammoth CLI. |
| **Batch Training Step** | `model.train_step(x, y)` | `observe(inputs, labels, not_aug_inputs, epoch)` | Returns scalar loss for logging. |
| **Task Lifecycle** | Custom `on_task_start()`, `on_task_end()` | `begin_task(dataset)`, `end_task(dataset)` | Standard Mammoth task boundary hooks. |
| **Memory Buffer** | Custom `ReservoirBuffer` class | `utils.buffer.Buffer` | Standard reservoir sampling buffer. |

---

## 2. Hyperparameter Translation Table

| Parameter Description | Old Engine Name (`experiments/`) | Mammoth Port Argument (`--flag`) | Default Value | Functional Role |
|:---|:---|:---|:---:|:---|
| **Trigger Mechanism** | `args.trigger_signal` | `--trigger_type` | `pud` | Selects trigger logic: `pud`, `cld`, `two_stage`, `mem_only`, `periodic_replay`, `periodic_flops`. |
| **Check Interval** | `gate_interval` | `--gate_interval` | `10` | Steps between trigger checks (Axis 1: 10, 25, 50, 100). |
| **Probe Batch Size** | `probe_batch_size` | `--probe_batch_size` | `32` | Number of buffer samples used in Stage 1 forward probe. |
| **Consolidation Burst Steps** | `burst_steps` | `--burst_steps` | `12` | Optimization steps performed during sleep consolidation burst. |
| **Burst Batch Size** | `burst_batch_size` | `--burst_batch_size` | `32` | Memory samples per sleep consolidation step. |
| **Loss Spike Threshold ($\tau_{\text{loss}}$)** | `loss_threshold` | `--loss_threshold` | `1.25` | Relative loss increase over baseline ($L_{\text{probe}} > 1.25 \bar{L}$). |
| **Gradient Alignment Threshold ($\tau_{\text{cos}}$)** | `grad_cos_threshold` | `--grad_cos_threshold` | `-0.1` | Cosine similarity below which gradient conflict is flagged. |
| **PUD Gradient Norm Threshold ($k_{\text{pud}}$)** | `pud_threshold_factor` | `--pud_factor` | `1.5` | Wake gradient norm trigger: $||g_{\text{wake}}||_2 > 1.5 \cdot \text{EMA}(||g||_2)$. |
| **CLD Cosine Drift Threshold ($\tau_{\text{drift}}$)** | `cld_drift_threshold` | `--cld_threshold` | `0.85` | Logit cosine drift threshold: $\cos(z_{\text{probe}}, z_{\text{admission}}) < 0.85$. |
| **Consolidation Learning Rate** | `sleep_lr` | `--sleep_lr` | `0.01` | Learning rate for optimizer during sleep rehearsal bursts. |

---

## 3. Trigger Mechanism Implementations

### (a) `param_update_dynamics` (PUD — Zero Extra FLOPs)
- **Concept:** Reads the gradient norm $||g_{\text{wake}}||_2$ from the standard task backward pass (`loss.backward()`) before `opt.step()`.
- **Monitoring FLOPs:** **EXACTLY 0.00 GFLOPs.** No extra forward passes, no micro-batches, no backward passes.
- **Trigger Condition:**
  $$\|g_{\text{wake}}\|_2 > k_{\text{pud}} \cdot \text{EMA}(\|g_{\text{wake}}\|_2)$$

### (b) `cached_logit_drift` (CLD — Micro-Probe)
- **Concept:** Samples a micro-batch ($B=16$) from the reservoir buffer and computes forward pass logits $z_{\text{probe}}$. Compares against admission-time logits $z_{\text{admission}}$ stored in the buffer.
- **Monitoring FLOPs:** Minimal forward-only pass ($1.71$ GFLOPs per task sequence).
- **Trigger Condition:**
  $$\frac{1}{B} \sum_{i=1}^B \frac{z_{\text{probe}}^{(i)} \cdot z_{\text{admission}}^{(i)}}{\|z_{\text{probe}}^{(i)}\|_2 \|z_{\text{admission}}^{(i)}\|_2} < \tau_{\text{drift}}$$

### (c) `two_stage_joint` (Classical Two-Stage Gating)
- **Concept:** Stage 1 forward probe loss spike ($L_{\text{probe}} > \tau_{\text{loss}} \bar{L}$) followed by Stage 2 final-layer (`layer4` + `linear`) gradient cosine conflict check ($\cos(\nabla L_{\text{curr}}, \nabla L_{\text{mem}}) < \tau_{\text{cos}}$).
- **Monitoring FLOPs:** High overhead ($40.84$ GFLOPs). Triggers joint burst combining current batch + buffer.

### (d) `two_stage_mem` (Negative-Result Arm: Reciprocal Forgetting)
- **Concept:** Identical trigger to (c), but rehearsal burst trains *exclusively* on memory samples without current-task data.
- **Purpose:** Rigorously proves and benchmarks Catastrophic Reciprocal Forgetting.
