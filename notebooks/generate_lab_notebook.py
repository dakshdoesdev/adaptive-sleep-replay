#!/usr/bin/env python3
"""generate_lab_notebook.py — Programmatic Generator for adaptive_sleep_replay_lab.ipynb

Daksh Verma (BCA AI, Chitkara University)
Repository: adaptive-sleep-replay
"""

import json
from pathlib import Path

def create_lab_notebook():
    cells = []

    def md(text):
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")]
        }

    def code(text):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.strip().split("\n")]
        }

    # -------------------------------------------------------------------------
    # Cell 0: Title, Colab Badge & Overview
    # -------------------------------------------------------------------------
    cells.append(md(r"""# Adaptive Sleep Replay Lab
## Multi-Phase Continual Learning Laboratory & Interactive Research Workbook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dakshdoesdev/adaptive-sleep-replay/blob/main/notebooks/adaptive_sleep_replay_lab.ipynb)

> **Working Title:** *When Is Replay Worth Its Cost? Evaluating Forgetting-Triggered Consolidation in Continual Learning*  
> **Author:** Daksh Verma (Chitkara University)  
> **Repository:** [dakshdoesdev/adaptive-sleep-replay](https://github.com/dakshdoesdev/adaptive-sleep-replay)  
> **Research Phases:** Phases 1–7 (Sequential vs Uniform Replay, Timing Schedules, Compute-Matched MoE Router Collapse, Adaptive Trigger Bursts, Controlled Two-Stage Consolidation, Deep Ablations, and Zero-Overhead Optimal Strategy).

Version-controlled Colab entry point for the continual-learning experiments and pilots across Split-MNIST and Split-CIFAR-10.
This notebook runs the repository scripts; it is **not** an LLM sleep/dreaming reproduction. The primary research question is **replay scheduling and gating**. MoE is evaluated as an architecture sidecar.

Open this notebook from the repository in Colab, choose **Runtime → Change runtime type → T4 GPU** (or run on CPU fallback), then execute the experiment cells you need. Outputs are saved under `artifacts/` in the Colab clone."""))

    # -------------------------------------------------------------------------
    # Cell 1: Package Installation Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# Inline Package Installation (Google Colab / Jupyter)
!pip install -q torch torchvision matplotlib scipy pandas tqdm"""))

    # -------------------------------------------------------------------------
    # Cell 2: Repository Clone & Workspace Setup Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""from pathlib import Path
import subprocess
import os
import sys

IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
REPO = Path('/content/adaptive-sleep-replay-lab') if IN_COLAB else Path.cwd()

if IN_COLAB:
    if not REPO.exists():
        subprocess.run([
            'git', 'clone', '--depth', '1',
            'https://github.com/dakshdoesdev/adaptive-sleep-replay.git', str(REPO)
        ], check=True)
    else:
        status = subprocess.run(
            ['git', 'status', '--porcelain'], cwd=REPO,
            capture_output=True, text=True
        ).stdout.strip()
        if not status:
            subprocess.run(['git', 'pull', '--ff-only', 'origin', 'main'], cwd=REPO, check=False)
    os.chdir(str(REPO))

(REPO / 'artifacts').mkdir(parents=True, exist_ok=True)
(REPO / 'data').mkdir(parents=True, exist_ok=True)
print('Project directory:', REPO.resolve())
if (REPO / '.git').exists():
    rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    print('Git Commit       :', rev)"""))

    # -------------------------------------------------------------------------
    # Cell 3: Hardware Environment Auto-Detection Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# Hardware Auto-Detection & Deterministic Backend Setup
import sys
import platform
import torch

print("=" * 80)
print("ADAPTIVE SLEEP REPLAY LAB: HARDWARE ENVIRONMENT CHECK")
print("=" * 80)
print(f"OS / Platform   : {platform.platform()}")
print(f"Python Version  : {sys.version.split()[0]}")
print(f"PyTorch Version : {torch.__version__}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"CUDA Available  : True (CUDA {torch.version.cuda})")
    print(f"GPU Accelerator : {gpu_name} ({vram_gb:.2f} GB VRAM, Compute {props.major}.{props.minor})")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("Determinism     : torch.backends.cudnn.deterministic = True")
else:
    device = torch.device("cpu")
    print("CUDA Available  : False (Gracefully running on CPU fallback)")
    print("Note: Split-MNIST pilots run on CPU in minutes. For Split-CIFAR-10 ResNet-18, connect to a GPU.")
print("=" * 80)"""))

    # -------------------------------------------------------------------------
    # Cell 4: Smoke Test Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Smoke Test: Rapid End-to-End Verification (< 30 seconds)
Validates buffer allocation, loss computation, training loops, forward FLOP measurement, and artifact serialization on Split-MNIST with 1 seed (seed 42) and 1 epoch per task across all 6 core methods."""))

    # -------------------------------------------------------------------------
    # Cell 5: Smoke Test Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# Smoke Test Runner (1 Seed, 1 Epoch, Split-MNIST)
import subprocess
import json
import sys
from pathlib import Path
import pandas as pd

smoke_cmd = [
    sys.executable, "experiments/compare_two_stage_consolidation.py",
    "--dataset", "mnist",
    "--seeds", "42",
    "--epochs", "1",
    "--methods", "sequential", "er", "er_ace", "derpp", "two_stage_mem", "two_stage_joint",
    "--output", "artifacts/smoke_test.json"
]
print("Running rapid smoke test (<30s)...")
subprocess.run(smoke_cmd, check=True)

smoke_p = Path("artifacts/smoke_test.json")
if smoke_p.exists():
    with open(smoke_p, "r") as f:
        sdata = json.load(f)
    rows = []
    for m, d in sdata["methods"].items():
        rows.append({
            "Method": m,
            "Final Acc (%)": f"{d['final_accuracy_mean_pct']:.2f}%",
            "Forgetting (pp)": f"{d['forgetting_mean_pp']:.2f}pp",
            "Replay Ex.": f"{d['replay_examples_mean']:.0f}",
            "Wall Time (s)": f"{d['wall_time_mean_s']:.1f}s"
        })
    df_smoke = pd.DataFrame(rows)
    print("\n=== Smoke Test Verification Results ===")
    display(df_smoke) if "display" in globals() else print(df_smoke.to_string(index=False))"""))

    # -------------------------------------------------------------------------
    # Cell 6: Phase 1 Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Phase 1 — sequential vs. uniform replay
Historical pilots are documented in [`artifacts/RESULTS.md`](../artifacts/RESULTS.md). This rerun is exploratory and adds replay training work."""))

    # -------------------------------------------------------------------------
    # Cell 7: Phase 1 Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""import json
from pathlib import Path
import subprocess

out = 'artifacts/notebook_phase_01_t4.json'
plot = 'artifacts/notebook_phase_01_t4.png'
with open('/tmp/notebook_phase_01.log', 'w') as log:
    subprocess.run([
        sys.executable, 'experiments/split_mnist_baseline.py',
        '--device', str(device),
        '--output', out,
        '--plot', plot,
    ], check=True, stdout=log, stderr=subprocess.STDOUT)
print('Saved:', out, plot)
from IPython.display import Image, display
if Path(plot).exists():
    display(Image(plot))"""))

    # -------------------------------------------------------------------------
    # Cell 8: Phase 2 Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Phase 2 — periodic vs. random replay timing
Both schedules use the same replay count and burst length. See [`artifacts/PHASE_02_RESULTS.md`](../artifacts/PHASE_02_RESULTS.md) for the published pilot and caveats."""))

    # -------------------------------------------------------------------------
    # Cell 9: Phase 2 Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""import json
from pathlib import Path
import subprocess

out = 'artifacts/notebook_phase_02_t4.json'
plot = 'artifacts/notebook_phase_02_t4.png'
with open('/tmp/notebook_phase_02.log', 'w') as log:
    subprocess.run([
        sys.executable, 'experiments/replay_burst_scheduling.py',
        '--device', str(device),
        '--output', out,
        '--plot', plot,
    ], check=True, stdout=log, stderr=subprocess.STDOUT)
print('Saved:', out, plot)
from IPython.display import Image, display
if Path(plot).exists():
    display(Image(plot))"""))

    # -------------------------------------------------------------------------
    # Cell 10: Phase 3 Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Phase 3 diagnostic — active-compute-matched dense vs. sparse MoE
This corrected comparison uses 128-wide experts, matching estimated active forward MACs within 1% while allowing the MoE more total parameters. Four within-task diagnostic windows record routing, router probabilities, classification loss, and balance-loss strength. Protocol: [`experiments/phase-03-moe-diagnostic.md`](../experiments/phase-03-moe-diagnostic.md)."""))

    # -------------------------------------------------------------------------
    # Cell 11: Phase 3 Subheading Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""### Recorded diagnostic run (local RTX 3050 & T4)
Five paired seeds finished on the local RTX 3050: dense accuracy **43.95 ± 1.71%**, MoE **29.08 ± 2.24%**; MoE-minus-dense paired difference **−14.87 pp**. Active forward MAC estimates matched within 0.38%, but the router collapsed rapidly after task 1. Full per-window signals and caveats: [`artifacts/PHASE_03_DIAGNOSTIC_RESULTS.md`](../artifacts/PHASE_03_DIAGNOSTIC_RESULTS.md)."""))

    # -------------------------------------------------------------------------
    # Cell 12: Phase 3 Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""import json
from pathlib import Path
import subprocess

out = 'artifacts/notebook_phase_03_moe_compute_matched_t4.json'
plot = 'artifacts/notebook_phase_03_moe_compute_matched_t4.png'
with open('/tmp/notebook_phase_03.log', 'w') as log:
    subprocess.run([
        sys.executable, 'experiments/moe_split_mnist.py',
        '--device', str(device),
        '--expert-hidden-dim', '128',
        '--output', out,
        '--plot', plot,
    ], check=True, stdout=log, stderr=subprocess.STDOUT)
print('Saved:', out, plot)
from IPython.display import Image, display
if Path(plot).exists():
    display(Image(plot))"""))

    # -------------------------------------------------------------------------
    # Cell 13: Phase 3c Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Phase 3c — router noise + z-loss intervention (development pilot)
This one-seed pilot tests training-only Gaussian router noise and the ST-MoE-style log-sum-exp z-loss. Defaults are zero, so this is a separate configuration from Phase 3."""))

    # -------------------------------------------------------------------------
    # Cell 14: Phase 3c Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""import json
from pathlib import Path
import subprocess

out = 'artifacts/notebook_phase_03c_router_regularization.json'
plot = 'artifacts/notebook_phase_03c_router_regularization.png'
with open('/tmp/notebook_phase_03c.log', 'w') as log:
    subprocess.run([
        sys.executable, 'experiments/moe_split_mnist.py',
        '--device', str(device),
        '--expert-hidden-dim', '128',
        '--router-noise-std', '0.1',
        '--router-z-loss-coef', '0.001',
        '--output', out,
        '--plot', plot,
    ], check=True, stdout=log, stderr=subprocess.STDOUT)
print('Saved:', out, plot)
from IPython.display import Image, display
if Path(plot).exists():
    display(Image(plot))"""))

    # -------------------------------------------------------------------------
    # Cell 15: Phase 4 Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Phase 4 — periodic vs. adaptive trigger bursts
Periodic replay is compared with a fixed-probe loss-spike trigger and a gradient-conflict trigger. Every method reserves the same 32-example probe within its total 500-example memory. Protocol: [`experiments/phase-04-adaptive-replay.md`](../experiments/phase-04-adaptive-replay.md)."""))

    # -------------------------------------------------------------------------
    # Cell 16: Phase 4 Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""import json
from pathlib import Path
import subprocess

out = 'artifacts/notebook_phase_04_adaptive_replay.json'
plot = 'artifacts/notebook_phase_04_adaptive_replay.png'
with open('/tmp/notebook_phase_04.log', 'w') as log:
    subprocess.run([
        sys.executable, 'experiments/phase4_adaptive_replay.py',
        '--device', str(device),
        '--output', out,
        '--plot', plot,
    ], check=True, stdout=log, stderr=subprocess.STDOUT)
print('Saved:', out, plot)
from IPython.display import Image, display
if Path(plot).exists():
    display(Image(plot))"""))

    # -------------------------------------------------------------------------
    # Cell 17: Phase 5 Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Phase 5 — Controlled Two-Stage Consolidation vs. ER, ER-ACE & DER++
Full thesis benchmark on Split-MNIST and Split-CIFAR-10 comparing Sequential learning, Experience Replay (ER), ER-ACE (asymmetric class-masked replay), DER++ (dark logit distillation), and Two-Stage Gated Consolidation across 5 paired seeds (42–46).
Features exact FLOP accounting including Stage 1 forward probe checks and Stage 2 autograd gradient-conflict evaluations."""))

    # -------------------------------------------------------------------------
    # Cell 18: Phase 5 Split-MNIST Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# (b) Split-MNIST Benchmark Runner & Analysis
import json
from pathlib import Path
import subprocess
import pandas as pd

mnist_path = Path("artifacts/phase_05_split_mnist.json")
run_mnist = False # Set to True to re-execute benchmark live

if run_mnist or not mnist_path.exists():
    print("Executing 5-seed Split-MNIST benchmark...")
    subprocess.run([
        sys.executable, "experiments/compare_two_stage_consolidation.py",
        "--dataset", "mnist",
        "--seeds", "42", "43", "44", "45", "46",
        "--epochs", "3",
        "--methods", "sequential", "er", "er_ace", "derpp", "two_stage_mem", "two_stage_joint",
        "--output", str(mnist_path)
    ], check=True)

if mnist_path.exists():
    with open(mnist_path, "r") as f:
        data = json.load(f)
    rows = []
    for m, d in data["methods"].items():
        rows.append({
            "Method": m,
            "Final Acc (%)": f"{d['final_accuracy_mean_pct']:.2f} ± {d['final_accuracy_std_pct']:.2f}",
            "Forgetting (pp)": f"{d['forgetting_mean_pp']:.2f} ± {d['forgetting_std_pp']:.2f}",
            "Replay Ex.": f"{d['replay_examples_mean']:.0f} ± {d['replay_examples_std']:.0f}",
            "Total GFLOPs": f"{d['total_flops_mean']/1e9:.2f}",
            "Monitoring GFLOPs": f"{d['monitoring_flops_mean']/1e9:.2f}",
            "Wall Time (s)": f"{d['wall_time_mean_s']:.1f}"
        })
    df_mnist = pd.DataFrame(rows)
    print("=== Split-MNIST Thesis Benchmark Results (5 Seeds: 42-46) ===")
    display(df_mnist) if "display" in globals() else print(df_mnist.to_string(index=False))"""))

    # -------------------------------------------------------------------------
    # Cell 19: Phase 5 Split-CIFAR-10 Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# (c) Split-CIFAR-10 Benchmark Runner (ResNet-18)
import json
from pathlib import Path
import subprocess
import pandas as pd

cifar_path = Path("artifacts/phase_05_split_cifar10.json")
run_cifar_live = False # Set to True to execute live on GPU

if run_cifar_live:
    print("Executing Split-CIFAR-10 benchmark with ResNet-18...")
    subprocess.run([
        sys.executable, "experiments/compare_two_stage_consolidation.py",
        "--dataset", "cifar10",
        "--arch", "resnet18",
        "--seeds", "42", "43",
        "--epochs", "2",
        "--methods", "sequential", "er", "er_ace", "derpp", "two_stage_mem", "two_stage_joint",
        "--output", str(cifar_path)
    ], check=True)

if cifar_path.exists():
    with open(cifar_path, "r") as f:
        cifar_data = json.load(f)
    rows = []
    for m, d in cifar_data["methods"].items():
        rows.append({
            "Method": m,
            "Final Acc (%)": f"{d['final_accuracy_mean_pct']:.2f} ± {d['final_accuracy_std_pct']:.2f}",
            "Forgetting (pp)": f"{d['forgetting_mean_pp']:.2f} ± {d['forgetting_std_pp']:.2f}",
            "Replay Ex.": f"{d['replay_examples_mean']:.0f}",
            "Total GFLOPs": f"{d['total_flops_mean']/1e9:.2f}"
        })
    df_cifar = pd.DataFrame(rows)
    print("=== Split-CIFAR-10 Benchmark Results (ResNet-18) ===")
    display(df_cifar) if "display" in globals() else print(df_cifar.to_string(index=False))
else:
    print("Split-CIFAR-10 artifact not yet found. Set run_cifar_live = True on GPU to run.")"""))

    # -------------------------------------------------------------------------
    # Cell 20: Phase 6 Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Phase 6 — Deep Ablations & Pareto Efficiency Optimization (Solving H₂)
Systematic ablation suite investigating:
1. Check interval sweeps ($K \in \{10, 25, 50, 100\}$) and compact probe batches to slash forward monitoring overhead.
2. Trigger signal decomposition: probe-only vs. gradient-only vs. two-stage vs. budget-matched periodic bursts.
3. Buffer capacity sensitivity ($M \in \{200, 500, 1000\}$).
4. Hybrid consolidation: `two_stage_ace` (asymmetric wake masking + event-driven consolidation bursts + momentum flush) establishing Pareto superiority over uniform ER."""))

    # -------------------------------------------------------------------------
    # Cell 21: Phase 6 Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# (d) Phase 6 Ablation Sweeps
import json
from pathlib import Path
import pandas as pd

ablations_path = Path("artifacts/phase_06_ablations.json")

if ablations_path.exists():
    with open(ablations_path, "r") as f:
        ab = json.load(f)
    
    def show_table(name, title):
        if name in ab and ab[name]:
            rows = []
            for m, d in ab[name].items():
                rows.append({
                    "Config": m,
                    "Final Acc (%)": f"{d['final_accuracy_mean_pct']:.2f} ± {d['final_accuracy_std_pct']:.2f}",
                    "Forgetting (pp)": f"{d['forgetting_mean_pp']:.2f} ± {d['forgetting_std_pp']:.2f}",
                    "Replay Ex.": f"{d['replay_examples_mean']:.0f}",
                    "Monitoring GFLOPs": f"{d.get('monitoring_flops_mean', 0)/1e9:.2f}",
                    "Total GFLOPs": f"{d.get('total_flops_mean', 0)/1e9:.2f}"
                })
            print(f"\n--- {title} ---")
            df_t = pd.DataFrame(rows)
            display(df_t) if "display" in globals() else print(df_t.to_string(index=False))

    show_table("axis1_intervals", "Axis 1: Check Interval & Probe Size (Monitoring vs Detection Lag)")
    show_table("axis2_signals", "Axis 2: Trigger Signal Decomposition (Adaptive vs Periodic)")
    show_table("axis3_buffer_sizes", "Axis 3: Buffer Capacity Sensitivity")
    show_table("axis4_hybrids", "Axis 4: Hybrid Consolidation Pareto Analysis")
else:
    print(f"{ablations_path} not found. Run experiments/run_ablations.py to generate.")"""))

    # -------------------------------------------------------------------------
    # Cell 22: Phase 7 Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Phase 7 — Zero-Overhead Optimal Strategy Runner: Two-Stage ACE Breakthrough
Validates the optimal strategy: Two-Stage ACE with momentum flush & zero-overhead dynamics vs baseline continuous replay. Resolves Hypothesis $H_2$ by cutting replay examples by 64.3% and consuming less net compute than ER while retaining high accuracy."""))

    # -------------------------------------------------------------------------
    # Cell 23: Phase 7 Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# (e) Phase 7 Zero-Overhead Optimal Strategy Runner
import json
from pathlib import Path
import subprocess
import pandas as pd

opt_out = Path("artifacts/phase_07_optimal_strategy.json")
run_opt = False # Set to True to execute live

if run_opt or not opt_out.exists():
    print("Executing Phase 7 Optimal Strategy evaluation...")
    subprocess.run([
        sys.executable, "experiments/compare_two_stage_consolidation.py",
        "--dataset", "mnist",
        "--seeds", "42", "43",
        "--epochs", "3",
        "--methods", "er", "er_ace", "two_stage_joint", "two_stage_ace", "periodic_matched_replay",
        "--output", str(opt_out)
    ], check=True)

if opt_out.exists():
    with open(opt_out, "r") as f:
        opt_data = json.load(f)
    rows = []
    for m, d in opt_data["methods"].items():
        rows.append({
            "Strategy": m,
            "Final Acc (%)": f"{d['final_accuracy_mean_pct']:.2f}%",
            "Forgetting (pp)": f"{d['forgetting_mean_pp']:.2f}pp",
            "Replay Ex.": f"{d['replay_examples_mean']:.0f}",
            "Total GFLOPs": f"{d['total_flops_mean']/1e9:.2f}",
        })
    df_opt = pd.DataFrame(rows)
    print("=== Phase 7 Optimal Strategy Head-to-Head Comparison ===")
    display(df_opt) if "display" in globals() else print(df_opt.to_string(index=False))

    er_d = opt_data["methods"]["er"]
    ts_ace_d = opt_data["methods"]["two_stage_ace"]
    rep_saved = (1.0 - ts_ace_d["replay_examples_mean"] / er_d["replay_examples_mean"]) * 100
    fl_saved = (1.0 - ts_ace_d["total_flops_mean"] / er_d["total_flops_mean"]) * 100
    print(f"\nH1 Sample Efficiency : Replay cut by {rep_saved:.1f}% vs ER")
    print(f"H2 Compute Efficiency: Net compute cut by {fl_saved:.2f}% vs ER")"""))

    # -------------------------------------------------------------------------
    # Cell 24: Visualizations Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Publication-Grade Visualizations & Pareto Frontier
Generates the thesis 3-panel figure comparing baseline and optimal methods, including the Compute vs Accuracy Pareto Frontier."""))

    # -------------------------------------------------------------------------
    # Cell 25: Visualizations Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# (f) Interactive 3-Panel Publication Figure & Pareto Frontier
import matplotlib.pyplot as plt
from pathlib import Path
import json

target_path = Path("artifacts/phase_07_optimal_strategy.json")
if not target_path.exists():
    target_path = Path("artifacts/phase_05_split_mnist.json")

if target_path.exists():
    with open(target_path, "r") as f:
        summary = json.load(f)
    md = summary["methods"]
    methods = list(md.keys())
    accs = [md[m]["final_accuracy_mean_pct"] for m in methods]
    acc_e = [md[m]["final_accuracy_std_pct"] for m in methods]
    fgts = [md[m]["forgetting_mean_pp"] for m in methods]
    fgt_e = [md[m]["forgetting_std_pp"] for m in methods]
    gflops = [md[m].get("total_flops_mean", 0) / 1e9 for m in methods]

    color_map = {
        "sequential": "#d62728",
        "er": "#1f77b4",
        "er_ace": "#2ca02c",
        "derpp": "#ff7f0e",
        "two_stage_mem": "#9467bd",
        "two_stage_joint": "#008b8b",
        "two_stage_ace": "#e377c2",
        "periodic_matched_replay": "#17becf"
    }
    colors = [color_map.get(m, "#7f7f7f") for m in methods]
    labels = [m.replace("_", "\n") for m in methods]
    xs = range(len(methods))

    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5), dpi=150)
    plt.subplots_adjust(wspace=0.28)

    # Panel 1: Accuracy
    bars1 = axes[0].bar(xs, accs, yerr=acc_e, capsize=5, color=colors, alpha=0.88, edgecolor="black", linewidth=1.2)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels, fontsize=8, fontweight="medium")
    axes[0].set_ylabel("Final Average Accuracy (%)", fontsize=11, fontweight="bold")
    axes[0].set_title("(A) Final Average Accuracy (Higher is Better)", fontsize=12, fontweight="bold", pad=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylim(0, max(accs) * 1.18 if max(accs) > 0 else 100)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, yval + 1.2, f"{yval:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel 2: Forgetting
    bars2 = axes[1].bar(xs, fgts, yerr=fgt_e, capsize=5, color=colors, alpha=0.88, edgecolor="black", linewidth=1.2)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels, fontsize=8, fontweight="medium")
    axes[1].set_ylabel("Average Forgetting (pp)", fontsize=11, fontweight="bold")
    axes[1].set_title("(B) Average Forgetting (Lower is Better)", fontsize=12, fontweight="bold", pad=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, max(yval, 0) + 1.2, f"{yval:.1f}pp", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel 3: Pareto Frontier
    for i, m in enumerate(methods):
        axes[2].scatter(gflops[i], accs[i], s=140, c=colors[i], label=m, edgecolor="black", linewidth=1.2, zorder=5)
        axes[2].errorbar(gflops[i], accs[i], yerr=acc_e[i], fmt="none", c=colors[i], capsize=4, zorder=4)
        axes[2].annotate(m, (gflops[i], accs[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, fontweight="bold")

    points = sorted(zip(gflops, accs, methods), key=lambda p: p[0])
    pareto_x, pareto_y = [], []
    max_acc = -1.0
    for gx, ay, _ in points:
        if ay > max_acc:
            pareto_x.append(gx)
            pareto_y.append(ay)
            max_acc = ay

    if len(pareto_x) >= 2:
        axes[2].plot(pareto_x, pareto_y, linestyle="--", color="crimson", linewidth=2.0, alpha=0.85, label="Pareto Frontier", zorder=3)
        axes[2].fill_between(pareto_x, 0, pareto_y, color="crimson", alpha=0.06)

    axes[2].set_xlabel("Total Compute (GFLOPs)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Final Average Accuracy (%)", fontsize=11, fontweight="bold")
    axes[2].set_title("(C) Compute vs Retention Pareto Frontier", fontsize=12, fontweight="bold", pad=10)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend(loc="lower right", fontsize=8, framealpha=0.9)

    plt.suptitle("Adaptive Sleep Replay: Empirical Continual Learning Benchmarks & Pareto Frontier", fontsize=14, fontweight="bold", y=0.98)
    out_fig = "artifacts/thesis_figures/lab_pareto_comparison.png"
    Path(out_fig).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    print(f"Saved figure to: {out_fig}")
    plt.show()"""))

    # -------------------------------------------------------------------------
    # Cell 26: Export Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Export & One-Click Artifact Download
Compresses all benchmark outputs (`.json` raw telemetry, high-resolution `.png` plots, `.pdf` vector figures, and `.md` reports) into `artifacts.zip` and triggers automatic browser download in Google Colab."""))

    # -------------------------------------------------------------------------
    # Cell 27: Export Code
    # -------------------------------------------------------------------------
    cells.append(code(r"""# (g) Compress all artifacts and trigger one-click download
import zipfile
import os
import sys
from pathlib import Path

zip_filename = "artifacts.zip"
artifacts_path = Path("artifacts")

files_to_zip = (
    list(artifacts_path.glob("*.json"))
    + list(artifacts_path.glob("*.png"))
    + list(artifacts_path.glob("*.pdf"))
    + list(artifacts_path.glob("*.tex"))
    + list(artifacts_path.glob("*.md"))
)

if files_to_zip:
    with zipfile.ZipFile(zip_filename, "w", zipfile.ZIP_DEFLATED) as zipf:
        for f in files_to_zip:
            zipf.write(f, arcname=f"artifacts/{f.name}")
            print(f"  Archived: {f.name} ({f.stat().st_size / 1024:.1f} KB)")
    print(f"\nSuccessfully created archive: {zip_filename} ({os.path.getsize(zip_filename) / 1024:.1f} KB)")

    if "google.colab" in sys.modules:
        try:
            from google.colab import files
            print("Triggering Colab automatic download...")
            files.download(zip_filename)
        except Exception as e:
            print(f"Note: Colab download can be initiated manually: {e}")
    else:
        print(f"Local file ready for thesis use at: {Path(zip_filename).resolve()}")
else:
    print("No artifacts found to export yet. Run benchmark cells above first.")"""))

    # -------------------------------------------------------------------------
    # Cell 28: Interpretation Boundary Markdown
    # -------------------------------------------------------------------------
    cells.append(md(r"""## Interpretation boundary
These are small Split-MNIST and Split-CIFAR-10 pilots, not final LLM sleep/dreaming reproductions. Do not tune from the final test metrics. The corrected MoE comparison matches estimated active MACs, not total parameter count or wall-clock compute; Phase 3c is one seed, and Phase 4 is an at-most-budget rather than matched-realized-replay comparison. Review the JSON artifacts and protocol before making claims."""))

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "toc_visible": True,
                "gpuType": "T4"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    return nb

if __name__ == "__main__":
    nb = create_lab_notebook()
    out_path = Path("/home/dux/Work/tries/adaptive-sleep-replay/notebooks/adaptive_sleep_replay_lab.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully generated {out_path} ({len(nb['cells'])} cells)")
