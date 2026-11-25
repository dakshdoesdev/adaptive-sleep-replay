#!/usr/bin/env python3
"""Phase 5: Thesis-Grade Controlled Comparison of Continual Learning Methods.

Compares:
  - Sequential (no replay lower bound)
  - ER (Experience Replay with uniform mixing)
  - ER-ACE (Asymmetric Cross-Entropy with class masking, Caccia et al. 2022)
  - DER++ (Dark Experience Replay with logit distillation, Buzzega et al. 2020)
  - Two-Stage Gated Consolidation (Original memory-only burst)
  - Two-Stage Gated Consolidation (Joint consolidation burst)

Datasets: Split-MNIST (MLP), Split-CIFAR-10 (ResNet-18)
Seeds:    42, 43, 44, 45, 46 (paired across all methods)
Accounting: Exact FLOPs (fwd/bwd/probe/gcheck), Replay Examples, Wall Time
Significance: Paired t-test, Wilcoxon signed-rank, Cohen's d vs ER and DER++
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

try:
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

METHODS_ALL = (
    "sequential",
    "er",
    "er_ace",
    "derpp",
    "two_stage_mem",
    "two_stage_joint",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ReservoirBuffer:
    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.x: list[torch.Tensor] = []
        self.y: list[int] = []
        self.logits: list[torch.Tensor | None] = []
        self.seen = 0

    def __len__(self) -> int:
        return len(self.x)

    def add(
        self,
        x_batch: torch.Tensor,
        y_batch: torch.Tensor,
        logits_batch: torch.Tensor | None = None,
    ) -> None:
        for i in range(x_batch.size(0)):
            self.seen += 1
            xi = x_batch[i].detach().cpu()
            yi = int(y_batch[i].item())
            li = logits_batch[i].detach().cpu() if logits_batch is not None else None
            if len(self.x) < self.capacity:
                self.x.append(xi)
                self.y.append(yi)
                self.logits.append(li)
            else:
                idx = random.randint(0, self.seen - 1)
                if idx < self.capacity:
                    self.x[idx] = xi
                    self.y[idx] = yi
                    self.logits[idx] = li

    def sample(self, batch_size: int):
        n = min(batch_size, len(self.x))
        idxs = random.sample(range(len(self.x)), n)
        xs = torch.stack([self.x[i] for i in idxs]).to(self.device)
        ys = torch.tensor(
            [self.y[i] for i in idxs], dtype=torch.long, device=self.device
        )
        has_logits = len(self.logits) > 0 and self.logits[idxs[0]] is not None
        ls = (
            torch.stack([self.logits[i] for i in idxs]).to(self.device)
            if has_logits
            else None
        )
        return xs, ys, ls


def get_split_loaders(
    dataset_name: str,
    data_dir: str,
    batch_size: int,
    num_tasks: int = 5,
    seed: int = 0,
):
    g = torch.Generator()
    g.manual_seed(seed)

    if dataset_name == "mnist":
        tfm = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )
        train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=tfm)
        test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=tfm)
        num_classes = 10
    elif dataset_name == "cifar10":
        tfm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
                ),
            ]
        )
        train_ds = datasets.CIFAR10(
            data_dir, train=True, download=True, transform=tfm
        )
        test_ds = datasets.CIFAR10(
            data_dir, train=False, download=True, transform=tfm
        )
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    classes_per_task = num_classes // num_tasks
    train_loaders, test_loaders = [], []
    train_targets = np.asarray(train_ds.targets)
    test_targets = np.asarray(test_ds.targets)

    for t in range(num_tasks):
        lo, hi = t * classes_per_task, (t + 1) * classes_per_task
        tr_idx = np.where((train_targets >= lo) & (train_targets < hi))[0].tolist()
        te_idx = np.where((test_targets >= lo) & (test_targets < hi))[0].tolist()
        train_loaders.append(
            DataLoader(
                Subset(train_ds, tr_idx),
                batch_size=batch_size,
                shuffle=True,
                generator=g,
                num_workers=0,
            )
        )
        test_loaders.append(
            DataLoader(Subset(test_ds, te_idx), batch_size=256, shuffle=False)
        )
    return train_loaders, test_loaders, num_classes, classes_per_task


def build_model(arch: str, dataset_name: str, num_classes: int) -> nn.Module:
    if arch == "mlp":
        in_dim = 28 * 28 if dataset_name == "mnist" else 3 * 32 * 32
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, num_classes),
        )
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        in_ch = 1 if dataset_name == "mnist" else 3
        m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Unsupported arch: {arch}")


def _get_final_params(model: nn.Module) -> list[nn.Parameter]:
    named = list(model.named_parameters())
    final = [
        p
        for n, p in named
        if p.requires_grad and any(k in n for k in ("fc", "layer4"))
    ]
    if not final:
        all_p = [p for p in model.parameters() if p.requires_grad]
        final = all_p[-4:] if len(all_p) >= 4 else all_p
    return final


def final_layer_grad_cosine(
    model: nn.Module, loss_a: torch.Tensor, loss_b: torch.Tensor
) -> float:
    params = _get_final_params(model)
    ga = torch.autograd.grad(loss_a, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, params, retain_graph=False, allow_unused=True)
    va = torch.cat([g.reshape(-1) for g in ga if g is not None])
    vb = torch.cat([g.reshape(-1) for g in gb if g is not None])
    if va.numel() == 0 or vb.numel() == 0:
        return 0.0
    denom = (va.norm() * vb.norm()).item() + 1e-12
    return float(torch.dot(va, vb).item() / denom)


def measure_forward_flops(model: nn.Module, sample_x: torch.Tensor) -> float:
    model.eval()
    bs = sample_x.size(0)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            _ = model(sample_x)
        flops = fc.get_total_flops() / max(bs, 1)
    except Exception:
        flops = float(2 * sum(p.numel() for p in model.parameters()))
    model.train()
    return flops


@torch.no_grad()
def evaluate_tasks(
    model: nn.Module, test_loaders: list, device: torch.device
) -> list[float]:
    model.eval()
    accs = []
    for loader in test_loaders:
        correct = total = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
        accs.append(correct / max(total, 1))
    model.train()
    return accs


def compute_metrics(acc_matrix: np.ndarray) -> dict:
    T = acc_matrix.shape[0]
    final = acc_matrix[-1]
    final_avg = float(np.mean(final))

    fgt = []
    for j in range(T - 1):
        best = float(np.max(acc_matrix[j:, j]))
        fgt.append(best - float(final[j]))
    avg_fgt = float(np.mean(fgt)) if fgt else 0.0

    bwt = []
    for j in range(T - 1):
        bwt.append(float(final[j]) - float(acc_matrix[j, j]))
    avg_bwt = float(np.mean(bwt)) if bwt else 0.0

    new_accs = [float(acc_matrix[t, t]) for t in range(T)]

    return {
        "final_average_accuracy": final_avg,
        "average_forgetting": avg_fgt,
        "backward_transfer": avg_bwt,
        "mean_new_task_accuracy": float(np.mean(new_accs)),
        "per_task_final_accuracy": final.tolist(),
        "accuracy_matrix": acc_matrix.tolist(),
    }


def run_single_seed(
    method: str,
    seed: int,
    dataset: str,
    arch: str,
    data_dir: str,
    num_tasks: int,
    epochs: int,
    batch_size: int,
    replay_batch_size: int,
    buffer_size: int,
    lr: float,
    derpp_alpha: float,
    derpp_beta: float,
    gate_interval: int,
    probe_delta: float,
    grad_conflict_thresh: float,
    max_burst_steps: int,
    flat_eps: float,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(seed)
    train_loaders, test_loaders, num_classes, cpt = get_split_loaders(
        dataset, data_dir, batch_size, num_tasks, seed
    )
    model = build_model(arch, dataset, num_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    buf = ReservoirBuffer(buffer_size, device)

    T = len(train_loaders)
    acc_mat = np.zeros((T, T), dtype=np.float64)

    sx, _ = next(iter(train_loaders[0]))
    fwd_flops = measure_forward_flops(model, sx[:1].to(device))

    train_fwd = train_bwd = 0
    probe_fwd = 0
    gcheck_fwd = gcheck_bwd = 0
    replay_fwd_c = replay_bwd_c = 0

    replay_used = trigger_checks = sleep_bursts = 0
    step = 0
    t0 = time.perf_counter()

    for tid, loader in enumerate(train_loaders):
        model.train()
        task_base_probe_loss = None
        probe_ema = None

        for _ep in range(epochs):
            for x, y in loader:
                step += 1
                x, y = x.to(device), y.to(device)
                bs = x.size(0)
                optimizer.zero_grad()

                if method == "sequential":
                    out = model(x)
                    loss = F.cross_entropy(out, y)
                    loss.backward()
                    optimizer.step()
                    train_fwd += bs
                    train_bwd += bs
                    buf.add(x, y)

                elif method == "er":
                    if len(buf) > 0:
                        mx, my, _ = buf.sample(replay_batch_size)
                        mbs = mx.size(0)
                        cx = torch.cat([x, mx])
                        cy = torch.cat([y, my])
                        loss = F.cross_entropy(model(cx), cy)
                        train_fwd += bs + mbs
                        train_bwd += bs + mbs
                        replay_used += mbs
                    else:
                        loss = F.cross_entropy(model(x), y)
                        train_fwd += bs
                        train_bwd += bs
                    loss.backward()
                    optimizer.step()
                    buf.add(x, y)

                elif method == "er_ace":
                    logits_new = model(x)
                    train_fwd += bs
                    mask = torch.full_like(logits_new, float("-inf"))
                    c_lo, c_hi = tid * cpt, (tid + 1) * cpt
                    mask[:, c_lo:c_hi] = 0.0
                    loss_new = F.cross_entropy(logits_new + mask, y)

                    if len(buf) > 0:
                        mx, my, _ = buf.sample(replay_batch_size)
                        mbs = mx.size(0)
                        loss_mem = F.cross_entropy(model(mx), my)
                        loss = loss_new + loss_mem
                        train_fwd += mbs
                        train_bwd += bs + mbs
                        replay_used += mbs
                    else:
                        loss = loss_new
                        train_bwd += bs
                    loss.backward()
                    optimizer.step()
                    buf.add(x, y)

                elif method == "derpp":
                    logits_new = model(x)
                    train_fwd += bs
                    loss_ce_new = F.cross_entropy(logits_new, y)

                    if len(buf) > 0:
                        mx, my, ml = buf.sample(replay_batch_size)
                        mbs = mx.size(0)
                        logits_buf = model(mx)
                        train_fwd += mbs
                        loss_ce_buf = F.cross_entropy(logits_buf, my)
                        loss_kd = (
                            F.mse_loss(logits_buf, ml)
                            if ml is not None
                            else torch.tensor(0.0, device=device)
                        )
                        loss = (
                            loss_ce_new
                            + derpp_alpha * loss_ce_buf
                            + derpp_beta * loss_kd
                        )
                        train_bwd += bs + mbs
                        replay_used += mbs
                    else:
                        loss = loss_ce_new
                        train_bwd += bs
                    loss.backward()
                    optimizer.step()
                    buf.add(x, y, logits_new.detach())

                elif method in ("two_stage_mem", "two_stage_joint"):
                    # Regular incoming task step
                    out = model(x)
                    loss = F.cross_entropy(out, y)
                    loss.backward()
                    optimizer.step()
                    train_fwd += bs
                    train_bwd += bs
                    buf.add(x, y)

                    # Gated consolidation check
                    if (
                        len(buf) >= replay_batch_size
                        and step % gate_interval == 0
                        and tid > 0
                    ):
                        trigger_checks += 1
                        mx, my, _ = buf.sample(replay_batch_size)
                        mbs = mx.size(0)

                        # Stage 1: probe loss
                        with torch.no_grad():
                            p_loss = F.cross_entropy(model(mx), my).item()
                        probe_fwd += mbs

                        if method == "two_stage_mem":
                            # Leaky EMA probe (original design)
                            if probe_ema is None:
                                probe_ema = p_loss
                            spike = (p_loss - probe_ema) > probe_delta
                            probe_ema = 0.9 * probe_ema + 0.1 * p_loss
                        else:
                            # Relative reference reset probe (joint design)
                            if task_base_probe_loss is None:
                                task_base_probe_loss = p_loss
                            spike = (p_loss - task_base_probe_loss) > probe_delta

                        do_sleep = False
                        if spike:
                            # Stage 2: gradient conflict check
                            model.zero_grad()
                            la = F.cross_entropy(model(x), y)
                            lb = F.cross_entropy(model(mx), my)
                            cos = final_layer_grad_cosine(model, la, lb)
                            model.zero_grad()
                            gcheck_fwd += bs + mbs
                            gcheck_bwd += bs + mbs
                            if cos < -grad_conflict_thresh:
                                do_sleep = True

                        if do_sleep:
                            sleep_bursts += 1
                            prev_bl = None
                            for _b in range(max_burst_steps):
                                bx, by, _ = buf.sample(replay_batch_size)
                                bbs = bx.size(0)
                                optimizer.zero_grad()

                                if method == "two_stage_mem":
                                    # Memory-only burst
                                    bl = F.cross_entropy(model(bx), by)
                                    replay_fwd_c += bbs
                                    replay_bwd_c += bbs
                                else:
                                    # Joint consolidation burst (mix current task trace + memory)
                                    cx = torch.cat([x[:min(len(x), len(bx))], bx])
                                    cy = torch.cat([y[:min(len(y), len(by))], by])
                                    bl = F.cross_entropy(model(cx), cy)
                                    replay_fwd_c += cx.size(0)
                                    replay_bwd_c += cx.size(0)

                                bl.backward()
                                optimizer.step()
                                replay_used += bbs

                                cur = bl.item()
                                if prev_bl is not None and abs(prev_bl - cur) < flat_eps:
                                    break
                                prev_bl = cur

                            if method == "two_stage_joint":
                                with torch.no_grad():
                                    task_base_probe_loss = F.cross_entropy(model(mx), my).item()

                else:
                    raise ValueError(method)

        acc_mat[tid] = evaluate_tasks(model, test_loaders, device)

    wall = time.perf_counter() - t0

    total_fwd_s = train_fwd + probe_fwd + gcheck_fwd + replay_fwd_c
    total_bwd_s = train_bwd + gcheck_bwd + replay_bwd_c
    total_flops = fwd_flops * total_fwd_s + 2.0 * fwd_flops * total_bwd_s
    mon_flops = (
        fwd_flops * probe_fwd
        + fwd_flops * gcheck_fwd
        + 2.0 * fwd_flops * gcheck_bwd
    )

    m = compute_metrics(acc_mat)
    m.update(
        {
            "replay_examples_used": replay_used,
            "trigger_checks": trigger_checks,
            "sleep_bursts": sleep_bursts,
            "total_steps": step,
            "wall_time_s": wall,
            "fwd_flops_per_sample": fwd_flops,
            "total_flops": total_flops,
            "monitoring_flops": mon_flops,
        }
    )
    return m


def statistical_comparison(methods_data: dict, baseline: str = "er") -> dict:
    if not HAS_SCIPY:
        return {"error": "scipy not installed"}
    if baseline not in methods_data:
        return {"error": f"baseline '{baseline}' not in results"}

    base_seeds = methods_data[baseline]["per_seed"]
    seed_keys = sorted(base_seeds.keys())
    base_accs = [base_seeds[s]["final_average_accuracy"] for s in seed_keys]

    out = {}
    for mname, mdata in methods_data.items():
        if mname == baseline:
            continue
        ms = mdata["per_seed"]
        m_accs = [ms[s]["final_average_accuracy"] for s in seed_keys]
        diffs = [a - b for a, b in zip(m_accs, base_accs)]
        d_mean = float(np.mean(diffs))
        d_std = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0

        t_stat, t_p = scipy_stats.ttest_rel(m_accs, base_accs)
        try:
            w_stat, w_p = scipy_stats.wilcoxon(diffs)
        except ValueError:
            w_stat, w_p = float("nan"), float("nan")

        cd = d_mean / d_std if d_std > 1e-12 else float("inf")

        out[f"{mname}_vs_{baseline}"] = {
            "paired_t_stat": float(t_stat),
            "paired_t_p": float(t_p),
            "wilcoxon_w": None if np.isnan(w_stat) else float(w_stat),
            "wilcoxon_p": None if np.isnan(w_p) else float(w_p),
            "cohens_d": float(cd),
            "mean_diff": float(d_mean),
            "std_diff": d_std,
        }
    return out


def plot_comparison(summary: dict, out_path: str) -> None:
    if not HAS_MATPLOTLIB:
        return
    md = summary["methods"]
    methods = list(md.keys())
    accs = [md[m]["final_accuracy_mean_pct"] for m in methods]
    acc_e = [md[m]["final_accuracy_std_pct"] for m in methods]
    fgts = [md[m]["forgetting_mean_pp"] for m in methods]
    fgt_e = [md[m]["forgetting_std_pp"] for m in methods]
    gflops = [md[m].get("total_flops_mean", 0) / 1e9 for m in methods]

    colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf"]
    labels = [m.replace("_", "\n") for m in methods]
    xs = range(len(methods))

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    axes[0].bar(xs, accs, yerr=acc_e, capsize=5, color=colors[: len(methods)])
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Final Average Accuracy (%)")
    axes[0].set_title("Final Accuracy (Higher is Better)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(xs, fgts, yerr=fgt_e, capsize=5, color=colors[: len(methods)])
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Average Forgetting (pp)")
    axes[1].set_title("Average Forgetting (Lower is Better)")
    axes[1].grid(axis="y", alpha=0.3)

    for i, m in enumerate(methods):
        axes[2].scatter(gflops[i], accs[i], s=120, c=colors[i], label=m, zorder=5)
        axes[2].errorbar(
            gflops[i], accs[i], yerr=acc_e[i], fmt="none", c=colors[i], capsize=3
        )
    axes[2].set_xlabel("Total GFLOPs")
    axes[2].set_ylabel("Final Average Accuracy (%)")
    axes[2].set_title("Accuracy vs Compute (Pareto Frontier)")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=0.3)

    plt.suptitle(
        f"{summary['config']['dataset'].upper()} / {summary['config']['arch']} / "
        f"buf={summary['config']['buffer_size']} / {summary['config']['epochs']} epochs (5 Seeds: 42–46)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {out_path}")


def env_metadata() -> dict:
    info: dict[str, Any] = {
        "pytorch": torch.__version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda or "n/a"
    try:
        info["git_commit"] = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        pass
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5 CL Controlled Benchmark")
    ap.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    ap.add_argument("--arch", choices=["mlp", "resnet18"], default="mlp")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--num-tasks", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--replay-batch-size", type=int, default=32)
    ap.add_argument("--buffer-size", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--derpp-alpha", type=float, default=0.5)
    ap.add_argument("--derpp-beta", type=float, default=0.5)
    ap.add_argument("--gate-interval", type=int, default=10)
    ap.add_argument("--probe-delta", type=float, default=0.05)
    ap.add_argument("--grad-conflict-thresh", type=float, default=-0.05)
    ap.add_argument("--max-burst-steps", type=int, default=12)
    ap.add_argument("--flat-eps", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--methods", nargs="+", default=list(METHODS_ALL))
    ap.add_argument("--out", default="artifacts/phase_05_comparison.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Config: {args.dataset}/{args.arch} epochs={args.epochs} buf={args.buffer_size} lr={args.lr} seeds={args.seeds}")

    common = dict(
        dataset=args.dataset,
        arch=args.arch,
        data_dir=args.data_dir,
        num_tasks=args.num_tasks,
        epochs=args.epochs,
        batch_size=args.batch_size,
        replay_batch_size=args.replay_batch_size,
        buffer_size=args.buffer_size,
        lr=args.lr,
        derpp_alpha=args.derpp_alpha,
        derpp_beta=args.derpp_beta,
        gate_interval=args.gate_interval,
        probe_delta=args.probe_delta,
        grad_conflict_thresh=args.grad_conflict_thresh,
        max_burst_steps=args.max_burst_steps,
        flat_eps=args.flat_eps,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "config": vars(args),
        "environment": env_metadata(),
        "methods": {},
    }

    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            if "methods" in prev:
                summary["methods"] = prev["methods"]
                print(f"Loaded existing completed methods from {out_path}: {list(summary['methods'].keys())}")
        except Exception as e:
            print(f"Notice: Could not load existing results ({e})")
    total_runs = len(args.methods) * len(args.seeds)
    ri = 0

    for method in args.methods:
        if method in summary["methods"] and all(
            str(s) in summary["methods"][method]["per_seed"] for s in args.seeds
        ):
            print(f"\nSkipping already completed method: {method}")
            ri += len(args.seeds)
            continue

        print(f"\n{'='*70}")
        print(f"Method: {method}")
        print(f"{'='*70}")
        seeds_data: dict[str, Any] = {}
        for s in args.seeds:
            ri += 1
            print(f"  [{ri:2d}/{total_runs}] seed={s} ...", end=" ", flush=True)
            r = run_single_seed(method=method, seed=s, device=device, **common)
            seeds_data[str(s)] = r
            print(
                f"acc={r['final_average_accuracy']*100:6.2f}% | "
                f"fgt={r['average_forgetting']*100:6.2f}pp | "
                f"replay={r['replay_examples_used']:6d} | "
                f"t={r['wall_time_s']:5.1f}s"
            )

        accs = [v["final_average_accuracy"] * 100 for v in seeds_data.values()]
        fgts = [v["average_forgetting"] * 100 for v in seeds_data.values()]
        reps = [v["replay_examples_used"] for v in seeds_data.values()]
        wts = [v["wall_time_s"] for v in seeds_data.values()]
        flps = [v["total_flops"] for v in seeds_data.values()]

        n = len(accs)
        summary["methods"][method] = {
            "final_accuracy_mean_pct": float(np.mean(accs)),
            "final_accuracy_std_pct": float(np.std(accs, ddof=1)) if n > 1 else 0.0,
            "forgetting_mean_pp": float(np.mean(fgts)),
            "forgetting_std_pp": float(np.std(fgts, ddof=1)) if n > 1 else 0.0,
            "replay_examples_mean": float(np.mean(reps)),
            "replay_examples_std": float(np.std(reps, ddof=1)) if n > 1 else 0.0,
            "wall_time_mean_s": float(np.mean(wts)),
            "total_flops_mean": float(np.mean(flps)),
            "total_flops_std": float(np.std(flps, ddof=1)) if n > 1 else 0.0,
            "per_seed": seeds_data,
        }
        out_path.write_text(json.dumps(summary, indent=2) + "\n")

    hdr = f"{args.dataset.upper()} / {args.arch} / {args.epochs} ep / buf={args.buffer_size}"
    print(f"\n{'='*105}")
    print(f"  FINAL BENCHMARK RESULTS: {hdr}")
    print(f"{'='*105}")
    print(f"{'Method':18s} | {'Accuracy':>17s} | {'Forgetting':>17s} | {'Replay Ex':>11s} | {'Time':>7s} | {'GFLOPs':>8s}")
    print("-" * 105)
    for m in args.methods:
        d = summary["methods"][m]
        print(
            f"{m:18s} | {d['final_accuracy_mean_pct']:6.2f}% ± {d['final_accuracy_std_pct']:5.2f} | "
            f"{d['forgetting_mean_pp']:6.2f} ± {d['forgetting_std_pp']:5.2f} pp | "
            f"{d['replay_examples_mean']:11.0f} | "
            f"{d['wall_time_mean_s']:6.1f}s | "
            f"{d['total_flops_mean']/1e9:8.2f}"
        )

    if HAS_SCIPY and len(args.seeds) >= 3:
        for ref_m in ["er", "derpp"]:
            if ref_m not in summary["methods"]:
                continue
            print(f"\n{'='*105}")
            print(f"  PAIRED STATISTICAL TESTS vs {ref_m.upper()} (Seeds {args.seeds})")
            print(f"{'='*105}")
            stats = statistical_comparison(summary["methods"], ref_m)
            summary[f"statistical_tests_vs_{ref_m}"] = stats
            for k, v in stats.items():
                if not isinstance(v, dict):
                    continue
                sig = (
                    "***" if v["paired_t_p"] < 0.001 else
                    "**"  if v["paired_t_p"] < 0.01 else
                    "*"   if v["paired_t_p"] < 0.05 else "ns"
                )
                print(
                    f"  {k:35s} | Δ={v['mean_diff']*100:+7.2f}% | "
                    f"t={v['paired_t_stat']:+7.3f} | p={v['paired_t_p']:.4f} {sig:>3s} | "
                    f"d={v['cohens_d']:+.2f}"
                )

    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved JSON report: {out_path}")

    if HAS_MATPLOTLIB:
        plot_path = str(out_path).replace(".json", ".png")
        plot_comparison(summary, plot_path)

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
