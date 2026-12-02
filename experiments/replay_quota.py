"""Phase 9B: exact-quota timing controls for class-incremental replay."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, transforms

try:
    from .compare_two_stage_consolidation import build_model, set_seed
except ImportError:
    from compare_two_stage_consolidation import build_model, set_seed

METHODS = ("periodic", "random", "adaptive", "adaptive_zero_penalty")


def window_bounds(slots, quota):
    """Partition the known candidate grid into quota disjoint strata."""
    if not 1 <= quota <= slots:
        raise ValueError("need 1 <= quota <= number of available candidate slots")
    return [(i * slots // quota, (i + 1) * slots // quota) for i in range(quota)]


def choose_adaptive(score, history, remaining, warmup=3):
    """Return decision and reason; no future score may be used."""
    if remaining == 1:
        return True, "forced"
    if len(history) < warmup:
        # At cold start use the lower midpoint rather than favoring the tail.
        return False, "warmup"
    threshold = float(np.quantile(history, 1.0 - 1.0 / remaining))
    # Ties defer rather than spending budget arbitrarily early.
    return score > threshold, "risk"


class TaskMemory:
    """Fixed storage, with independent per-class reservoir RNG streams."""
    def __init__(self, capacity, seed):
        self.cap = capacity // 10
        self.rows = [[] for _ in range(10)]
        self.seen = [0] * 10
        self.rng = [random.Random(seed * 101 + 29 * c + 13) for c in range(10)]

    def admit(self, x, y):
        for image, label in zip(x, y.tolist()):
            self.seen[label] += 1
            row = self.rows[label]
            idx = len(row) if len(row) < self.cap else self.rng[label].randrange(self.seen[label])
            if idx < self.cap:
                value = image.detach().cpu().clone()
                if idx == len(row):
                    row.append(value)
                else:
                    row[idx] = value

    def old(self, task, n, rng, device):
        eligible = [(label, i) for label in range(2 * task) for i in range(len(self.rows[label]))]
        if len(eligible) < n:
            raise ValueError(f"task {task}: old pool {len(eligible)} smaller than requested batch {n}")
        keys = rng.sample(eligible, n)
        return (torch.stack([self.rows[c][i] for c, i in keys]).to(device),
                torch.tensor([c for c, _ in keys], device=device, dtype=torch.long))


def head_gradients(model, head, batch):
    """Exact CE gradient in classifier subspace, with no backbone backward."""
    saved_mode = [(m, m.training) for m in model.modules()]
    features = []
    handle = head.register_forward_pre_hook(lambda _m, args: features.append(args[0].detach()))
    try:
        model.eval()
        with torch.no_grad():
            model(batch[0])
    finally:
        handle.remove()
        for module, training in saved_mode:
            module.training = training
    with torch.enable_grad():
        logits = head(features[0])
        loss = F.cross_entropy(logits, batch[1])
        return tuple(g.detach() for g in torch.autograd.grad(loss, tuple(head.parameters())))


def score_replay(probe_grad, wake_grad, penalty):
    """Head-only surrogate, not observed causal utility or replay benefit."""
    gg = sum((g * g).sum() for g in probe_grad)
    ww = sum((g * g).sum() for g in wake_grad)
    gw = sum((g * w).sum() for g, w in zip(probe_grad, wake_grad))
    gnorm, wnorm = gg.sqrt(), ww.sqrt()
    # Predicted old improvement scaled by head-gradient norm; current harm is
    # positive only for conflicting directions and divided by wake grad norm.
    return float((gnorm + penalty * torch.minimum(gw, torch.zeros_like(gw))
                  / wnorm.clamp_min(1e-12)).item())


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def data(args):
    if args.synthetic:
        rng = torch.Generator().manual_seed(args.seed)
        def make(n):
            y = torch.arange(10).repeat_interleave(n)
            x = torch.randn(len(y), 3, 32, 32, generator=rng) * 0.3
            x[:, 0, :4, :4] += (y / 10)[:, None, None]
            return torch.utils.data.TensorDataset(x, y), y.numpy()
        return *make(64), *make(20)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
        (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
    train = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transform)
    if args.eval_split == "official":
        test = datasets.CIFAR10(args.data_dir, train=False, download=False, transform=transform)
        return train, np.asarray(train.targets), test, np.asarray(test.targets)
    return train, np.asarray(train.targets), None, None


@torch.no_grad()
def evaluate(model, test_loaders, device):
    model.eval()
    accuracy = []
    for loader in test_loaders:
        hits, count = 0, 0
        for x, y in loader:
            hits += int((model(x.to(device)).argmax(dim=1) == y.to(device)).sum().item())
            count += len(y)
        accuracy.append(hits / count)
    return accuracy


def train_arm(args, method, train, train_y, test_loaders, steps, device):
    set_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = build_model(args.arch, "cifar10", 10).to(device)
    head = next(m for m in reversed(list(model.modules())) if isinstance(m, nn.Linear))
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    memory = TaskMemory(args.buffer_size, args.seed)
    wake_samples = replay_samples = replay_steps = probe_samples = probe_calls = 0
    monitor_seconds = train_seconds = 0.0
    acc_rows, task_records = [], []
    for task in range(args.tasks):
        idx = np.flatnonzero((train_y // 2) == task).tolist()
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train, idx),
                     batch_size=args.batch_size, shuffle=True, drop_last=True,
                     generator=torch.Generator().manual_seed(args.seed * 101 + task))
        grid = list(range(0, steps, args.candidate_every))
        bounds = window_bounds(len(grid), args.quota) if task else []
        slot_info = {slot: (band, lo, hi) for band, (lo, hi) in enumerate(bounds)
                     for slot in range(lo, hi)}
        candidates = {step: slot for slot, step in enumerate(grid)} if task else {}
        rng = random.Random(args.seed * 173 + task)
        fixed = {i: ((lo + hi - 1) // 2 if method == "periodic" else rng.randrange(lo, hi))
                 for i, (lo, hi) in enumerate(bounds)}
        history = deque(maxlen=args.history)
        selected = set()
        entries = []
        count = 0
        t0 = clock(device)
        for step, (x, y) in enumerate(loader):
            if step >= steps:
                break
            count += 1
            model.train()
            optimizer.zero_grad(set_to_none=True)
            x_device, y_device = x.to(device), y.to(device)
            logits = model(x_device)
            if task:
                # ACE-style current-task/as-yet-unseen class mask; same in all arms.
                logits = logits.masked_fill(
                    torch.arange(10, device=device) < 2 * task, torch.finfo(logits.dtype).min)
            F.cross_entropy(logits, y_device).backward()
            wake_samples += len(y)
            do_replay = False
            slot = candidates.get(step)
            if slot is not None:
                band, lo, hi = slot_info[slot]
                if method.startswith("adaptive") or args.match_monitor:
                    p0 = clock(device)
                    probe = memory.old(task, args.probe_size,
                                       random.Random(args.seed * 200003 + task * 4001 + slot), device)
                    pgrad = head_gradients(model, head, probe)
                    wgrad = tuple(p.grad.detach() for p in head.parameters())
                    score = score_replay(pgrad, wgrad,
                                         0.0 if method == "adaptive_zero_penalty" else args.penalty)
                    if not math.isfinite(score):
                        raise FloatingPointError("nonfinite timing score")
                    probe_samples += args.probe_size
                    probe_calls += 1
                    monitor_seconds += clock(device) - p0
                    if method.startswith("adaptive"):
                        do_replay, reason = choose_adaptive(score, history, hi - slot)
                        if reason == "warmup":
                            do_replay = slot == (lo + hi - 1) // 2
                        history.append(score)
                    else:
                        # Sham measurement: compute identical classifier probe work
                        # but never let its value control schedules.
                        reason = method
                        do_replay = slot == fixed[band]
                else:
                    score, reason = None, method
                    do_replay = slot == fixed[band]
                do_replay = do_replay and band not in selected
                entries.append({"step": step, "window": band, "score": score,
                                "replay": do_replay, "reason": reason})
                if do_replay:
                    selected.add(band)
            # One wake step must happen before any optional replay step.
            optimizer.step()
            if do_replay:
                # Fixed old pool and deterministic seed+task+window => identical
                # replay images, order and count across scheduling arms.
                bx, by = memory.old(task, args.replay_size, random.Random(
                    args.seed * 90001 + task * 5003 + band * 37 + 23), device)
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(model(bx), by).backward()
                optimizer.step()
                replay_steps += 1
                replay_samples += len(by)
            memory.admit(x, y)
        train_seconds += clock(device) - t0
        if count != steps or len(selected) != (args.quota if task else 0):
            raise RuntimeError("stream or quota violated")
        acc_rows.append(evaluate(model, test_loaders[:task + 1], device))
        task_records.append({"task": task, "decisions": entries, "replays": len(selected)})
    final = acc_rows[-1]
    forgetting = [max(row[i] for row in acc_rows[i:-1]) - final[i]
                  for i in range(args.tasks - 1)]
    return {"method": method, "wake_samples": wake_samples, "replay_samples": replay_samples,
            "replay_steps": replay_steps, "monitor_probe_samples": probe_samples,
            "monitor_probe_calls": probe_calls, "monitor_seconds": monitor_seconds,
            "train_seconds_including_monitor": train_seconds,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" else None,
            "memory_example_budget": sum(len(r) for r in memory.rows),
            "final_mean_accuracy": sum(final) / len(final),
            "mean_forgetting": sum(forgetting) / len(forgetting),
            "task_accuracy_matrix": acc_rows, "decisions": task_records}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--arch", choices=["mlp", "resnet18"], default="resnet18")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--match-monitor", action="store_true", help="compute but ignore identical probes in controls")
    p.add_argument("--eval-split", choices=["development", "official"], default="development")
    p.add_argument("--test-limit-per-task", type=int, default=0, help="bounded smoke evaluation only")
    p.add_argument("--tasks", type=int, default=5)
    p.add_argument("--steps-per-task", type=int, default=148)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-size", type=int, default=500)
    p.add_argument("--replay-size", type=int, default=32)
    p.add_argument("--probe-size", type=int, default=8)
    p.add_argument("--quota", type=int, default=12)
    p.add_argument("--candidate-every", type=int, default=4)
    p.add_argument("--history", type=int, default=32)
    p.add_argument("--penalty", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:3])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if not (2 <= args.tasks <= 5 and args.batch_size >= 2 and args.replay_size >= 2
            and args.probe_size >= 1 and args.buffer_size % 10 == 0
            and args.buffer_size >= 10 and args.steps_per_task >= 1 and args.candidate_every >= 1
            and args.history >= 3 and args.test_limit_per_task >= 0 and math.isfinite(args.lr) and args.lr > 0
            and math.isfinite(args.penalty) and args.penalty >= 0
            and len(set(args.methods)) == len(args.methods)):
        p.error("invalid stream, memory, or optimizer configuration")
    window_bounds(len(range(0, args.steps_per_task, args.candidate_every)), args.quota)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable; no automatic CPU fallback")
    if args.out.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.out}")
    args.out.mkdir(parents=True)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    train, train_y, test, test_y = data(args)
    if args.eval_split == "development" and not args.synthetic:
        # Seed-independent reserved train rows; never admitted to the stream.
        rng = np.random.default_rng(987143)
        holdout = np.concatenate([rng.permutation(np.flatnonzero(train_y == c))[:250] for c in range(10)])
        test, test_y = train, np.full_like(train_y, -10)
        test_y[holdout] = train_y[holdout]
        train_y = train_y.copy()
        train_y[holdout] = -10
    if any(int((train_y // 2 == t).sum()) // args.batch_size < args.steps_per_task
           for t in range(args.tasks)):
        p.error("steps per task exceed available complete minibatches")
    min_old = 2 * min(args.buffer_size // 10, (args.batch_size * args.steps_per_task) // 2)
    if max(args.probe_size, args.replay_size) > min_old:
        p.error("requested old batch exceeds maximum old-memory support")
    def test_indices(task):
        rng = np.random.default_rng(10007 + task)
        keys = rng.permutation(np.flatnonzero(test_y // 2 == task))
        return keys[:args.test_limit_per_task].tolist() if args.test_limit_per_task else keys.tolist()
    test_loaders = [torch.utils.data.DataLoader(torch.utils.data.Subset(test, test_indices(t)),
                    batch_size=64) for t in range(args.tasks)]
    result = {"smoke_only": bool(args.synthetic or args.test_limit_per_task), "protocol": "phase09b_replay_quota_v1", "dataset": "synthetic mechanics check"
              if args.synthetic else f"Split-CIFAR-10, nonaugmented, class-IL; {args.eval_split} split, unmasked logits",
              "config": vars(args) | {"out": str(args.out)},
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "base_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=False).stdout.strip() or os.environ.get("PHASE09B_BASE_COMMIT"),
              "torch": str(torch.__version__),
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
              "matching": ("Identical wake/replay example and model probe work counts; control probes are ignored; not timing-matched."
                           if args.match_monitor else
                           "Identical wake/replay examples and SGD steps; adaptive-only probe cost measured separately. Not FLOP-matched."),
              "arms": []}
    def write():
        tmp = args.out / "summary.tmp"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out / "summary.json")
    for method in args.methods:
        arm = train_arm(args, method, train, train_y, test_loaders, args.steps_per_task, device)
        result["arms"].append(arm)
        keys = ["wake_samples", "replay_samples", "replay_steps", "memory_example_budget"]
        if args.match_monitor:
            keys.extend(["monitor_probe_samples", "monitor_probe_calls"])
        result["observed_matching"] = {k: len({a[k] for a in result["arms"]}) == 1 for k in keys}
        if not all(result["observed_matching"].values()):
            raise RuntimeError("matched-exposure invariant violated")
        result["complete"] = len(result["arms"]) == len(args.methods)
        write()
        print(json.dumps({k: v for k, v in arm.items()
                          if k not in ("decisions", "task_accuracy_matrix")}), flush=True)
    return result


if __name__ == "__main__":
    main()
