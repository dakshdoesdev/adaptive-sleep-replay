"""Phase 10: stronger CIFAR-10 class-incremental training calibration."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

from .replay_quota import build_model, clock, set_seed
from .replay_utility import split_indices

METHODS = ("joint", "er_ace", "periodic", "random", "old_loss")
MEAN, STD = (.4914, .4822, .4465), (.2470, .2435, .2616)


def partitions(data_dir):
    cifar = CIFAR10(data_dir, train=True, download=False)
    labels = np.asarray(cifar.targets)
    train, held = split_indices(labels, False)
    assert not set(train).intersection(i for rows in held for i in rows)
    return torch.from_numpy(cifar.data).permute(0, 3, 1, 2), torch.tensor(labels), train, held


def batch_order(ids, batch, epochs, rng, cap):
    return [rng.permutation(ids)[:len(ids) // batch * batch].reshape(-1, batch)[: cap or None]
            for _ in range(epochs)]


def slots_and_draws(steps, window, seed, task):
    # Caller pads/truncates to complete windows, ensuring equal wake and replay draws.
    if steps % window:
        raise ValueError("wake steps must be divisible by the replay window")
    rng = random.Random(seed * 1597 + 139 * task + 14)
    return [(i + (window-1)//2, i + rng.randrange(window))
            for i in range(0, steps, window)]


class BalancedMemory:
    def __init__(self, capacity, seed):
        self.class_capacity = capacity // 10
        self.seed = seed
        self.slots = {}
        self.seen = [0]*10
        self.rng = [random.Random(seed*7237+191*c) for c in range(10)]

    def admit(self, ids, images, labels, seen_ids):
        # Reservoir over unique examples observed in the live stream. A later
        # epoch does not give that old example an extra admission opportunity.
        for i, x, label in zip(ids, images, labels.tolist()):
            i = int(i)
            if i in seen_ids:
                continue
            seen_ids.add(i)
            self.seen[label] += 1
            pool = self.slots.setdefault(label, [])
            j = len(pool) if len(pool) < self.class_capacity else self.rng[label].randrange(self.seen[label])
            if j < self.class_capacity:
                stored = x.clone().contiguous()
                if j == len(pool):
                    pool.append(stored)
                else:
                    pool[j] = stored

    def draw(self, count, task, ordinal, device):
        """Precommit labels and sample indexes by ordinal independent of timing."""
        keys = sorted(c for c in self.slots if c < 2*task)
        if not keys:
            raise ValueError("replay cannot run without historical samples")
        rng = random.Random(self.seed * 11261 + 4099*task + 31*ordinal)
        label_order = keys[:]
        rng.shuffle(label_order)
        labels = [label_order[i % len(keys)] for i in range(count)]
        images = [self.slots[c][rng.randrange(len(self.slots[c]))] for c in labels]
        return torch.stack(images).to(device), torch.tensor(labels, device=device)

    def size(self):
        return sum(len(v) for v in self.slots.values())


class Preprocess:
    def __init__(self, device, seed, aug):
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.aug = aug

    def __call__(self, x, train=False, generator=None):
        x = x.float().div_(255)
        if train and self.aug:
            # Convnet channels-last for CUDA; vectorized crop/flip per image.
            rng = generator if generator is not None else self.generator
            n = len(x)
            spatial = torch.arange(32, device=x.device)
            axes = torch.randint(9, (n, 2), device=x.device, generator=rng)
            rr = axes[:, 0, None, None] + spatial[None, :, None]
            col = torch.where(torch.rand((n, 1), device=x.device, generator=rng) < .5,
                              (31-spatial)[None, :], spatial[None, :])
            cc = axes[:, 1, None, None] + col[:, None, :]
            x = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
            x = x[torch.arange(n, device=x.device)[:, None, None], rr, cc].permute(0, 3, 1, 2)
        return ((x-self.mean)/self.std).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def all_accuracy(model, xs, ys, indices, preprocess, device, amp):
    previous = model.training
    model.eval()
    per_task = []
    for rows in indices:
        correct = 0
        for batch in np.array_split(rows, max(1, math.ceil(len(rows)/128))):
            x, y = xs[batch].to(device), ys[batch].to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(preprocess(x))
            correct += int((out.argmax(1) == y).sum().item())
        per_task.append(correct / len(rows))
    model.train(previous)
    return per_task


@torch.no_grad()
def old_score(model, inputs, preprocess, amp):
    previous = model.training
    model.eval()
    x, y = inputs
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
        answer = F.cross_entropy(model(preprocess(x)), y)
    model.train(previous)
    return float(answer.item())


def lr_at(args, update, total):
    warm = min(args.warmup, max(1, total//10))
    if update < warm:
        return args.lr * (.15 + .85 * (update+1)/warm)
    progress = (update-warm) / max(total-warm-1, 1)
    return args.lr * (.02 + .98 * .5*(1+math.cos(math.pi*progress)))


def make_schedules(args, labels, train_ids):
    task_sets = [np.asarray([i for i in train_ids if labels[i]//2==t]) for t in range(args.tasks)]
    potential = len(task_sets[0])//args.batch_size
    per_epoch = min(potential, args.steps_per_epoch or potential)
    per_epoch -= per_epoch % args.window
    if not per_epoch:
        raise ValueError("configuration has no complete replay window in each epoch")
    tasks = [np.concatenate(batch_order(ids, args.batch_size, args.epochs,
                     np.random.default_rng(args.seed*1237+t), per_epoch))
             for t, ids in enumerate(task_sets)]
    # Use a joint reshuffle of exactly the same labeled sample multiplicities.
    joint = np.concatenate(tasks).reshape(-1)
    np.random.default_rng(args.seed*1237+153).shuffle(joint)
    return tasks, joint.reshape(len(tasks), len(tasks[0]), args.batch_size)


def train_arm(args, method, xs, ys, schedules, held, device):
    set_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    amp = device.type == "cuda" and not args.no_amp
    model = build_model("resnet18", "cifar10", 10).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9, weight_decay=5e-4,
                                nesterov=True, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=1024.)
    pre = Preprocess(device, args.seed*431+11, not args.no_aug)
    memory = BalancedMemory(args.buffer_size, args.seed)
    result = {"method": method, "wake_examples": 0, "replay_examples": 0,
              "replay_steps": 0, "wake_steps": 0, "monitor_calls": 0,
              "monitor_examples": 0, "monitor_seconds": 0., "training_seconds": 0.,
              "task_accuracy_matrix": [], "task_counts": [], "skipped_updates": 0}
    for task, batches in enumerate(schedules):
        update0 = clock(device)
        intervals = slots_and_draws(len(batches), args.window, args.seed, task)
        replay_rngs = [torch.Generator(device=device).manual_seed(
                     args.seed*10007+task*1409+j) for j in range(len(intervals))] if task else []
        memory_seen = set()
        window_selected = False
        learned_slots = []
        history = deque(maxlen=24)
        for s, ids in enumerate(batches):
            step = result["wake_steps"]
            if method == "joint":
                evaluations = held
            else:
                evaluations = held[:task+1]
            optimizer.param_groups[0]["lr"] = lr_at(args, s if method != "joint" else step,
                                                  len(batches) if method != "joint" else
                                                  len(schedules)*len(batches))
            raw_wake, wake_labels = xs[ids], ys[ids]
            x = pre(raw_wake.to(device), train=True)
            y = wake_labels.to(device)
            w = s // args.window
            should_replay = False
            if task and method != "joint":
                offset = s % args.window
                if not offset:
                    window_selected = False
                if method in ("periodic", "random", "old_loss"):
                    metric = None
                    if method == "old_loss" or args.match_probe:
                        stamp = clock(device)
                        metric = old_score(model, memory.draw(args.probe_size, task, -1, device), pre, amp)
                        result["monitor_calls"] += 1
                        result["monitor_examples"] += args.probe_size
                        result["monitor_seconds"] += clock(device)-stamp
                    if method == "periodic":
                        should_replay = s == intervals[w][0]
                    elif method == "random":
                        should_replay = s == intervals[w][1]
                    elif len(history) < 4:
                        should_replay = s == intervals[w][0]
                    else:
                        threshold = float(np.quantile(history, 1-1/(args.window-offset)))
                        should_replay = metric > threshold or offset == args.window-1
                    if method == "old_loss":
                        history.append(metric)
                    should_replay = should_replay and not window_selected
                    if should_replay:
                        window_selected = True
                        learned_slots.append(s)
                elif method == "er_ace":
                    should_replay = True
            n_replay = 0
            if should_replay:
                n_replay = args.replay_per_wake if method == "er_ace" else args.replay_per_wake*args.window
                # Same full precommitted replay content per window, including
                # continuous ER-ACE's slices; timing and grouping may differ.
                raw, yr = memory.draw(args.replay_per_wake*args.window, task, w, device)
                # Fix the augmentation stream per window regardless of policy timing.
                # ER-ACE obtains the same augmented old images sliced over wake steps.
                replay_rngs[w].manual_seed(args.seed*10007+task*1409+w)
                all_replay_x = pre(raw, train=True, generator=replay_rngs[w])
                if method == "er_ace":
                    k = (s % args.window) * n_replay
                    xr, yr = all_replay_x[k:k+n_replay], yr[k:k+n_replay]
                else:
                    xr = all_replay_x
                x = torch.cat((x, xr)).contiguous(memory_format=torch.channels_last)
                result["replay_steps"] += 1
                result["replay_examples"] += n_replay
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                wake = logits[:len(y)]
                if task and method != "joint":
                    mask = torch.arange(10, device=device) < 2*task
                    wake = wake.masked_fill(mask, torch.finfo(wake.dtype).min)
                loss = F.cross_entropy(wake, y)
                if n_replay:
                    loss = loss + args.replay_weight*(n_replay/len(y))*F.cross_entropy(logits[len(y):], yr)
            if not math.isfinite(float(loss.detach().item())):
                raise FloatingPointError(f"nonfinite loss in {method}, task {task}, step {s}")
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            result["skipped_updates"] += scaler.get_scale() < scale_before
            result["wake_examples"] += len(y)
            result["wake_steps"] += 1
            if method != "joint":
                memory.admit(ids, raw_wake, wake_labels, memory_seen)
        if task and method in ("periodic", "random", "old_loss") and len(learned_slots) != len(intervals):
            raise RuntimeError(f"quota violation: {method} at task {task}")
        result["training_seconds"] += clock(device)-update0
        accuracy = all_accuracy(model, xs, ys, evaluations, pre, device, amp)
        result["task_accuracy_matrix"].append(accuracy)
        result["task_counts"].append({"task": task, "wake_steps": len(batches),
                                      "replay_slots": learned_slots, "memory_size": memory.size()})
        print(json.dumps({"method":method, "task":task, "accuracy":sum(accuracy)/len(accuracy),
                          "elapsed_training_s":result["training_seconds"]}), flush=True)
    final = result["task_accuracy_matrix"][-1]
    result["final_class_il_accuracy"] = sum(final)/len(final)
    result["final_old_accuracy"] = sum(final[:-1])/len(final[:-1])
    result["final_last_task_accuracy"] = final[-1]
    result["mean_forgetting"] = (None if method == "joint" else
        sum(max(row[t] for row in result["task_accuracy_matrix"][t:-1])-final[t]
            for t in range(len(final)-1))/(len(final)-1))
    result["buffer_examples"] = memory.size()
    result["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["joint", "er_ace", "periodic"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tasks", type=int, default=5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--steps-per-epoch", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--replay-per-wake", type=int, default=16)
    p.add_argument("--buffer-size", type=int, default=1000)
    p.add_argument("--probe-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=.08)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--replay-weight", type=float, default=1.)
    p.add_argument("--holdout-limit", type=int, default=0)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--match-probe", action="store_true")
    args = p.parse_args(argv)
    nums = (args.epochs, args.batch_size, args.window, args.replay_per_wake, args.probe_size, args.warmup)
    if not (2 <= args.tasks <= 5 and all(x>0 for x in nums) and args.buffer_size >= 10
            and args.buffer_size%10 == 0 and math.isfinite(args.lr) and args.lr>0
            and math.isfinite(args.replay_weight) and args.replay_weight>0
            and args.steps_per_epoch >= 0 and args.holdout_limit >= 0
            and len(args.methods) == len(set(args.methods))):
        p.error("invalid configuration")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable; no fallback")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    start = time.time()
    xs, ys, train, held = partitions(args.data_dir)
    held = [np.asarray(v[:args.holdout_limit or None]) for v in held]
    evals = [np.concatenate(held[t*2:t*2+2]) for t in range(args.tasks)]
    tasks, joint = make_schedules(args, ys.numpy(), train)
    report = {"protocol": "phase10-strong-baseline-dev-v1", "official_test_loaded": False,
              "smoke_only": bool(args.holdout_limit or args.tasks<5),
              "classification": "Class-IL, global unmasked classifier argmax, no task labels supplied",
              "note": "Joint reference is not continual. Timing arms match examples and replay calls; continuous slices identical batches into more calls.",
              "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
              "torch": str(torch.__version__), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "config": {k:v for k,v in vars(args).items() if k not in ("data_dir","out")}, "arms": []}
    for method in args.methods:
        report["arms"].append(train_arm(args, method, xs, ys, joint if method=="joint" else tasks,
                                       evals, device))
        timing = [a for a in report["arms"] if a["method"] in ("periodic","random","old_loss")]
        continual = [a for a in report["arms"] if a["method"] != "joint"]
        def equal(arms, key):
            return len(set(a[key] for a in arms))<=1
        report["budget_checks"] = {"wake": equal(report["arms"],"wake_examples"),
            "continual_replay_examples":equal(continual,"replay_examples"),
            "continual_memory":equal(continual,"buffer_examples"),
            "timing_replay_steps":equal(timing,"replay_steps"),
            "timing_matched_monitor":equal(timing,"monitor_examples") if args.match_probe else None}
        if any(v is False for v in report["budget_checks"].values()):
            raise RuntimeError("budget invariant failed")
        report["complete"] = len(report["arms"]) == len(args.methods)
        report["elapsed_seconds"] = time.time()-start
        tmp = args.out/"summary.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        tmp.replace(args.out/"summary.json")
    return report


if __name__ == "__main__":
    main()
