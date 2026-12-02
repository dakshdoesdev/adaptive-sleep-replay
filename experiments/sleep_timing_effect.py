"""Estimate the equal-dose causal contrast: replay now versus after k wake updates."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .forgetting_prediction import evaluation, preserve_rng, windows
from .replay_quota import TaskMemory, build_model, clock, data, set_seed, window_bounds
from .replay_utility import diagnostic_batch, select_checkpoints, split_indices, step


def sleep_advantage(now, delayed, penalty):
    """Positive old advantage or negative current penalty favors earlier replay."""
    old = delayed["old_loss"] - now["old_loss"]
    current_cost = now["current_loss"] - delayed["current_loss"]
    result = {"old_loss_advantage": old, "current_loss_cost": current_cost,
              "net": old - penalty * current_cost}
    for part in ("within_group_ce", "between_group_ce"):
        if f"old_{part}" in now and f"old_{part}" in delayed:
            a = delayed[f"old_{part}"] - now[f"old_{part}"]
            b = now[f"current_{part}"] - delayed[f"current_{part}"]
            result.update({f"old_{part}_advantage": a, f"current_{part}_cost": b,
                           f"net_{part}": a - penalty * b})
    return result


def ce_parts(logits, targets, lo, hi):
    """Exact CE split for labels in [lo, hi); no task mask in total CE."""
    group = logits[:, lo:hi]
    complement = torch.cat((logits[:, :lo], logits[:, hi:]), dim=1)
    # CE = log Z_all - z_y = (log Z_group - z_y) + log(1 + Z_complement/Z_group).
    within = F.cross_entropy(group, targets - lo)
    between = F.softplus(complement.logsumexp(1) - group.logsumexp(1)).mean()
    return within, between


def heldout_losses(model, old, current, task):
    with evaluation(model), torch.no_grad():
        result = {}
        for name, (x, y), lo, hi in (
                ("old", old, 0, 2 * task), ("current", current, 2 * task, 2 * task + 2)):
            within, between = ce_parts(model(x).float(), y, lo, hi)
            result.update({f"{name}_loss": float(within + between),
                           f"{name}_within_group_ce": float(within),
                           f"{name}_between_group_ce": float(between)})
        return result


def path_advantage(now, delayed, penalty):
    """Time-normalized trapezoidal contrast across aligned wake steps 0..H."""
    if len(now) != len(delayed) or len(now) < 2:
        raise ValueError("paths must share a nontrivial common horizon")
    deltas = [sleep_advantage(a, b, penalty) for a, b in zip(now, delayed)]
    return {k: sum((a[k] + b[k]) / 2 for a, b in zip(deltas, deltas[1:])) / (len(deltas) - 1)
            for k in deltas[0]}


def paired_timing(model, optimizer, replay, future, task, old_holdout, current_holdout,
                  *, delay, penalty, replay_seed):
    """Audit the same wake RNG tape, replay RNG tape, data and dose in both arms."""
    if not 0 <= delay <= len(future) or not future:
        raise ValueError("require a positive horizon and 0 <= delay <= horizon")
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    arms = {}
    for name, at in (("now", 0), ("delayed", delay)):
        with preserve_rng():
            branch = copy.deepcopy(model)
            branch_opt = type(optimizer)(branch.parameters(), **optimizer.defaults)
            branch_opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            trace = []
            for s in range(len(future) + 1):
                if s:
                    step(branch, branch_opt, future[s - 1], task)
                if s == at:
                    # Dedicated RNG tape at the replay event, independent of how
                    # far each branch has advanced through the wake RNG stream.
                    with preserve_rng():
                        random.seed(replay_seed)
                        np.random.seed(replay_seed % (2 ** 32))
                        torch.manual_seed(replay_seed)
                        step(branch, branch_opt, replay, task, ace=False)
                # For non-deterministic model forwards, readouts cannot use up
                # RNG draws that subsequent wake operations would otherwise see.
                with preserve_rng():
                    trace.append(heldout_losses(branch, old_holdout, current_holdout, task))
            arms[name] = {"replay_after_future_wakes": at, "trace": trace,
                          "wake_steps": len(future), "wake_examples": sum(len(y) for _, y in future),
                          "replay_steps": 1, "replay_examples": len(replay[1])}
    now, delayed = (arms[k]["trace"] for k in ("now", "delayed"))
    return {"arms": arms, "delay": delay, "horizon": len(future),
            "endpoint": sleep_advantage(now[-1], delayed[-1], penalty),
            "path_average": path_advantage(now, delayed, penalty)}


def replay_fingerprint(batch):
    h = hashlib.sha256()
    for x in batch:
        x = x.detach().cpu().contiguous()
        h.update(repr((str(x.dtype), tuple(x.shape))).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def summarize(records):
    report = {"pairs": len(records)}
    for endpoint in ("endpoint", "path_average"):
        values = [r["effect"][endpoint] for r in records]
        report[endpoint] = None if not values else {
            "mean": {k: statistics.fmean(v[k] for v in values) for k in values[0]},
            "median_net": statistics.median(v["net"] for v in values),
            "net_positive_n": sum(v["net"] > 0 for v in values),
            "old_improves_without_current_cost_n": sum(
                v["old_loss_advantage"] > 0 and v["current_loss_cost"] <= 0 for v in values),
        }
    return report


def run(args):
    set_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no fallback")
    dataset, labels, _, _ = data(SimpleNamespace(**vars(args), eval_split="development"))
    train_ids, held = split_indices(labels, args.synthetic)
    if set(train_ids).intersection(itertools.chain.from_iterable(held)):
        raise RuntimeError("diagnostic holdout leak")
    grid = list(range(0, args.steps_per_task, args.candidate_every))
    if not 1 <= args.quota <= len(grid):
        raise ValueError("periodic quota exceeds candidate count")
    model = build_model(args.arch, "cifar10", 10).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    memory = TaskMemory(args.buffer_size, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    records, choices = [], {}
    counts = {"master_wakes": 0, "master_replays": 0, "pairs": 0}
    start = clock(device)
    with (args.out / "records.jsonl").open("x") as fout:
        for task in range(args.tasks):
            indices = [i for i in train_ids if labels[i] // 2 == task]
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices),
                batch_size=args.batch_size, shuffle=True, drop_last=True,
                generator=torch.Generator().manual_seed(args.seed * 101 + task))
            if len(loader) < args.steps_per_task:
                raise ValueError("too few complete wake minibatches")
            selected = (select_checkpoints(args.steps_per_task, args.candidate_every,
                        args.horizon, args.checkpoints, args.seed, task) if task else [])
            choices[str(task)] = selected
            selected = set(selected)
            periodic = ({grid[(lo + hi - 1) // 2]: i for i, (lo, hi) in
                        enumerate(window_bounds(len(grid), args.quota))} if task else {})
            if task:
                old_ids = [i for c in range(2 * task) for i in held[c][:args.diagnostic_per_class]]
                current_ids = [i for c in range(2 * task, 2 * task + 2)
                               for i in held[c][:args.diagnostic_per_class]]
                old_holdout = diagnostic_batch(dataset, old_ids, device)
                current_holdout = diagnostic_batch(dataset, current_ids, device)
            for i, (batch, future) in enumerate(windows(itertools.islice(loader, args.steps_per_task),
                                                        args.horizon)):
                step(model, optimizer, tuple(t.to(device) for t in batch), task)
                counts["master_wakes"] += 1
                if i in selected:
                    seed = args.seed * 233327 + task * 809 + i * 37 + 31
                    replay = memory.old(task, args.replay_size, random.Random(seed), device)
                    aligned = tuple(tuple(t.to(device) for t in b) for b in future)
                    effect = paired_timing(model, optimizer, replay, aligned, task, old_holdout,
                                           current_holdout, delay=args.delay,
                                           penalty=args.utility_penalty, replay_seed=seed)
                    record = {"seed": args.seed, "task": task, "task_step": i,
                              "replay_sha256": replay_fingerprint(replay), "effect": effect}
                    fout.write(json.dumps(record, allow_nan=False) + "\n")
                    fout.flush()
                    records.append(record)
                    counts["pairs"] += 1
                if i in periodic:
                    seed = args.seed * 90001 + task * 5003 + periodic[i] * 37 + 23
                    replay = memory.old(task, args.replay_size, random.Random(seed), device)
                    step(model, optimizer, replay, task, ace=False)
                    counts["master_replays"] += 1
                memory.admit(*batch)
    counts["branch_replay_steps_per_arm"] = len(records)
    counts["branch_wake_steps_per_arm"] = args.horizon * len(records)
    deps = ("sleep_timing_effect.py", "replay_utility.py", "replay_quota.py",
            "forgetting_prediction.py", "compare_two_stage_consolidation.py")
    summary = {"protocol": "sleep-now-vs-delay-v1", "status": "COMPLETE",
               "seed": args.seed, "smoke_only": args.synthetic or args.steps_per_task < 20,
               "official_test_loaded": False, "elapsed_seconds": clock(device) - start,
               "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
               "torch": str(torch.__version__), "source_sha256": {
                   f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in deps},
               "config": {k: v for k, v in vars(args).items() if k not in {"data_dir", "out"}},
               "counts": counts, "checkpoints_precomputed": choices,
               "development_partition_sha256": hashlib.sha256(json.dumps(held).encode()).hexdigest(),
               "scope": ("Endpoint matches total replay and wake dose; path contrast includes the "
                         "equal-final-dose policies' temporarily unequal dose until delayed replay."),
               "inference": "Descriptive only; checkpoints share training trajectories.",
               "pooled": summarize(records),
               "by_task": {str(t): summarize([r for r in records if r["task"] == t])
                           for t in range(1, args.tasks)}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(counts), flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--device", default="cpu")
    p.add_argument("--arch", choices=["mlp", "resnet18"], default="resnet18")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tasks", type=int, default=5)
    p.add_argument("--steps-per-task", type=int, default=148)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--candidate-every", type=int, default=4)
    p.add_argument("--checkpoints", type=int, default=8)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--delay", type=int, default=4)
    p.add_argument("--quota", type=int, default=12)
    p.add_argument("--buffer-size", type=int, default=500)
    p.add_argument("--replay-size", type=int, default=32)
    p.add_argument("--diagnostic-per-class", type=int, default=16)
    p.add_argument("--lr", type=float, default=.03)
    p.add_argument("--momentum", type=float, default=0.)
    p.add_argument("--utility-penalty", type=float, default=1.)
    a = p.parse_args(argv)
    if not (2 <= a.tasks <= 5 and 1 <= a.delay <= a.horizon < a.steps_per_task
            and a.candidate_every >= 1 and a.checkpoints >= 1 and a.batch_size >= 2
            and a.replay_size >= 2 and a.buffer_size % 10 == 0 and a.buffer_size >= 10
            and 1 <= a.diagnostic_per_class <= (8 if a.synthetic else 250)
            and math.isfinite(a.lr) and a.lr > 0 and 0 <= a.momentum < 1
            and math.isfinite(a.utility_penalty) and a.utility_penalty >= 0):
        p.error("invalid audit configuration")
    return run(a)


if __name__ == "__main__":
    main()
