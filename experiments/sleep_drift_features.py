"""Past-only, held-out drift features for matched-dose early-vs-delayed replay audits."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch

from .forgetting_prediction import evaluation, preserve_rng, windows
from .replay_quota import TaskMemory, build_model, clock, data, set_seed, window_bounds
from .replay_utility import diagnostic_batch, split_indices, step
from .sleep_timing_effect import ce_parts, paired_timing, replay_fingerprint, summarize


def feature_values(previous, now, i, steps, task, wake_count, last_replay):
    if i <= previous[0]:
        raise ValueError("the previous probe must strictly precede the candidate")
    _, within, between = previous
    dn, db = now[0] - within, now[1] - between
    return {"old_total_ce": sum(now), "old_total_drift": dn + db,
            "within_old_drift": dn, "old_group_competition_drift": db,
            "progress": i / (steps - 1), "task_stage": task,
            "wake_since_replay": wake_count - last_replay if last_replay >= 0 else wake_count,
            "no_replay_yet_global": int(last_replay < 0), "probe_lag": i - previous[0]}


def eligible_choices(grid, horizon, steps, count, seed, task):
    # Grid's first slot is reserved as a causal initial probe.
    usable = [i for i in grid[1:] if i + horizon < steps]
    if count > len(usable):
        raise ValueError("requested more checkpoints than eligible past-probed slots")
    return sorted(random.Random(seed * 10123 + task * 211 + 41).sample(usable, count))


def distinct_holdouts(held, old_classes, outcome_n, probe_n):
    outcome = tuple(i for c in range(old_classes) for i in held[c][:outcome_n])
    probe = tuple(i for c in range(old_classes) for i in held[c][outcome_n:outcome_n + probe_n])
    if len(probe) != old_classes * probe_n or len(outcome) != old_classes * outcome_n:
        raise ValueError("too few reserved examples for exact nonoverlapping split")
    if set(outcome).intersection(probe):
        raise ValueError("probe/outcome overlap")
    return outcome, probe


def old_probe(model, batch, task):
    with evaluation(model), torch.no_grad():
        a, b = ce_parts(model(batch[0]).float(), batch[1], 0, 2 * task)
        return float(a), float(b)


def run(args):
    set_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no fallback")
    dataset, labels, _, _ = data(SimpleNamespace(**vars(args), eval_split="development"))
    train_ids, held = split_indices(labels, args.synthetic)
    if set(train_ids).intersection(itertools.chain.from_iterable(held)):
        raise RuntimeError("held-out examples entered training")
    model = build_model(args.arch, "cifar10", 10).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)
    memory = TaskMemory(args.buffer_size, args.seed)
    grid = list(range(0, args.steps_per_task, args.candidate_every))
    args.out.mkdir(parents=True, exist_ok=False)
    records, selected, probes = [], {}, {}
    counts = {"wake_updates": 0, "master_replay_updates": 0, "probe_calls": 0,
              "probe_examples": 0, "pairs": 0}
    start = clock(device)
    with (args.out / "records.jsonl.partial").open("x") as fout:
        last_replay_global = -1
        for task in range(args.tasks):
            indices = [i for i in train_ids if labels[i] // 2 == task]
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices),
                batch_size=args.batch_size, shuffle=True, drop_last=True,
                generator=torch.Generator().manual_seed(args.seed * 101 + task))
            if len(loader) < args.steps_per_task:
                raise ValueError("too few complete wake minibatches")
            periodic = {}
            chosen, previous = set(), None
            if task:
                selected[str(task)] = eligible_choices(grid, args.horizon, args.steps_per_task,
                                                        args.checkpoints, args.seed, task)
                chosen = set(selected[str(task)])
                probes[str(task)] = [i for i in grid if i <= max(chosen)]
                periodic = {grid[(lo + hi - 1) // 2]: j for j, (lo, hi) in
                            enumerate(window_bounds(len(grid), args.quota))}
                old_idx, probe_idx = distinct_holdouts(held, 2 * task, args.outcome_n, args.probe_n)
                current_idx = tuple(i for c in range(2 * task, 2 * task + 2)
                                    for i in held[c][:args.outcome_n])
                old_batch = diagnostic_batch(dataset, old_idx, device)
                current_batch = diagnostic_batch(dataset, current_idx, device)
                probe_batch = diagnostic_batch(dataset, probe_idx, device)
            probe_slots = set(probes.get(str(task), []))
            for i, (batch, future) in enumerate(windows(itertools.islice(loader, args.steps_per_task),
                                                        args.horizon)):
                step(model, opt, tuple(x.to(device) for x in batch), task)
                counts["wake_updates"] += 1
                if i in probe_slots:
                    # Only the same train-derived probe at t and the last grid point enter features.
                    # Spacing and checkpoint draws are fixed before recording any losses.
                    with preserve_rng():
                        current_probe = old_probe(model, probe_batch, task)
                    counts["probe_calls"] += 1
                    counts["probe_examples"] += len(probe_batch[1])
                    if i in chosen:
                        features = feature_values(previous, current_probe, i, args.steps_per_task,
                                                  task, counts["wake_updates"], last_replay_global)
                        seed = args.seed * 233327 + task * 809 + i * 37 + 31
                        replay = memory.old(task, args.replay_size, random.Random(seed), device)
                        aligned = tuple(tuple(x.to(device) for x in b) for b in future)
                        effect = paired_timing(model, opt, replay, aligned, task, old_batch, current_batch,
                                               delay=args.delay, penalty=args.utility_penalty,
                                               replay_seed=seed)
                        row = {"seed": args.seed, "task": task, "task_step": i, "features": features,
                               "feature_probe_indices_sha256": digest(probe_idx),
                               "replay_sha256": replay_fingerprint(replay), "effect": effect}
                        fout.write(json.dumps(row, allow_nan=False) + "\n")
                        fout.flush()
                        records.append(row)
                        counts["pairs"] += 1
                    previous = (i, *current_probe)
                if i in periodic:
                    seed = args.seed * 90001 + task * 5003 + periodic[i] * 37 + 23
                    replay = memory.old(task, args.replay_size, random.Random(seed), device)
                    step(model, opt, replay, task, ace=False)
                    counts["master_replay_updates"] += 1
                    last_replay_global = counts["wake_updates"]
                memory.admit(*batch)
    paths = ("sleep_drift_features.py", "sleep_timing_effect.py", "replay_utility.py",
             "replay_quota.py", "forgetting_prediction.py", "compare_two_stage_consolidation.py")
    summary = {"protocol": "phase10d-past-probed-sleep-timing-v1", "status": "COMPLETE",
               "seed": args.seed, "smoke_only": args.synthetic or args.steps_per_task < 20,
               "official_test_loaded": False, "device": torch.cuda.get_device_name(device)
               if device.type == "cuda" else str(device), "torch": str(torch.__version__),
               "source_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                 for f in paths},
               "partition_sha256": digest(held), "config": {k: v for k, v in vars(args).items()
                                                            if k not in {"data_dir", "out"}},
               "checkpoints_precomputed": selected, "causal_probe_slots": probes, "counts": counts,
               "feature_scope": ("The old group competition term is old-vs-all-other outputs, "
                                 "including future logits. Probes/forks precede any scheduled master replay "
                                 "at the same slot. Wake-age since last global replay is right-censored "
                                 "at stream start, flagged separately."),
               "elapsed_seconds": clock(device) - start, "pooled": summarize(records)}
    (args.out / "records.jsonl.partial").replace(args.out / "records.jsonl")
    tmp_summary = args.out / "summary.json.partial"
    tmp_summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp_summary.replace(args.out / "summary.json")
    print(json.dumps(counts), flush=True)
    return summary


def digest(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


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
    p.add_argument("--probe-n", type=int, default=4, help="fixed old probe examples per old class")
    p.add_argument("--outcome-n", type=int, default=16, help="fixed outcome examples per class")
    p.add_argument("--lr", type=float, default=.03)
    p.add_argument("--utility-penalty", type=float, default=1.)
    a = p.parse_args(argv)
    if not (2 <= a.tasks <= 5 and 1 <= a.delay <= a.horizon < a.steps_per_task
            and a.candidate_every >= 1 and a.checkpoints >= 1 and a.batch_size >= 2
            and a.replay_size >= 2 and a.buffer_size % 10 == 0 and a.buffer_size >= 10
            and min(a.probe_n, a.outcome_n) >= 1
            and a.probe_n + a.outcome_n <= (8 if a.synthetic else 250)
            and math.isfinite(a.lr) and a.lr > 0
            and math.isfinite(a.utility_penalty) and a.utility_penalty >= 0):
        p.error("invalid audit configuration")
    return run(a)


if __name__ == "__main__":
    main()
