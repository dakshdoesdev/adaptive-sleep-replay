"""Phase 9C: paired marginal utility of an additional replay update (offline)."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .forgetting_prediction import evaluation, preserve_rng, score_metrics, windows
    from .replay_quota import TaskMemory, build_model, clock, data, head_gradients, score_replay, set_seed, window_bounds
except ImportError:
    from forgetting_prediction import evaluation, preserve_rng, score_metrics, windows
    from replay_quota import TaskMemory, build_model, clock, data, head_gradients, score_replay, set_seed, window_bounds


def split_indices(labels, synthetic):
    """Reuse the untouched Phase 9B development partition; never load official test."""
    per_label = 8 if synthetic else 250
    rng = np.random.default_rng(987143)
    held = [rng.permutation(np.flatnonzero(labels == c))[:per_label].tolist() for c in range(10)]
    holdout_set = set(itertools.chain.from_iterable(held))
    return [i for i in range(len(labels)) if i not in holdout_set], held


def select_checkpoints(steps, interval, horizon, count, seed, task):
    available = [i for i in range(0, steps, interval) if i + horizon < steps]
    if count > len(available):
        raise ValueError("requested more checkpoints than horizon-eligible grid slots")
    if not task:
        return []
    rng = random.Random(seed * 10123 + task * 211 + 41)
    return sorted(rng.sample(available, count))


def old_keys(memory, task):
    return [(c, j) for c in range(2 * task) for j in range(len(memory.rows[c]))]


def old_batches(memory, args, task, slot, device):
    """Score probe and branch replay are disjoint samples of frozen old memory."""
    keys = old_keys(memory, task)
    prng = random.Random(args.seed * 200003 + task * 4001 + slot)
    probe = prng.sample(keys, args.probe_size)
    prset = set(probe)
    rrng = random.Random(args.seed * 233327 + task * 809 + slot * 37 + 31)
    replay = rrng.sample([k for k in keys if k not in prset], args.replay_size)
    def tensors(entries):
        return (torch.stack([memory.rows[c][i] for c, i in entries]).to(device),
                torch.tensor([c for c, _ in entries], device=device))
    return tensors(probe), tensors(replay), probe, replay


def diagnostic_batch(dataset, indices, device):
    samples = [dataset[i] for i in indices]
    return torch.stack([x for x, _ in samples]).to(device), torch.tensor([y for _, y in samples], device=device)


def measured_loss(model, batch):
    with evaluation(model), torch.no_grad():
        return float(F.cross_entropy(model(batch[0]), batch[1]).item())


def prepare_wake(model, optimizer, batch, task, ace=True):
    """Exact Phase 9B wake objective, including mask of all past classes."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x, y = batch
    logits = model(x)
    if task and ace:
        logits = logits.masked_fill(torch.arange(10, device=y.device) < 2 * task,
                                    torch.finfo(logits.dtype).min)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    return loss


def step(model, optimizer, batch, task, ace=True):
    prepare_wake(model, optimizer, batch, task, ace)
    optimizer.step()


def pair(model, optimizer, replay, future, task, old_holdout, current_holdout):
    """Clone params, full model buffers and optimizer state; preserve RNG for both."""
    arms = {}
    for replay_first in (False, True):
        with preserve_rng():
            branch = copy.deepcopy(model)
            branch_opt = type(optimizer)(branch.parameters(), **optimizer.defaults)
            branch_opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            if replay_first:
                # Replay may change model/BN/optimizer, never future wake RNG draws.
                with preserve_rng():
                    step(branch, branch_opt, replay, task, ace=False)
            for batch in future:
                step(branch, branch_opt, batch, task)
            arms["replay" if replay_first else "no_replay"] = {
                "old_loss": measured_loss(branch, old_holdout),
                "current_loss": measured_loss(branch, current_holdout),
            }
    a, b = arms["no_replay"], arms["replay"]
    return {"arms": arms, "old_loss_benefit": a["old_loss"] - b["old_loss"],
            "current_loss_cost": b["current_loss"] - a["current_loss"],
            "future_steps": len(future), "future_examples_per_arm": sum(len(y) for _, y in future),
            "extra_replay_examples": len(replay[1])}


def summarize(records):
    if not records:
        return {"n": 0, "median_utility": None, "metrics": {}}
    targets = [r["utility"] for r in records]
    median = float(np.median(targets))
    return {"n": len(records), "median_utility": median,
            "positive_utility_n": sum(x > 0 for x in targets),
            "mean_old_loss_benefit": float(np.mean([r["pair"]["old_loss_benefit"] for r in records])),
            "mean_current_loss_cost": float(np.mean([r["pair"]["current_loss_cost"] for r in records])),
            "metrics": {name: score_metrics([r["scores"][name] for r in records], targets, median)
                        for name in records[0]["scores"]}}


def run(args):
    set_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no fallback")
    dataset, labels, _, _ = data(args)
    train_ids, held = split_indices(labels, args.synthetic)
    if len({*train_ids} & set(itertools.chain.from_iterable(held))):
        raise RuntimeError("diagnostic partition leak")
    if math.ceil(args.steps_per_task / args.candidate_every) < args.quota:
        raise ValueError("periodic quota exceeds candidate count")
    model = build_model(args.arch, "cifar10", 10).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    head = next(m for m in reversed(list(model.modules())) if isinstance(m, nn.Linear))
    memory = TaskMemory(args.buffer_size, args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    records, choices, counts = [], {}, {"wake_steps": 0, "master_replay_steps": 0, "pairs": 0}
    start = clock(device)
    with (out / "records.jsonl").open("x") as log:
        for task in range(args.tasks):
            keys = [i for i in train_ids if labels[i] // 2 == task]
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, keys),
                        batch_size=args.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(args.seed * 101 + task))
            if len(loader) < args.steps_per_task:
                raise ValueError("too few training examples for requested steps")
            audit_steps = select_checkpoints(args.steps_per_task, args.candidate_every,
                                             args.horizon, args.checkpoints, args.seed, task)
            choices[str(task)] = audit_steps
            grid = list(range(0, args.steps_per_task, args.candidate_every))
            periodic = {grid[(a + b - 1) // 2]: i for i, (a, b) in
                        enumerate(window_bounds(len(grid), args.quota))} if task else {}
            if task:
                old_ids = [i for c in range(2 * task) for i in held[c][:args.diagnostic_per_class]]
                new_ids = [i for c in range(2 * task, 2 * task + 2)
                           for i in held[c][:args.diagnostic_per_class]]
                old_holdout = diagnostic_batch(dataset, old_ids, device)
                current_holdout = diagnostic_batch(dataset, new_ids, device)
                if len(old_keys(memory, task)) < args.probe_size + args.replay_size:
                    raise ValueError("insufficient old examples for disjoint probe and replay")
            for i, (batch, future) in enumerate(windows(itertools.islice(loader, args.steps_per_task), args.horizon)):
                gpu_batch = tuple(t.to(device) for t in batch)
                wake_loss = prepare_wake(model, optimizer, gpu_batch, task)
                counts["wake_steps"] += 1
                scores, prereplay = None, None
                if i in audit_steps:
                    assert len(future) == args.horizon
                    p0 = clock(device)
                    with preserve_rng():
                        probe, replay, probe_ids, replay_ids = old_batches(
                            memory, args, task, i // args.candidate_every, device)
                        pgrad = head_gradients(model, head, probe)
                        wgrad = tuple(p.grad.detach() for p in head.parameters())
                        scores = {"phase09b_proxy": score_replay(pgrad, wgrad, args.score_penalty),
                                  "old_head_gradient_norm": score_replay(pgrad, wgrad, 0.0)}
                        proxy_seconds = clock(device) - p0
                        old_loss = measured_loss(model, probe)
                        scores.update({"old_probe_loss": old_loss,
                                       "wake_loss": float(wake_loss.item()),
                                       "wake_gradient_norm": float(sum(
                                           p.grad.detach().square().sum()
                                           for p in model.parameters() if p.grad is not None).sqrt().item())})
                optimizer.step()
                if scores is not None:
                    with preserve_rng():
                        prereplay = measured_loss(model, probe)
                        scores["old_probe_loss_progress"] = prereplay - old_loss
                    gpu_future = [tuple(t.to(device) for t in b) for b in future]
                    result = pair(model, optimizer, replay, gpu_future, task, old_holdout, current_holdout)
                    utility = result["old_loss_benefit"] - args.utility_penalty * max(0.0, result["current_loss_cost"])
                    record = {"seed": args.seed, "task": task, "task_step": i, "scores": scores,
                              "probe_keys": probe_ids, "replay_keys": replay_ids,
                              "pre_wake_proxy_wall_seconds": proxy_seconds,
                              "pair": result, "utility": utility}
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    records.append(record)
                    counts["pairs"] += 1
                if i in periodic:
                    band = periodic[i]
                    mb = memory.old(task, args.replay_size, random.Random(
                        args.seed * 90001 + task * 5003 + band * 37 + 23), device)
                    step(model, optimizer, mb, task, ace=False)
                    counts["master_replay_steps"] += 1
                memory.admit(*batch)
    counts["branch_extra_replay_steps"] = len(records)
    counts["branch_future_wake_steps_per_arm"] = sum(r["pair"]["future_steps"] for r in records)
    paths = [Path(__file__), Path(__file__).with_name("replay_quota.py"),
             Path(__file__).with_name("forgetting_prediction.py"),
             Path(__file__).with_name("compare_two_stage_consolidation.py")]
    summary = {"protocol": "phase09c-marginal-replay-v1", "status": "COMPLETE",
               "seed": args.seed, "smoke_only": bool(args.synthetic or args.steps_per_task < 20),
               "official_test_loaded": False, "source_sha256": {
                   p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
               "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
               "torch": str(torch.__version__), "elapsed_seconds": clock(device)-start,
               "config": vars(args) | {"out": str(out)}, "counts": counts,
               "holdout_indices": held,
               "training_indices_sha256": hashlib.sha256(json.dumps(train_ids).encode()).hexdigest(),
               "selection_precomputed": choices,
               "metrics_scope": "Descriptive pooled and per-task, positive labels strictly above group median; no inferential claims.",
               "arms_scope": "Both branches omit any scheduled master replay until horizon ends; exactly one extra replay at checkpoint.",
               "score_availability": {"old_probe_loss_progress": "post-wake (additional forward); not like-for-like pre-wake",
                                      "all_others": "pre-optimizer-step (wake forward has updated BN buffers)"},
               "pooled": summarize(records),
               "by_task": {str(t): summarize([r for r in records if r["task"] == t])
                           for t in range(1, args.tasks)}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(counts), flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--arch", choices=["mlp", "resnet18"], default="resnet18")
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--tasks", type=int, default=5)
    p.add_argument("--steps-per-task", type=int, default=148)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--candidate-every", type=int, default=4)
    p.add_argument("--checkpoints", type=int, default=10)
    p.add_argument("--horizon", type=int, default=2)
    p.add_argument("--quota", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--buffer-size", type=int, default=500)
    p.add_argument("--probe-size", type=int, default=8)
    p.add_argument("--replay-size", type=int, default=32)
    p.add_argument("--diagnostic-per-class", type=int, default=16)
    p.add_argument("--lr", type=float, default=.03)
    p.add_argument("--score-penalty", type=float, default=.5)
    p.add_argument("--utility-penalty", type=float, default=1.)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    args.eval_split = "development"
    if not (2 <= args.tasks <= 5 and args.batch_size >= 2 and args.replay_size >= 2
            and args.probe_size >= 1 and args.buffer_size % 10 == 0 and args.buffer_size >= 10
            and args.steps_per_task >= 1 and args.candidate_every >= 1
            and 1 <= args.diagnostic_per_class <= (8 if args.synthetic else 250)
            and args.checkpoints >= 1 and args.horizon >= 1
            and math.isfinite(args.lr) and args.lr > 0
            and all(math.isfinite(x) and x >= 0 for x in (args.score_penalty, args.utility_penalty))):
        p.error("invalid configuration")
    return run(args)


if __name__ == "__main__":
    main()
