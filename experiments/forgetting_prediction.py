"""Phase 9A: offline forgetting signals and paired replay interventions, not a controller."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

try:
    from .compare_two_stage_consolidation import ReservoirBuffer, build_model, set_seed
except ImportError:
    from compare_two_stage_consolidation import ReservoirBuffer, build_model, set_seed


@contextmanager
def preserve_rng():
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


@contextmanager
def evaluation(model):
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training


def clock(model):
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def dot(left, right):
    terms = [(a * b).sum() for a, b in zip(left, right) if a is not None and b is not None]
    return float(torch.stack(terms).sum().item()) if terms else 0.0


def norm(values):
    return math.sqrt(max(0.0, dot(values, values)))


def cosine(left, right):
    denominator = norm(left) * norm(right)
    numerator = dot(left, right)
    if denominator <= 0 or not math.isfinite(denominator) or not math.isfinite(numerator):
        return None
    return max(-1.0, min(1.0, numerator / denominator))


def loss_value(model, batch):
    with evaluation(model), torch.no_grad():
        return float(F.cross_entropy(model(batch[0]), batch[1]).item())


def wake_step(model, optimizer, batch, task, ace=True, seen_max=-1, keep_grads=False):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x, y = batch
    logits = model(x)
    seen_max = max(seen_max, int(y.max().item()))
    if ace and task > 0:
        allowed = torch.zeros(logits.shape[1], dtype=torch.bool, device=logits.device)
        allowed[y.unique()] = True
        allowed[seen_max + 1:] = True
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    loss = F.cross_entropy(logits, y)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite wake loss")
    loss.backward()
    grads = [p.grad.detach() if p.grad is not None else None for p in model.parameters()]
    gradient_norm = norm(grads)
    if not math.isfinite(gradient_norm):
        raise FloatingPointError("Non-finite wake gradient")
    if keep_grads:
        grads = [g.clone() if g is not None else None for g in grads]
    optimizer.step()
    return {"loss": float(loss.item()), "gradient_norm": gradient_norm,
            "grads": grads if keep_grads else None, "seen_max": seen_max}


def diagnose_update(model, optimizer, batch, probe, diagnostic, reference, task=1,
                    ace=True, seen_max=-1, ema=None):
    """Advance exactly one real wake step; diagnostics never supply the training loss."""
    params = list(model.parameters())
    head = next(module for module in reversed(list(model.modules())) if isinstance(module, nn.Linear))
    head_ids = {id(p) for p in head.parameters()}
    head_indices = [i for i, p in enumerate(params) if id(p) in head_ids]
    before_params = [p.detach().clone() for p in params]
    before_buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}
    with preserve_rng(), evaluation(model):
        before_loss = loss_value(model, diagnostic)
        t0 = clock(model)
        probe_logits = model(probe[0])
        probe_loss = F.cross_entropy(probe_logits, probe[1])
        forward_seconds = clock(model) - t0
        t0 = clock(model)
        head_grads = torch.autograd.grad(probe_loss, list(head.parameters()), retain_graph=True, allow_unused=True)
        head_seconds = clock(model) - t0
        t0 = clock(model)
        memory_grads = torch.autograd.grad(probe_loss, params, allow_unused=True)
        full_seconds = clock(model) - t0
        valid_logits = bool((probe_logits.detach().norm(dim=1) > 0).all() and (reference.norm(dim=1) > 0).all())
        drift = float((1 - F.cosine_similarity(probe_logits.detach(), reference, dim=1)).mean().item()) if valid_logits else None
        probe_loss_number = float(probe_loss.item())
    t0 = clock(model)
    wake = wake_step(model, optimizer, batch, task, ace, seen_max, keep_grads=True)
    wake_seconds = clock(model) - t0
    displacement = [p.detach() - before for p, before in zip(params, before_params)]
    wake_grads = wake.pop("grads")
    with preserve_rng():
        after_loss = loss_value(model, diagnostic)
        after_buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}
        try:
            with torch.no_grad():
                for name, buf in model.named_buffers():
                    buf.copy_(before_buffers[name])
            parameter_after_loss = loss_value(model, diagnostic)
        finally:
            with torch.no_grad():
                for name, buf in model.named_buffers():
                    buf.copy_(after_buffers[name])
    head_wake = [wake_grads[i] for i in head_indices]
    head_cos = cosine(head_grads, head_wake)
    full_cos = cosine(memory_grads, wake_grads)
    lr = optimizer.param_groups[0]["lr"]
    return {
        "scores": {"wake_loss": wake["loss"], "pud_gradient_norm": wake["gradient_norm"],
                   "pud_ema_ratio": wake["gradient_norm"] / ema if ema and ema > 0 else None,
                   "optimizer_update_norm": norm(displacement), "cached_logit_drift": drift,
                   "old_probe_loss": probe_loss_number,
                   "head_interference": -head_cos if head_cos is not None else None,
                   "full_interference": -full_cos if full_cos is not None else None,
                   "full_sgd_predicted_damage": -lr * dot(memory_grads, wake_grads),
                   "full_actual_update_predicted_damage": dot(memory_grads, displacement)},
        "availability": {"optimizer_update_norm": "after_wake",
                         "full_actual_update_predicted_damage": "after_wake",
                         "other_scores": "before_optimizer_step"},
        "missing_signal_reasons": {
            "pud_ema_ratio": None if ema and ema > 0 else "no_positive_ema_baseline",
            "head_interference": None if head_cos is not None else "zero_or_nonfinite_gradient_norm",
            "full_interference": None if full_cos is not None else "zero_or_nonfinite_gradient_norm",
            "cached_logit_drift": None if valid_logits else "zero_logit_norm",
        },
        "target": {"before_loss": before_loss, "after_loss": after_loss,
                   "damage": parameter_after_loss - before_loss,
                   "damage_including_bn": after_loss - before_loss},
        "timing": {"probe_forward_seconds": forward_seconds, "head_backward_seconds": head_seconds,
                   "full_backward_seconds": full_seconds, "wake_seconds": wake_seconds,
                   "note": "Shared probe forward; gradient/reference snapshot and outcome evaluation costs are extra."},
        "seen_max": wake["seen_max"],
    }


def counterfactual(model, optimizer, future, replay, old_diagnostic, new_diagnostic,
                   task, ace=True, seen_max=-1):
    """Fork the post-wake checkpoint; only one arm gets one extra old-memory update."""
    total_start = clock(model)
    arms = {}
    for use_replay in (False, True):
        with preserve_rng():
            branch = copy.deepcopy(model)
            branch_opt = type(optimizer)(branch.parameters(), **optimizer.defaults)
            branch_opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            replay_seconds = 0.0
            start = clock(branch)
            if use_replay:
                t0 = clock(branch)
                # The replay intervention must not shift dropout draws on future wake batches.
                with preserve_rng():
                    wake_step(branch, branch_opt, replay, task, ace=False, seen_max=seen_max)
                replay_seconds = clock(branch) - t0
            branch_seen = seen_max
            for batch in future:
                result = wake_step(branch, branch_opt, batch, task, ace, branch_seen)
                branch_seen = result["seen_max"]
            arms[str(use_replay)] = {
                "old_loss": loss_value(branch, old_diagnostic),
                "new_loss": loss_value(branch, new_diagnostic),
                "seconds": clock(branch) - start,
                "replay_seconds": replay_seconds,
            }
    no, yes = arms["False"], arms["True"]
    return {"arms": arms, "old_loss_benefit": no["old_loss"] - yes["old_loss"],
            "new_loss_cost": yes["new_loss"] - no["new_loss"],
            "future_steps": len(future), "future_examples_per_arm": sum(len(b[1]) for b in future),
            "extra_replay_examples": len(replay[1]),
            "total_offline_seconds": clock(model) - total_start,
            "scope": "Paired local intervention with unequal compute; not controller or Pareto evidence."}


def windows(batches, horizon):
    iterator = iter(batches)
    pending = deque(itertools.islice(iterator, horizon + 1))
    while pending:
        current = pending.popleft()
        yield current, tuple(pending)
        following = next(iterator, None)
        if following is not None:
            pending.append(following)


def score_metrics(scores, targets, threshold, control=None):
    valid = [(s, t, control[i] if control is not None else 0.0)
             for i, (s, t) in enumerate(zip(scores, targets))
             if s is not None and t is not None and math.isfinite(s) and math.isfinite(t)]
    if not valid:
        return {"n": 0, "spearman": None, "average_precision": None, "reason": "no_finite_pairs"}
    s, t, c = (np.asarray(v, dtype=float) for v in zip(*valid))
    labels = t > threshold
    correlation = None
    if len(s) >= 3 and np.ptp(s) > 0 and np.ptp(t) > 0:
        correlation = float(np.corrcoef(rankdata(s), rankdata(t))[0, 1])
    partial = None
    if control is not None and len(s) >= 4:
        design = np.column_stack([np.ones(len(s)), rankdata(c)])
        rs, rt = (rankdata(v) - design @ np.linalg.lstsq(design, rankdata(v), rcond=None)[0] for v in (s, t))
        if np.std(rs) > 1e-10 and np.std(rt) > 1e-10:
            partial = float(np.corrcoef(rs, rt)[0, 1])
    ap = None
    curve = None
    if labels.any() and not labels.all():
        order = np.argsort(-s, kind="stable")
        sorted_s, ordered = s[order], labels[order]
        ends = np.r_[np.flatnonzero(np.diff(sorted_s)), len(s) - 1]
        tp = np.cumsum(ordered)[ends]
        ap = float(np.sum(np.diff(np.r_[0, tp]) / labels.sum() * tp / (ends + 1)))
        curve = {"thresholds": sorted_s[ends].tolist(), "precision": (tp / (ends + 1)).tolist(),
                 "recall": (tp / labels.sum()).tolist()}
    return {"n": len(s), "positive_fraction": float(labels.mean()), "spearman": correlation,
            "partial_spearman_controlling_wake_loss": partial, "average_precision": ap,
            "precision_recall": curve,
            "reason": None if correlation is not None and ap is not None else "constant_or_insufficient_data"}


def summarize(records, threshold, target="damage"):
    metrics = {}
    if records:
        for name in records[0]["scores"]:
            for lead in (0, 1):
                pairs = [(a, b) for a, b in zip(records, records[lead:])
                         if a["seed"] == b["seed"] and a["task"] == b["task"]]
                metrics[f"{name}/lead_{lead}_check"] = score_metrics(
                    [a["scores"][name] for a, _ in pairs], [b["target"].get(target) for _, b in pairs],
                    threshold, [b["scores"]["wake_loss"] for _, b in pairs])
    return {"records": len(records), "metrics": metrics,
            "limits": "Temporally dependent exploratory observations; no p-values, causal controller or superiority claim. "
                      "Lead 1 means the next sampled check within the same task. Post-wake scores cannot predict their own update."}


def make_data(args):
    if args.synthetic:
        generator = torch.Generator().manual_seed(args.seed)
        labels = torch.arange(10).repeat_interleave(64)
        images = torch.randn(640, 3, 32, 32, generator=generator) * 0.1 + labels[:, None, None, None] / 10
        dataset = TensorDataset(images, labels)
        targets = labels.numpy()
    else:
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
            (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
        dataset = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transform)
        targets = np.asarray(dataset.targets)
    rng = np.random.default_rng(args.seed)
    train, diagnostic = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(targets == label))
        if len(indices) <= args.diagnostic_per_class:
            raise ValueError("Diagnostic split leaves no training examples")
        diagnostic.extend(indices[:args.diagnostic_per_class].tolist())
        train.extend(indices[args.diagnostic_per_class:].tolist())
    assert set(train).isdisjoint(diagnostic)
    return dataset, targets, train, diagnostic


def batch_from_indices(dataset, indices, device):
    samples = [dataset[int(index)] for index in indices]
    return torch.stack([s[0] for s in samples]).to(device), torch.tensor([s[1] for s in samples], device=device)


def run(args):
    set_seed(args.seed)
    torch.set_num_threads(2)
    out = Path(args.out)
    if (out / "records.jsonl").exists() or (out / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite an existing experiment: {out}")
    out.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__).resolve(), Path(__file__).with_name("compare_two_stage_consolidation.py").resolve()]
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_paths[0].parent,
                                           text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        git_head = None
    metadata = {"status": "RUNNING", "config": vars(args), "python": sys.version,
                "torch": torch.__version__, "numpy": np.__version__,
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                "git_head": git_head,
                "test_set_accessed": False, "training_replay_policy": "none; probes and branches are offline diagnostics",
                "data_kind": "synthetic_smoke" if args.synthetic else "CIFAR10_training_partition"}
    records = []
    started = time.perf_counter()
    (out / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    try:
        device = torch.device(args.device)
        metadata["hardware"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        dataset, targets, training, diagnostic_indices = make_data(args)
        metadata["diagnostic_indices"] = diagnostic_indices
        metadata["training_indices_sha256"] = hashlib.sha256(json.dumps(training).encode()).hexdigest()
        metadata["heldout_diagnostic_examples"] = len(diagnostic_indices)
        model = build_model(args.arch, "cifar10", 10).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
        memory = ReservoirBuffer(args.buffer_size - args.probe_size, device)
        metadata["memory_budget"] = {
            "semantic_example_limit": args.buffer_size, "reservoir_capacity": args.buffer_size - args.probe_size,
            "reserved_fixed_probe_examples": args.probe_size,
            "diagnostic_split_and_model_branch_snapshots": "additional offline instrumentation, not deployment memory",
        }
        rng = random.Random(args.seed + 73)
        replay_rng = random.Random(args.seed + 74)
        step, seen_max, ema, wake_examples = 0, -1, None, 0
        with (out / "records.jsonl").open("w") as log:
            for task in range(args.task_limit):
                task_indices = [i for i in training if 2 * task <= targets[i] < 2 * task + 2]
                generator = torch.Generator().manual_seed(args.seed + task + 1)
                loader = DataLoader(Subset(dataset, task_indices), batch_size=args.batch_size, shuffle=True,
                                    num_workers=0, generator=generator)
                batches = itertools.islice(loader, args.steps_per_task or None)
                probe = reference = old_diagnostic = new_diagnostic = None
                old_slots = [i for i, y in enumerate(memory.y) if y < 2 * task]
                if old_slots:
                    slots = rng.sample(old_slots, min(args.probe_size, len(old_slots)))
                    probe = (torch.stack([memory.x[i] for i in slots]).to(device),
                             torch.tensor([memory.y[i] for i in slots], device=device))
                    with preserve_rng(), evaluation(model), torch.no_grad():
                        reference = model(probe[0]).detach().clone()
                    old_diagnostic = batch_from_indices(dataset, [i for i in diagnostic_indices if targets[i] < 2 * task], device)
                    new_diagnostic = batch_from_indices(dataset, [i for i in diagnostic_indices if 2 * task <= targets[i] < 2 * task + 2], device)
                for task_step, (batch, future) in enumerate(windows(batches, args.branch_horizon), 1):
                    batch = tuple(value.to(device) for value in batch)
                    step += 1
                    wake_examples += len(batch[1])
                    if probe is not None and task_step % args.check_every == 0:
                        total_start = clock(model)
                        record = diagnose_update(model, optimizer, batch, probe, old_diagnostic, reference,
                                                 task, args.wake_loss == "ace", seen_max, ema)
                        seen_max = record.pop("seen_max")
                        record.update({"seed": args.seed, "task": task, "step": step, "task_step": task_step})
                        record["examples"] = {"wake": len(batch[1]), "probe": len(probe[1]),
                                              "old_diagnostic": len(old_diagnostic[1])}
                        record["timing"]["diagnosed_step_seconds"] = clock(model) - total_start
                        record["timing"]["offline_diagnostic_extra_seconds"] = (
                            record["timing"]["diagnosed_step_seconds"] - record["timing"]["wake_seconds"])
                        old_slots = [i for i, y in enumerate(memory.y) if y < 2 * task]
                        if task_step % args.branch_every == 0 and len(future) == args.branch_horizon and old_slots:
                            slots = replay_rng.sample(old_slots, min(args.probe_size, len(old_slots)))
                            replay = (torch.stack([memory.x[i] for i in slots]).to(device),
                                      torch.tensor([memory.y[i] for i in slots], device=device))
                            gpu_future = [tuple(value.to(device) for value in b) for b in future]
                            record["counterfactual"] = counterfactual(model, optimizer, gpu_future, replay,
                                old_diagnostic, new_diagnostic, task, args.wake_loss == "ace", seen_max)
                        records.append(record)
                        log.write(json.dumps(record, allow_nan=False) + "\n")
                        log.flush()
                        gradient_norm = record["scores"]["pud_gradient_norm"]
                    else:
                        result = wake_step(model, optimizer, batch, task, args.wake_loss == "ace", seen_max)
                        seen_max, gradient_norm = result["seen_max"], result["gradient_norm"]
                    ema = gradient_norm if ema is None else 0.9 * ema + 0.1 * gradient_norm
                    memory.add(batch[0], batch[1])
                print(f"Task {task + 1}: {len(records)} diagnostic records, {len(memory)} memory examples", flush=True)
        metadata.update(summarize(records, args.damage_threshold))
        metadata["metrics_including_bn"] = summarize(records, args.damage_threshold, "damage_including_bn")["metrics"]
        metadata["counts"] = {
            "trajectory_wake_steps": step, "trajectory_wake_examples": wake_examples,
            "diagnostic_head_backwards": len(records), "diagnostic_full_backwards": len(records),
            "counterfactual_pairs": sum("counterfactual" in r for r in records),
            "branch_extra_replay_steps": sum("counterfactual" in r for r in records),
            "branch_future_wake_steps_per_arm": sum(r.get("counterfactual", {}).get("future_steps", 0) for r in records),
        }
        metadata["by_task"] = {}
        for task in sorted({r["task"] for r in records}):
            task_records = [r for r in records if r["task"] == task]
            group = summarize(task_records, args.damage_threshold)
            group["metrics_including_bn"] = summarize(task_records, args.damage_threshold, "damage_including_bn")["metrics"]
            metadata["by_task"][str(task)] = group
        if device.type == "cuda":
            metadata["gpu_peak_allocated_bytes_including_diagnostics"] = torch.cuda.max_memory_allocated(device)
        metadata["status"] = "COMPLETED"
    except Exception as error:
        metadata.update({"status": "FAILED", "error": f"{type(error).__name__}: {error}"})
        raise
    except (KeyboardInterrupt, SystemExit):
        metadata["status"] = "INTERRUPTED"
        raise
    finally:
        metadata["elapsed_seconds"] = time.perf_counter() - started
        (out / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["mlp", "resnet18"], default="resnet18")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-dir", default="data/CIFAR10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-limit", type=int, default=5)
    parser.add_argument("--steps-per-task", type=int, default=64, help="0 means the complete one-pass task stream")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--diagnostic-per-class", type=int, default=16)
    parser.add_argument("--probe-size", type=int, default=32)
    parser.add_argument("--buffer-size", type=int, default=500)
    parser.add_argument("--check-every", type=int, default=8)
    parser.add_argument("--branch-every", type=int, default=32)
    parser.add_argument("--branch-horizon", type=int, default=2)
    parser.add_argument("--wake-loss", choices=["ace", "ce"], default="ace")
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--damage-threshold", type=float, default=0.0001)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", default="artifacts/phase_09a")
    args = parser.parse_args(argv)
    for name in ("batch_size", "diagnostic_per_class", "probe_size", "buffer_size", "check_every", "branch_every", "branch_horizon"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 2 <= args.task_limit <= 5 or args.steps_per_task < 0:
        parser.error("task-limit must be 2..5 and steps-per-task must be >= 0")
    if not all(math.isfinite(v) for v in (args.lr, args.momentum, args.weight_decay, args.damage_threshold)):
        parser.error("numeric hyperparameters must be finite")
    if args.lr <= 0 or not 0 <= args.momentum < 1 or min(args.weight_decay, args.damage_threshold) < 0:
        parser.error("invalid optimizer or damage-threshold range")
    if args.branch_every % args.check_every:
        parser.error("branch-every must be a multiple of check-every")
    if args.probe_size >= args.buffer_size:
        parser.error("probe-size must be smaller than buffer-size (the probe is reserved within the budget)")
    return args


if __name__ == "__main__":
    run(parse_args())
