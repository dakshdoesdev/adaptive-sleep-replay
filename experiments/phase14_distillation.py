"""Four matched replay arms: no target, full scores, seen scores, centered seen scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct
from types import SimpleNamespace

import numpy as np
import torch

from .phase10_balance import eval_dual, training_loss
from .phase10_training import BalancedMemory, Preprocess, lr_at, make_schedules, partitions
from .phase12_fixed_placement import initialize, save
from .replay_quota import clock

MODES = ("balanced", "full", "seen", "centered")
SEEDS = (62, 63, 64, 65)
ALPHA = .2


def target_loss(logits, targets, seen, mode):
    error = logits.float() - targets.detach().float()
    if mode == "full":
        return error.square().mean()
    if mode not in ("seen", "centered"):
        raise ValueError("unknown distillation mode")
    mask = torch.arange(error.shape[1], device=error.device)[None, :] < seen[:, None]
    error = error.masked_fill(~mask, 0.)
    if mode == "centered":
        error = (error - error.sum(1, keepdim=True)/seen[:, None]).masked_fill(~mask, 0.)
    return (error.square().sum(1)/seen).mean()


class TargetMemory(BalancedMemory):
    def admit_targets(self, ids, images, labels, seen_ids, scores, width):
        # Same reservoir RNG and unique-image admissions as the historical balanced runner.
        scores = scores.detach().to(device="cpu", dtype=torch.float32)
        for i, x, label, z in zip(ids, images, labels.tolist(), scores, strict=True):
            i = int(i)
            if i in seen_ids:
                continue
            seen_ids.add(i)
            self.seen[label] += 1
            pool = self.slots.setdefault(label, [])
            j = len(pool) if len(pool) < self.class_capacity else self.rng[label].randrange(self.seen[label])
            if j < self.class_capacity:
                entry = (i, x.clone().contiguous(), z.clone(), width)
                if j == len(pool):
                    pool.append(entry)
                else:
                    pool[j] = entry

    def draw_window(self, count, task, ordinal):
        keys = sorted(c for c in self.slots if c < 2*task)
        if not keys:
            raise ValueError("no old-class replay items")
        rng = random.Random(self.seed * 11261 + 4099*task + 31*ordinal)
        rng.shuffle(keys)
        labels = [keys[i % len(keys)] for i in range(count)]
        items = [self.slots[c][rng.randrange(len(self.slots[c]))] for c in labels]
        return tuple(item[0] for item in items), torch.stack([item[1] for item in items]), (
            torch.tensor(labels)), torch.stack([item[2] for item in items]), (
            torch.tensor([item[3] for item in items]))


def train_arm(args, mode, xs, ys, schedules, held, device):
    model, init = initialize(args, device)
    optim = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9, weight_decay=5e-4,
                            nesterov=True, fused=device.type == "cuda")
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=1024.)
    pre = Preprocess(device, args.seed * 431 + 11, True)
    generator = torch.Generator(device=device)
    memory = TargetMemory(args.buffer_size, args.seed)
    counters = dict(wake=0, replay=0, updates=0, train_forward_calls=0)
    hashes = {k: hashlib.sha256() for k in ("wake", "replay", "lr")}
    tasks = []
    start = clock(device)
    for task, batches in enumerate(schedules):
        seen_ids = set()
        if len(batches) % args.window:
            raise RuntimeError("full wake windows required")
        for step, ids in enumerate(batches):
            band, offset = divmod(step, args.window)
            lr = lr_at(args, step, len(batches))
            optim.param_groups[0]["lr"] = lr
            hashes["lr"].update(struct.pack(">d", lr))
            hashes["wake"].update(np.asarray(ids, dtype="<i8").tobytes())
            raw, labels = xs[ids], ys[ids]
            x, y = pre(raw.to(device), train=True), labels.to(device)
            yr = y[:0]
            if task:
                old_ids, old_raw, old_y, targets, width = memory.draw_window(
                    args.replay_per_wake * args.window, task, band)
                generator.manual_seed(args.seed * 10007 + task * 1409 + band)
                xr = pre(old_raw.to(device), train=True, generator=generator)
                lo = offset * args.replay_per_wake
                sel = slice(lo, lo + args.replay_per_wake)
                hashes["replay"].update(np.asarray(old_ids[sel], dtype="<i8").tobytes())
                x = torch.cat((x, xr[sel])).contiguous(memory_format=torch.channels_last)
                yr, targets, width = old_y[sel].to(device), targets[sel].to(device), width[sel].to(device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                scores = model(x)
                loss = training_loss(scores, y, yr, task, "class_balanced", args.window)
                if task and mode != "balanced":
                    loss = loss + ALPHA * target_loss(scores[len(y):], targets, width, mode)
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError(f"{mode} nonfinite loss at task={task}, step={step}")
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() < scale:
                raise RuntimeError(f"{mode} AMP skip at task={task}, step={step}: "
                                   "reject all arms of this seed")
            memory.admit_targets(ids, raw, labels, seen_ids, scores[:len(y)], 2*(task+1))
            counters["wake"] += len(y)
            counters["replay"] += len(yr)
            counters["updates"] += 1
            counters["train_forward_calls"] += 1
        cl, oracle, hist = eval_dual(model, xs, ys, held[:task+1], pre, device, amp)
        tasks.append(dict(class_il_by_task=cl, task_masked=oracle, hist=hist,
                          memory_images=memory.size()))
    final = tasks[-1]["class_il_by_task"]
    old = final[:-1]
    return dict(mode=mode, initialization_sha256=init, budgets=counters,
                stream_hashes={k: v.hexdigest() for k,v in hashes.items()}, tasks=tasks,
                class_il=sum(final)/len(final), old=sum(old)/len(old), new=final[-1],
                forgetting=sum(max(r["class_il_by_task"][t] for r in tasks[t:-1]) - old[t]
                               for t in range(len(old)))/len(old),
                archived_logit_payload_bytes=memory.size()*10*4,
                training_and_evaluation_seconds=clock(device)-start)


def run(seed, index, out, device, smoke, no_amp, xs, ys, train, held):
    # Four-update smoke collapses warmup to one step; use a smoke-only LR.
    args = SimpleNamespace(seed=seed, tasks=3 if smoke else 5, epochs=1 if smoke else 6,
                           steps_per_epoch=4 if smoke else 0, batch_size=4 if smoke else 128,
                           replay_per_wake=1 if smoke else 32, buffer_size=50 if smoke else 500,
                           window=4, lr=.008 if smoke else .08,
                           warmup=4 if smoke else 32, no_amp=no_amp)
    schedules, _ = make_schedules(args, ys.numpy(), train)
    limit = 6 if smoke else None
    evals = [np.asarray(held[2*t][:limit] + held[2*t+1][:limit]) for t in range(args.tasks)]
    order = MODES[index:] + MODES[:index]
    hashes = {}
    for path in (Path(__file__), *(Path(__file__).with_name(p) for p in (
        "phase10_balance.py", "phase10_training.py", "phase12_fixed_placement.py",
        "replay_quota.py", "replay_utility.py", "forgetting_prediction.py",
        "compare_two_stage_consolidation.py"))):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(config=vars(args), smoke_only=smoke, official_test_loaded=False,
                  complete=False, source_sha256=hashes, order=order, arms={},
                  torch=str(torch.__version__), amp=device.type == "cuda" and not no_amp,
                  device=str(device), heldout_sha256=hashlib.sha256(json.dumps(held).encode()).hexdigest())
    out.mkdir(parents=True, exist_ok=False)
    for mode in order:
        report["arms"][mode] = train_arm(args, mode, xs, ys, schedules, evals, device)
        save(report, out)
    arms = list(report["arms"].values())
    expected = dict(wake=48, replay=8, updates=12, train_forward_calls=12) if smoke else (
        dict(wake=276480, replay=55296, updates=2160, train_forward_calls=2160))
    for arm in arms:
        if (arm["budgets"] != expected or arm["initialization_sha256"] != arms[0]["initialization_sha256"]
                or arm["stream_hashes"] != arms[0]["stream_hashes"]
                or [t["memory_images"] for t in arm["tasks"]] != [t["memory_images"] for t in arms[0]["tasks"]]):
            raise RuntimeError("unmatched base training budgets or exposures")
    if not smoke and any(a["tasks"][-1]["memory_images"] != args.buffer_size for a in arms):
        raise RuntimeError("wrong final memory size")
    report["complete"] = True
    save(report, out)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, choices=SEEDS)
    cfg = p.parse_args()
    if cfg.smoke != (cfg.seed is None):
        p.error("full mode requires a registered seed; smoke uses the fixed smoke seed")
    if cfg.device == "cpu" and not cfg.smoke:
        p.error("full runs are CUDA only")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(2)
    run(916 if cfg.smoke else cfg.seed, 0 if cfg.smoke else SEEDS.index(cfg.seed), cfg.out,
        torch.device(cfg.device), cfg.smoke, cfg.no_amp, *partitions(cfg.data_dir))


if __name__ == "__main__":
    main()
