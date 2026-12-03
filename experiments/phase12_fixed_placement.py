"""End-to-end early vs late class-balanced replay at fixed dose and window LR."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
import torch

from .phase10_balance import eval_dual, training_loss
from .phase10_training import BalancedMemory, Preprocess, lr_at, make_schedules, partitions
from .replay_quota import build_model, clock, set_seed


def placement_slot(method, window):
    if window < 2 or method not in ("early", "late"):
        raise ValueError("need early/late placement and at least two wake slots")
    return 0 if method == "early" else window - 1


def window_lr(args, step, total):
    """Freeze SGD LR at the lower midpoint of each replay window."""
    anchor = step - step % args.window + (args.window - 1) // 2
    return lr_at(args, anchor, total)


def hash_tensor(hasher, x):
    raw = x.detach().cpu().contiguous()
    hasher.update(repr((tuple(raw.shape), str(raw.dtype))).encode())
    hasher.update(raw.numpy().tobytes())


def model_fingerprint(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        hash_tensor(h, v)
    return h.hexdigest()


def initialize(args, device):
    set_seed(args.seed)
    model = build_model("resnet18", "cifar10", 10)
    initial = model_fingerprint(model)
    return model.to(device=device, memory_format=torch.channels_last), initial


def fit(args, method, xs, ys, schedules, held, device, *, momentum=.9):
    if any(len(b) < args.window or len(b) % args.window for b in schedules):
        raise ValueError("need full replay windows within each task")
    amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, initial = initialize(args, device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=momentum, weight_decay=5e-4,
                          nesterov=momentum > 0, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=1024.)
    pre = Preprocess(device, args.seed * 431 + 11, not args.no_aug)
    memory = BalancedMemory(args.buffer_size, args.seed)
    augment_replay = torch.Generator(device=device)
    fire_on = placement_slot(method, args.window)
    r = {"method": method, "offset": fire_on, "initial_state_sha256": initial, "tasks": [],
         "wake_examples": 0, "replay_examples": 0, "wake_steps": 0, "replay_steps": 0,
         "optimizer_steps": 0, "monitor_calls": 0, "monitor_examples": 0,
         "skipped_updates": 0, "training_seconds_including_audit": 0.}
    for task, batches in enumerate(schedules):
        start = clock(device)
        seen, slots = set(), []
        rates, replay_content, replay_rates = (hashlib.sha256() for _ in range(3))
        replay_after_aug, wake_after_aug = (hashlib.sha256() for _ in range(2))
        start_wake_rng = hashlib.sha256(pre.generator.get_state().cpu().numpy().tobytes()).hexdigest()
        exposure = hashlib.sha256(np.asarray(batches, dtype="<i8").tobytes()).hexdigest()
        prepared = None
        for s, ids in enumerate(batches):
            band, offset = divmod(s, args.window)
            lr = window_lr(args, s, len(batches))
            rates.update(struct.pack(">d", lr))
            opt.param_groups[0]["lr"] = lr
            if task and offset == 0:
                # Older-class pool is unaffected by admission from the current task.
                # Materialize the same raw sleep payload at window start in both arms.
                prepared = memory.draw(args.replay_per_wake * args.window, task, band,
                                       torch.device("cpu"))
                hash_tensor(replay_content, prepared[0])
                hash_tensor(replay_content, prepared[1])
            raw, labels = xs[ids], ys[ids]
            x, y = pre(raw.to(device), train=True), labels.to(device)
            if args.verify_transformed_batches:
                hash_tensor(wake_after_aug, x)
                hash_tensor(wake_after_aug, y)
            yr = y[:0]
            if task and offset == fire_on:
                if prepared is None:
                    raise RuntimeError("no precommitted sleep payload")
                oldraw, old_labels = prepared
                prepared = None
                yr = old_labels.to(device)
                augment_replay.manual_seed(args.seed * 10007 + task * 1409 + band)
                xr = pre(oldraw.to(device), train=True, generator=augment_replay)
                if args.verify_transformed_batches:
                    hash_tensor(replay_after_aug, xr)
                    hash_tensor(replay_after_aug, yr)
                x = torch.cat((x, xr)).contiguous(memory_format=torch.channels_last)
                slots.append(s)
                replay_rates.update(struct.pack(">d", lr))
                r["replay_examples"] += len(yr)
                r["replay_steps"] += 1
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                # Use the Phase 10B unmasked class-balanced timing loss verbatim.
                loss = training_loss(model(x), y, yr, task, "balanced_periodic", args.window)
            if not math.isfinite(float(loss.detach().item())):
                raise FloatingPointError(f"{method} nonfinite loss at task={task}, step={s}")
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < scale:
                # Holding counts equal is not meaningful if a matched update never happened.
                raise RuntimeError(f"{method} skipped AMP update at task={task}, step={s}; "
                                   "rerun both arms from scratch with --no-amp")
            r["optimizer_steps"] += 1
            r["wake_steps"] += 1
            r["wake_examples"] += len(y)
            memory.admit(ids, raw, labels, seen)
        expected = list(range(fire_on, len(batches), args.window)) if task else []
        if slots != expected or prepared is not None:
            raise RuntimeError("one precommitted replay per window invariant failed")
        r["training_seconds_including_audit"] += clock(device) - start
        cl, oracle, hist = eval_dual(model, xs, ys, held[:task + 1], pre, device, amp)
        r["tasks"].append({"class_il_by_task": cl, "task_masked_diagnostic": oracle,
                           "class_il_predictions_by_label_group": hist,
                           "wake_steps": len(batches), "replay_steps": len(slots),
                           "chosen_slots": slots, "memory_examples": memory.size(),
                           "wake_order_sha256": exposure, "wake_lr_sha256": rates.hexdigest(),
                           "replay_lr_sha256": replay_rates.hexdigest(),
                           "replay_raw_content_sha256": replay_content.hexdigest(),
                           "wake_augmentation_begin_sha256": start_wake_rng,
                           "wake_augmentation_end_sha256": hashlib.sha256(
                               pre.generator.get_state().cpu().numpy().tobytes()).hexdigest(),
                           "transformed_wake_sha256": wake_after_aug.hexdigest()
                               if args.verify_transformed_batches else None,
                           "transformed_replay_sha256": replay_after_aug.hexdigest()
                               if args.verify_transformed_batches else None})
        print(json.dumps({"method": method, "task": task, "class_il": sum(cl)/len(cl),
                          "steps": len(batches), "replays": len(slots)}), flush=True)
    acc = r["tasks"][-1]["class_il_by_task"]
    r["final_class_il_accuracy"] = sum(acc) / len(acc)
    r["final_old_accuracy"] = sum(acc[:-1]) / (len(acc)-1)
    r["final_last_task_accuracy"] = acc[-1]
    r["mean_forgetting"] = sum(
        max(row["class_il_by_task"][t] for row in r["tasks"][t:-1]) - acc[t]
        for t in range(len(acc)-1)) / (len(acc)-1)
    r["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    if args.verify_transformed_batches:
        r["final_state_sha256"] = model_fingerprint(model)
    return r


def budget_checks(early, late, window):
    scalars = ("initial_state_sha256", "wake_examples", "replay_examples", "wake_steps", "replay_steps",
               "optimizer_steps", "monitor_calls", "monitor_examples", "skipped_updates")
    task_keys = ("wake_steps", "replay_steps", "memory_examples", "wake_order_sha256", "wake_lr_sha256",
                 "replay_lr_sha256", "replay_raw_content_sha256", "wake_augmentation_begin_sha256",
                 "wake_augmentation_end_sha256")
    optional = ("transformed_wake_sha256", "transformed_replay_sha256")
    task_keys += tuple(k for k in optional if any(t[k] is not None for a in (early, late) for t in a["tasks"]))
    out = {key: early[key] == late[key] for key in scalars}
    tasks_aligned = len(early["tasks"]) == len(late["tasks"])
    out.update({"task_" + k: tasks_aligned and all(a[k] == b[k] for a, b in
                zip(early["tasks"], late["tasks"])) for k in task_keys})
    out["probes_disabled"] = (early["monitor_calls"] == late["monitor_calls"] ==
                              early["monitor_examples"] == late["monitor_examples"] == 0)
    out["zero_skips"] = early["skipped_updates"] == late["skipped_updates"] == 0
    out["early_and_late_offsets"] = (early["offset"] == 0 and late["offset"] == window-1
        and tasks_aligned and not early["tasks"][0]["chosen_slots"] and not late["tasks"][0]["chosen_slots"]
        and all(a["chosen_slots"] and
                [i + window - 1 for i in a["chosen_slots"]] == b["chosen_slots"]
                for a, b in zip(early["tasks"][1:], late["tasks"][1:])))
    return out


def save(report, root):
    tmp = root / "summary.partial"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(root / "summary.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tasks", type=int, default=5)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--steps-per-epoch", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--replay-per-wake", type=int, default=32)
    p.add_argument("--buffer-size", type=int, default=500)
    p.add_argument("--lr", type=float, default=.08)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--holdout-limit", type=int, default=0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--verify-transformed-batches", action="store_true")
    args = p.parse_args(argv)
    if not (2 <= args.tasks <= 5 and args.window >= 2 and args.buffer_size >= 10
            and args.buffer_size % 10 == 0 and min(args.epochs, args.batch_size,
            args.warmup, args.replay_per_wake) > 0 and math.isfinite(args.lr) and args.lr > 0
            and min(args.holdout_limit, args.steps_per_epoch) >= 0):
        p.error("invalid experiment configuration")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("requested CUDA unavailable; no fallback")
    torch.set_num_threads(2)
    xs, ys, train, held = partitions(args.data_dir)
    schedules, _ = make_schedules(args, ys.numpy(), train)
    evals = [np.asarray(held[2*t][:args.holdout_limit or None] +
                       held[2*t+1][:args.holdout_limit or None]) for t in range(args.tasks)]
    args.out.mkdir(parents=True, exist_ok=False)
    files = ("phase12_fixed_placement.py", "phase10_balance.py", "phase10_training.py",
             "replay_quota.py", "replay_utility.py", "forgetting_prediction.py",
             "compare_two_stage_consolidation.py")
    methods = ("early", "late") if args.seed % 2 == 0 else ("late", "early")
    report = {"protocol": "phase12-fixed-early-vs-late-dev-v1", "official_test_loaded": False,
              "smoke_only": bool(args.tasks < 5 or args.steps_per_epoch or args.holdout_limit),
              "primary_metric": "final development Class-IL, all 10 logits, no task ID",
              "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
              "torch": str(torch.__version__), "source_sha256": {
                  f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                  for f in files}, "config": {k:v for k,v in vars(args).items()
                  if k not in ("data_dir", "out")},
              "heldout_partition_sha256": hashlib.sha256(json.dumps(held).encode()).hexdigest(),
              "transformed_tensor_hash_audit": args.verify_transformed_batches,
              "arm_execution_order": methods, "arms": {}, "complete": False}
    for method in methods:
        report["arms"][method] = fit(args, method, xs, ys, schedules, evals, device)
        save(report, args.out)
    early, late = (report["arms"][m] for m in ("early", "late"))
    report["budget_checks"] = budget_checks(early, late, args.window)
    if not all(report["budget_checks"].values()):
        save(report, args.out)
        raise RuntimeError("matched timing budget checks failed")
    report["early_minus_late"] = {k: early[k]-late[k] for k in ("final_class_il_accuracy",
                                "final_old_accuracy", "final_last_task_accuracy", "mean_forgetting")}
    report["complete"] = True
    save(report, args.out)
    return report


if __name__ == "__main__":
    main()
