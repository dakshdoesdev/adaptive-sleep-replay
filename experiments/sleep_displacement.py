"""Phase 11: past-only actual head displacement for matched-dose timing audits."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import time
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch

from .forgetting_prediction import windows
from .replay_quota import TaskMemory, build_model, clock, data, set_seed, window_bounds
from .replay_utility import diagnostic_batch, split_indices, step
from .sleep_timing_effect import paired_timing, replay_fingerprint, summarize
from .sleep_drift_features import eligible_choices


@torch.no_grad()
def head_vector(head):
    """Copy actual classifier parameters (weights and bias), no gradient proxy."""
    return torch.cat(tuple(p.detach().float().flatten() for p in head.parameters()))


@torch.no_grad()
def displacement_features(anchor, head_now, task_origin, wake_path, i, steps, task,
                          wake_count, last_replay):
    return {"progress": i/(steps-1), "task_stage": task,
            "wake_since_replay": wake_count-last_replay if last_replay>=0 else wake_count,
            "no_replay_yet_global": int(last_replay<0),
            "relative_head_displacement": float((torch.linalg.vector_norm(head_now-anchor)
                                                /torch.linalg.vector_norm(anchor).clamp_min(1e-12)).item()),
            "relative_wake_path": float((wake_path/torch.linalg.vector_norm(task_origin)
                                        .clamp_min(1e-12)).item())}


class FeatureTimer:
    """Bounded instrumentation timing, never synchronizes between optimizer steps."""
    def __init__(self, device):
        self.device=device
        self.events=[]
        self.host_seconds=0.
        self.calls=0

    @contextmanager
    def measure(self):
        a=time.perf_counter()
        if self.device.type=="cuda":
            with torch.cuda.device(self.device):
                begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                yield
                end.record()
                self.events.append((begin,end))
        else:
            yield
        self.host_seconds+=time.perf_counter()-a
        self.calls+=1

    def summary(self):
        if self.events:
            torch.cuda.synchronize(self.device)
        return {"feature_timer_blocks":self.calls,
                "host_elapsed_seconds":self.host_seconds,
                "cuda_event_elapsed_seconds":sum(a.elapsed_time(b) for a,b in self.events)/1000
                if self.events else None,
                "measurement_note":"Host includes event instrumentation and checkpoint item transfers; CUDA event spans only feature blocks plus enqueue gaps. This is not an uninstrumented speed benchmark."}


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
    records, selected = [], {}
    head = next(m for m in reversed(list(model.modules())) if isinstance(m,torch.nn.Linear))
    timer = FeatureTimer(device)
    with timer.measure():
        anchor = head_vector(head)
    counts = {"wake_updates": 0, "master_replay_updates": 0, "probe_calls": 0,
              "probe_examples": 0, "pairs": 0, "wake_displacement_updates": 0,
              "anchor_resets": 0}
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
            chosen = set()
            with timer.measure():
                task_origin = head_vector(head)
                wake_path = task_origin.new_zeros(())
            if task:
                selected[str(task)] = eligible_choices(grid, args.horizon, args.steps_per_task,
                                                        args.checkpoints, args.seed, task)
                chosen = set(selected[str(task)])
                periodic = {grid[(lo + hi - 1) // 2]: j for j, (lo, hi) in
                            enumerate(window_bounds(len(grid), args.quota))}
                old_idx = tuple(i for c in range(2*task) for i in held[c][:args.outcome_n])
                current_idx = tuple(i for c in range(2 * task, 2 * task + 2)
                                    for i in held[c][:args.outcome_n])
                old_batch = diagnostic_batch(dataset, old_idx, device)
                current_batch = diagnostic_batch(dataset, current_idx, device)
            for i, (batch, future) in enumerate(windows(itertools.islice(loader, args.steps_per_task),
                                                        args.horizon)):
                with timer.measure():
                    before = head_vector(head)
                step(model,opt,tuple(x.to(device) for x in batch),task)
                counts["wake_updates"]+=1
                with timer.measure():
                    after=head_vector(head)
                    wake_path=wake_path+torch.linalg.vector_norm(after-before)
                counts["wake_displacement_updates"]+=1
                if i in chosen:
                    with timer.measure():
                        features=displacement_features(anchor,after,task_origin,wake_path,i,
                            args.steps_per_task,task,counts["wake_updates"],last_replay_global)
                    seed=args.seed*233327+task*809+i*37+31
                    replay=memory.old(task,args.replay_size,random.Random(seed),device)
                    aligned=tuple(tuple(x.to(device) for x in b) for b in future)
                    effect=paired_timing(model,opt,replay,aligned,task,old_batch,current_batch,
                                         delay=args.delay,penalty=args.utility_penalty,replay_seed=seed)
                    row={"seed":args.seed,"task":task,"task_step":i,"features":features,
                         "outcome_indices_sha256":digest((old_idx,current_idx)),
                         "replay_sha256":replay_fingerprint(replay),"effect":effect}
                    fout.write(json.dumps(row,allow_nan=False)+"\n")
                    fout.flush()
                    records.append(row)
                    counts["pairs"]+=1
                if i in periodic:
                    seed = args.seed * 90001 + task * 5003 + periodic[i] * 37 + 23
                    replay = memory.old(task, args.replay_size, random.Random(seed), device)
                    step(model, opt, replay, task, ace=False)
                    counts["master_replay_updates"] += 1
                    last_replay_global = counts["wake_updates"]
                    with timer.measure():
                        anchor = head_vector(head)
                    counts["anchor_resets"]+=1
                memory.admit(*batch)
    paths = ("sleep_displacement.py", "sleep_drift_features.py", "sleep_timing_effect.py", "replay_utility.py",
             "replay_quota.py", "forgetting_prediction.py", "compare_two_stage_consolidation.py")
    summary = {"protocol": "phase11-head-displacement-timing-v1", "status": "COMPLETE",
               "seed": args.seed, "smoke_only": args.synthetic or args.steps_per_task < 20,
               "official_test_loaded": False, "device": torch.cuda.get_device_name(device)
               if device.type == "cuda" else str(device), "torch": str(torch.__version__),
               "source_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                 for f in paths},
               "partition_sha256": digest(held), "config": {k: v for k, v in vars(args).items()
                                                            if k not in {"data_dir", "out"}},
               "checkpoints_precomputed":selected,"counts":counts,
               "training_indices_sha256":digest(train_ids),
               "feature_scope":("Only final classifier weights and bias. Features are measured "
                   "after current wake and before any master replay at the same slot. Anchor starts "
                   "at stream initialization; wake path restarts each task and excludes replay motion. "
                   "No feature forwards, heldout inputs, gradients or replay/outcome data feed the score."),
               "instrumentation":{"head_parameters":anchor.numel(),
                                   "extra_image_memory_slots":0,**timer.summary()},
               "elapsed_seconds":clock(device)-start,"pooled":summarize(records)}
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
    p.add_argument("--outcome-n", type=int, default=16, help="fixed outcome examples per class")
    p.add_argument("--lr", type=float, default=.03)
    p.add_argument("--utility-penalty", type=float, default=1.)
    a = p.parse_args(argv)
    if not (2 <= a.tasks <= 5 and 1 <= a.delay <= a.horizon < a.steps_per_task
            and a.candidate_every >= 1 and a.checkpoints >= 1 and a.batch_size >= 2
            and a.replay_size >= 2 and a.buffer_size % 10 == 0 and a.buffer_size >= 10
            and 1 <= a.outcome_n <= (8 if a.synthetic else 250)
            and 1 <= a.quota <= len(range(0,a.steps_per_task,a.candidate_every))
            and math.isfinite(a.lr) and a.lr > 0
            and math.isfinite(a.utility_penalty) and a.utility_penalty >= 0):
        p.error("invalid audit configuration")
    return run(a)


if __name__ == "__main__":
    main()
