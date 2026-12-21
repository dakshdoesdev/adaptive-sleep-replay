"""Paired development CLI. See notes/matched-placement.md."""
import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

from .phase10_training import BalancedMemory, Preprocess, make_schedules, partitions
from .phase10_balance import eval_dual
from .phase12_fixed_placement import hash_tensor, initialize, window_lr

ORDERS = {"alternating": "WRWRWRWR", "grouped": "WWWWRRRR"}


def run(out, data_dir, smoke):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    args = argparse.Namespace(seed=971 if smoke else 71, tasks=2 if smoke else 5,
                              epochs=1 if smoke else 6, steps_per_epoch=8 if smoke else 0,
                              batch_size=128, window=4, warmup=32, lr=.008)
    xs, ys, train, held = partitions(data_dir)
    schedules, _ = make_schedules(args, ys.numpy(), train)
    limit = 12 if smoke else None
    evals = [np.asarray(held[i][:limit] + held[i+1][:limit])
             for i in range(0, args.tasks*2, 2)]
    report = dict(config=vars(args), smoke=smoke, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), orders=ORDERS, tasks=[])
    models, opts, streams = {}, {}, {}
    for name in ORDERS:
        model, initial = initialize(args, device)
        if initial != report.setdefault("initial", initial):
            raise RuntimeError("initialization mismatch")
        models[name] = model
        opts[name] = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9,
                                     nesterov=True, weight_decay=.0005, fused=True)
        streams[name] = {k: hashlib.sha256() for k in "WR"}
    memory = BalancedMemory(500, args.seed)
    transform = Preprocess(device, args.seed*431+11, True)
    started = time.monotonic()
    for task, batches in enumerate(schedules):
        if len(batches) != (8 if smoke else 432):
            raise RuntimeError("unexpected wake budget")
        seen = set()
        row = dict(task=task, events={name: "" for name in ORDERS})
        for s in range(0, len(batches), 4):
            lr = window_lr(args, s, len(batches))
            wake = torch.as_tensor(batches[s:s+4], dtype=torch.long)
            ids = {"W": wake}
            if task:
                replay, labels = memory.draw(128, task, s//4, torch.device("cpu"))
                if not torch.equal(ys[replay], labels):
                    raise RuntimeError("replay identity mismatch")
                ids["R"] = replay.reshape(4, 32)
            payload = {k: [(i, transform(xs[i].to(device), train=True), ys[i].to(device))
                           for i in group] for k, group in ids.items()}
            for name, pattern in ORDERS.items():
                opt = opts[name]
                opt.param_groups[0]["lr"] = lr
                it = {k: iter(v) for k, v in payload.items()}
                actual = ""
                for k in pattern if task else "WWWW":
                    i, x, y = next(it[k])
                    h = streams[name][k]
                    h.update(struct.pack(">d", opt.param_groups[0]["lr"]))
                    for tensor in (i, x, y):
                        hash_tensor(h, tensor)
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.cross_entropy(models[name](x), y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError((name, task, s, actual))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(models[name].parameters(), float("inf"),
                                                   error_if_nonfinite=True)
                    opt.step()
                    actual += k
                expected = ("WR"*4 if name == "alternating" else "W"*4+"R"*4) if task else "WWWW"
                if actual != expected:
                    raise RuntimeError("event order mismatch")
                row["events"][name] += actual
            # Store source indices in the reservoir so duplicate images remain identifiable.
            flat = wake.flatten()
            memory.admit(flat, flat, ys[flat], seen)
            hashes = {n: {k: h.hexdigest() for k, h in d.items()} for n, d in streams.items()}
            if hashes["alternating"] != hashes["grouped"]:
                raise RuntimeError("stream mismatch")
        row.update(hashes=hashes, memory=memory.size())
        for name, model in models.items():
            acc, _, _ = eval_dual(model, xs, ys, evals[:task+1], transform, device, False)
            row[name] = dict(by_task=acc, aggregate=sum(acc)/len(acc),
                             old=sum(acc[:-1])/task if task else None, newest=acc[-1])
        report["tasks"].append(row)
        report["seconds"] = time.monotonic()-started
        report["peak_bytes"] = torch.cuda.max_memory_allocated()
        print(task, row["alternating"], row["grouped"], report["seconds"], report["peak_bytes"], flush=True)
        (out/"progress.json").write_text(json.dumps(report, indent=2))
    if smoke and report["peak_bytes"] >= 3.5*2**30:
        raise RuntimeError("GPU budget")
    delta = {k: round(100*(row["grouped"][k]-row["alternating"][k]), 6)
             for k in ("aggregate", "old", "newest")}
    report.update(delta_pp=delta, follow_up=None if smoke else
                  delta["aggregate"] >= 1 and min(delta.values()) >= -1)
    (out/"summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--smoke", action="store_true")
    run(**vars(parser.parse_args()))
