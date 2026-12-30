"""One frozen ER6 replacement vs shuffled-window pilot. See notes/phase17-coverage.md."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys
import time

import numpy as np
import torch

from . import phase16_duration as base
from .phase10_training import BalancedMemory, Preprocess
from .phase10_balance import training_loss, eval_dual
from .phase12_fixed_placement import initialize, hash_tensor, model_fingerprint, window_lr
from .phase15_calibration import (TrainingOnly, batches, checkpoint, restore,
                                  digest, save_json, require)
from .replay_utility import split_indices

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('replacement', 'cycle')


def moments(n, m):
    """Expected (unique, population variance) under replacement and cycles."""
    require(n > 0 and m >= 0, 'pool or dose')
    r = m % n
    return ((n*(1-(1-1/n)**m), m/n*(1-1/n)),
            (min(m, n), (r/n)*(1-r/n)))


def cycle_positions(n, m, key):
    require(0 < n <= 50, 'resident class size')
    rng = random.Random(key)
    order = bytearray(range(n))
    for j in range(m):
        if j % n == 0:
            rng.shuffle(order)
        yield order[j % n]


def draw(memory, name, task, band):
    if name == 'replacement':
        return memory.draw(128, task, band, torch.device('cpu'))
    require(name == 'cycle', 'arm')
    keys = sorted(c for c in memory.slots if c < 2*task)
    require(len(keys) == 2*task and task > 0, 'old pool')
    random.Random(memory.seed*11261 + 4099*task + 31*band).shuffle(keys)
    width = len(keys)
    labels = [keys[j % width] for j in range(128)]
    images = [None]*128
    for offset, c in enumerate(keys):
        pool = memory.slots[c]
        positions = range(offset, 128, width)
        key = f'phase17/{memory.seed}/{task}/{band}/{c}'
        for j, slot in zip(positions, cycle_positions(len(pool), len(positions), key)):
            images[j] = pool[slot]
    return torch.stack(images), torch.tensor(labels)


def old_pool(memory, task):
    return {c: tuple(map(int, memory.slots[c])) for c in range(2*task)}


def exposure(ids, pool):
    count = Counter(ids)
    require(count.keys() <= set(pool) and len(set(pool)) == len(pool), 'membership')
    v = [count[x] for x in pool]
    avg = len(ids)/len(v)
    return (len(count), len(ids)-len(count), mean((x-avg)**2 for x in v), max(v)-min(v))


def coverage(name, pool, draws):
    if not pool:
        require(not draws, 'unexpected replay')
        return None
    require(draws, 'missing replay')
    classes = {}
    for c, slots in pool.items():
        windows, full = [], []
        for ids, labels in draws:
            xs = [x for x, y in zip(ids, labels) if y == c]
            first = len({x for x, y in zip(ids[:32], labels[:32]) if y == c})
            u, repeats, var, gap = exposure(xs, slots)
            if name == 'cycle':
                distinct, v = moments(len(slots), len(xs))[1]
                require(u == distinct and gap <= 1 and abs(var-v) < 1e-10, 'cycle bound')
            windows.append([first, u, repeats, var, gap])
            full.extend(xs)
        classes[str(c)] = dict(requests=len(full), unique32=mean(w[0] for w in windows),
                               unique128=mean(w[1] for w in windows),
                               repeats=mean(w[2] for w in windows),
                               variance=mean(w[3] for w in windows),
                               mean_gap=mean(w[4] for w in windows),
                               worst_gap=max(w[4] for w in windows),
                               task_unique_repeats_variance_gap=list(exposure(full, slots)))
    return dict(classes=classes, windows=len(draws),
                **{k: sum(a[k] for a in classes.values()) for k in
                   ('unique32', 'unique128', 'repeats')},
                variance=mean(a['variance'] for a in classes.values()),
                worst_gap=max(a['worst_gap'] for a in classes.values()))


def summary(arms):
    result = {}
    for name in ARMS:
        rows = [t['coverage'] for t in arms[name]['tasks'][1:]]
        result[name] = {k: mean(r[k] for r in rows)
                        for k in ('unique32', 'unique128', 'repeats', 'variance')}
        result[name]['worst_gap'] = max(r['worst_gap'] for r in rows)
    a, b = (result[k] for k in ARMS)
    require(b['unique128'] > a['unique128'] and b['variance'] < a['variance']
            and b['worst_gap'] <= 1, 'failed manipulation')
    return result


def decision(a, b):
    delta = {k: round(b['metrics'][k]-a['metrics'][k], 6) for k in
             ('global_pct', 'old_pct', 'newest_pct', 'masked_pct', 'cross_task_errors')}
    pairs = [round((y-x)*100, 6) for x,y in zip(a['by_task'], b['by_task'])]
    require(len(pairs) == 5, 'full pilot only')
    return dict(**delta, pairs=pairs, replicate=delta['global_pct'] >= 1 and
                delta['old_pct'] > 0 and delta['newest_pct'] >= -1 and min(pairs[:2]) >= -2)


def setup(smoke, data_dir):
    args = base.config(smoke)
    args.seed = 978 if smoke else 78
    ds = TrainingOnly(data_dir, train=True, download=False)
    ys = torch.tensor(ds.targets)
    train, held = split_indices(ys.numpy(), False)
    require(len(train) == 47500 and not set(train).intersection(i for h in held for i in h), 'split')
    limit = 12 if smoke else None
    evals = [np.asarray(held[i][:limit]+held[i+1][:limit]) for i in range(0, 2*args.tasks, 2)]
    data = torch.from_numpy(ds.data).permute(0, 3, 1, 2), ys, evals
    schedule = base.schedules(args, ys.numpy(), train)['er6']
    origin = json.loads((ROOT/'artifacts/phase16_replication/77/summary.json').read_text())
    for k, sha in origin['sources'].items():
        require(digest((ROOT/'experiments'/(k+'.py')).read_bytes()) == sha, 'source '+k)
    require(digest(json.dumps(held).encode()) == origin['holdout'], 'holdout')
    provenance = dict(holdout=origin['holdout'], sources=origin['sources'],
                      runner=digest(Path(__file__).read_bytes()),
                      registration=digest((ROOT/'notes/phase17-coverage.md').read_bytes()),
                      torch=origin['torch'], gpu=origin['gpu'], config=vars(args), smoke=smoke)
    return args, data, schedule, provenance


def fingerprint(pool):
    return digest(np.asarray([int(x) for c in sorted(pool) for x in pool[c]], dtype='<i8').tobytes())


def trace(hashes, ids, labels):
    hash_tensor(hashes['replay_ids'], ids)
    hash_tensor(hashes['labels'], labels)
    return ids.tolist(), labels.tolist()


def run_arm(name, args, schedule, data, out, start):
    xs, ys, held = data
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    model, initial = initialize(args, device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9,
                          nesterov=True, weight_decay=.0005, fused=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
    pre = Preprocess(device, args.seed*431+11, True)
    rng = torch.Generator(device=device)
    memory = BalancedMemory(500, args.seed)
    r = dict(initial=initial, tasks=[], updates=0, wake=0, replay=0, skips=0, probes=0)
    for i, block in enumerate(schedule):
        then = time.monotonic()
        seen = set()
        pool = old_pool(memory, i)
        draws = []
        sampler_seconds = 0.
        hashes = {k: hashlib.sha256() for k in
                  ('wake', 'old', 'rates', 'labels', 'replay_ids', 'crop_rng', 'admissions')}
        drawn = set()
        for s in range(0, len(block), 4):
            require(time.monotonic()-start < 3600, 'deadline')
            lr = window_lr(args, s, 432)
            opt.param_groups[0]['lr'] = lr
            ids = torch.as_tensor(block[s:s+4].reshape(-1), dtype=torch.long)
            wake = (pre(xs[ids].to(device), train=True), ys[ids].to(device))
            for tensor in (ids, *wake):
                hash_tensor(hashes['wake'], tensor)
            old = None
            if i:
                band = s//4
                sampled = time.perf_counter()
                rid, labels = draw(memory, name, i, band)
                sampler_seconds += time.perf_counter()-sampled
                draws.append(trace(hashes, rid, labels))
                require(torch.equal(ys[rid], labels) and int(labels.max()) < 2*i, 'old labels')
                rng.manual_seed(args.seed*10007+i*1409+band)
                hash_tensor(hashes['crop_rng'], rng.get_state())
                old = (pre(xs[rid].to(device), train=True, generator=rng), labels.to(device))
                hash_tensor(hashes['crop_rng'], rng.get_state())
                drawn.update(rid.tolist())
                for tensor in (rid, *old):
                    hash_tensor(hashes['old'], tensor)
            for j, (x, y, nw) in enumerate(batches('er500', wake, old)):
                require(nw == 128 and len(y) == (160 if old else 128), 'batch shape')
                for src, part, size in ((wake, slice(0, nw), 128), (old, slice(nw, None), 32)):
                    if src:
                        for value, expected in zip((x, y), src):
                            require(torch.equal(value[part], expected[j*size:(j+1)*size]),
                                    'delivery mismatch')
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(x)
                    loss = training_loss(logits, y[:nw], y[nw:], i, 'class_balanced', 4)
                require(math.isfinite(loss.item()), f'nonfinite {name} {i} {s+j}')
                scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < scale:
                    raise RuntimeError(f'AMP skip {name} {i} {s+j}')
                hashes['rates'].update(lr.hex().encode())
                r['updates'] += 1
                r['wake'] += nw
                r['replay'] += len(y)-nw
            memory.admit(ids, ids, ys[ids], seen)
            hashes['admissions'].update(bytes.fromhex(fingerprint(memory.slots)))
        require(old_pool(memory, i) == pool, 'old pool changed')
        require(all(torch.isfinite(v).all().item() for v in model.state_dict().values()),
                'nonfinite state')
        acc, masked, hist = eval_dual(model, xs, ys, held[:i+1], pre, device, True)
        slots = [int(idx) for c in sorted(memory.slots) for idx in memory.slots[c]]
        row = dict(block=i, by_task=acc, masked=masked, hist=hist, metrics=base.score(acc, masked, hist),
                   updates=r['updates'], wake=r['wake'], replay=r['replay'], unique_old=len(drawn),
                   sampler_seconds=sampler_seconds, coverage=coverage(name, pool, draws),
                   memory=len(slots), slots=digest(np.asarray(slots, dtype='<i8').tobytes()),
                   ids=digest(block.tobytes()), hashes={k: v.hexdigest() for k,v in hashes.items()},
                   seconds=time.monotonic()-then)
        r['tasks'].append(row)
        meta = dict(arm=name, next_block=i+1, seed=args.seed, state=model_fingerprint(model))
        path = out/(name+'.pt')
        sha = checkpoint(path, model, opt, scaler, pre, memory, meta)
        r.update(checkpoint=meta, checkpoint_sha256=sha, peak=torch.cuda.max_memory_allocated())
        if args.steps_per_epoch or i == len(schedule)-1:
            with torch.no_grad():
                next(model.parameters()).zero_()
            require(restore(path, sha, model, opt, scaler, pre, memory) == meta and
                    model_fingerprint(model) == meta['state'], 'restore failed')
        require(r['peak'] < 3.5*2**30, 'memory peak')
        save_json(out/(name+'.json'), r)
        print(name, i+1, r['updates'], row['metrics']['global_pct'], round(time.monotonic()-start, 1),
              flush=True)
    return r


def verify_pair(report, args, schedule):
    arms = report['arms']
    require(tuple(arms) == ARMS, 'arms')
    a, b = arms.values()
    require(a['initial'] == b['initial'], 'initialization')
    width = args.steps_per_epoch or 432
    for r in arms.values():
        require(r['probes'] == r['skips'] == 0 and r['peak'] < 3.5*2**30, 'resource')
        require(len(r['tasks']) == args.tasks, 'incomplete')
        for i, row in enumerate(r['tasks']):
            updates = (i+1)*width
            require((row['updates'], row['wake'], row['replay']) ==
                    (updates, 128*updates, i*width*32), 'dose')
            require(row['block'] == i and row['memory'] == (i+1)*100
                    and row['ids'] == digest(schedule[i].tobytes()), 'task')
            rates = ''.join(window_lr(args, s-s%4, 432).hex() for s in range(width))
            require(row['hashes']['rates'] == digest(rates.encode()), 'rates')
            require(len(row['hist']) == i+1 and
                    all(sum(h) == (24 if args.steps_per_epoch else 500) for h in row['hist'])
                    and row['metrics'] == base.score(row['by_task'], row['masked'], row['hist']),
                    'evaluation')
        require(all(r[k] == row[k] for k in ('updates', 'wake', 'replay')), 'totals')
    for i, (u, v) in enumerate(zip(a['tasks'], b['tasks'])):
        require(u['slots'] == v['slots'], 'residents')
        for key in ('wake', 'labels', 'rates', 'crop_rng', 'admissions'):
            require(u['hashes'][key] == v['hashes'][key], 'mismatch '+key)
        for key in ('old', 'replay_ids'):
            require((u['hashes'][key] != v['hashes'][key]) == bool(i), 'intervention '+key)
    return summary(arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--out', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--seed', type=int, choices=[78])
    opt = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    args, data, schedule, report = setup(opt.smoke, opt.data_dir)
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == report['gpu']
            and str(torch.__version__) == report['torch'], 'environment')
    opt.out.mkdir(exist_ok=False, parents=True)
    report.update(arms={}, permutation_bytes=sys.getsizeof(bytearray(range(50))),
                  random_bytes=sys.getsizeof(random.Random(0)))
    save_json(opt.out/'manifest.json', report)
    for name in ARMS:
        report['arms'][name] = run_arm(name, args, schedule, data, opt.out, start)
    report['coverage'] = verify_pair(report, args, schedule)
    if not opt.smoke:
        report['decision'] = decision(*(r['tasks'][-1] for r in report['arms'].values()))
    report.update(complete=True, seconds=time.monotonic()-start)
    save_json(opt.out/'summary.json', report)


if __name__ == '__main__':
    main()
