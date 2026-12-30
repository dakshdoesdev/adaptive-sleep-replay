"""Frozen development duration comparison. See notes/phase16-duration.md."""
import argparse
import hashlib
import math
from pathlib import Path
import time
from types import SimpleNamespace
import json

import numpy as np
import torch

from .phase10_training import BalancedMemory, Preprocess, make_schedules
from .phase10_balance import training_loss, eval_dual
from .phase12_fixed_placement import initialize, hash_tensor, model_fingerprint, window_lr
from .phase15_calibration import (TrainingOnly, SOURCES, batches, checkpoint, restore,
                                  digest, save_json, require)
from .replay_utility import split_indices

NAMES = ('joint6', 'joint12', 'er6', 'er12')


def config(smoke):
    return SimpleNamespace(seed=973 if smoke else 73, tasks=2 if smoke else 5,
                           epochs=1 if smoke else 6, steps_per_epoch=8 if smoke else 0,
                           batch_size=128, window=4, warmup=32, lr=.08)


def schedules(args, labels, train):
    short, pooled = make_schedules(args, labels, train)
    long, _ = make_schedules(SimpleNamespace(**dict(vars(args), epochs=2*args.epochs)),
                             labels, train)
    width = len(short[0])
    require(all(np.array_equal(a, b[:width]) for a, b in zip(short, long)), 'ER prefix')
    extra = np.stack(long)[:, width:].flatten()
    np.random.default_rng(args.seed*1237+154).shuffle(extra)
    plans = dict(joint6=pooled, joint12=np.concatenate([pooled, extra.reshape(pooled.shape)]),
                 er6=np.stack(short), er12=np.stack(long).reshape(-1, width, 128))
    for suffix in ('6', '12'):
        a, b = (np.sort(plans[k+suffix].ravel()) for k in ('joint', 'er'))
        require(np.array_equal(a, b) and set(a) <= set(train), 'exposure mismatch')
    return plans


def block_info(name, block, tasks):
    # Each block represents six passes of one pair, or an equally sized joint chunk.
    if name.startswith('joint'):
        return block, 432*block, 2160*(2 if name == 'joint12' else 1), block >= tasks
    if name == 'er12':
        return block//2, 432*(block % 2), 864, bool(block % 2)
    return block, 0, 432, False


def score(acc, masked, hist):
    wrong = [sum(h)-sum(h[2*i:2*i+2]) for i, h in enumerate(hist)]
    n = len(acc)
    require(len(hist) == len(masked) == n, 'readout shape')
    for a, m, h, w in zip(acc, masked, hist, wrong):
        require(0 <= a <= m <= 1 and round(a*sum(h))+w <= sum(h), 'accuracy')
    return dict(global_pct=round(100*sum(acc)/n, 6),
                old_pct=round(100*sum(acc[:-1])/(n-1), 6) if n > 1 else None,
                newest_pct=round(100*acc[-1], 6), masked_pct=round(100*sum(masked)/n, 6),
                cross_task_errors=sum(wrong), cross_by_pair=wrong)


def decision(ends):
    def delta(pair, key='global_pct'):
        return round(ends[pair+'12'][key]-ends[pair+'6'][key], 6)
    old, new = delta('er', 'old_pct'), delta('er', 'newest_pct')
    return dict(er_pp=delta('er'), er_old_pp=old, er_newest_pp=new,
                joint_pp=delta('joint'), joint_gain=delta('joint') >= 2,
                joint_above_90=ends['joint12']['global_pct'] > 90,
                replicate_er=delta('er') >= 2 and old > 0 and new >= -1)


def run_arm(name, args, schedule, data, out, start):
    xs, ys, held = data
    device = torch.device('cuda')
    joint = name.startswith('joint')
    torch.cuda.reset_peak_memory_stats()
    model, initial = initialize(args, device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9,
                          nesterov=True, weight_decay=.0005, fused=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
    pre = Preprocess(device, args.seed*431+11, True)
    rng = torch.Generator(device=device)
    memory = BalancedMemory(0 if joint else 500, args.seed)
    r = dict(initial=initial, tasks=[], updates=0, wake=0, replay=0, skips=0, probes=0)
    for i, block in enumerate(schedule):
        then = time.monotonic()
        t, offset, horizon, extra = block_info(name, i, args.tasks)
        if joint or not extra:
            seen = set()
        hashes = {k: hashlib.sha256() for k in ('wake', 'old', 'rates')}
        drawn = set()
        for s in range(0, len(block), 4):
            require(time.monotonic()-start < 4800, 'deadline')
            lr = window_lr(args, offset+s, horizon)
            opt.param_groups[0]['lr'] = lr
            ids = torch.as_tensor(block[s:s+4].reshape(-1), dtype=torch.long)
            # Additional passes must not advance the original crop generator.
            gen = rng.manual_seed(10000000+args.seed*10000+i*500+s) if extra else None
            wake = (pre(xs[ids].to(device), train=True, generator=gen), ys[ids].to(device))
            for tensor in (ids, *wake):
                hash_tensor(hashes['wake'], tensor)
            old = None
            if not joint and t:
                band = ((len(block) if extra else 0)+s)//4
                rid, labels = memory.draw(128, t, band, torch.device('cpu'))
                require(torch.equal(ys[rid], labels) and int(labels.max()) < 2*t, 'old labels')
                rng.manual_seed(args.seed*10007+t*1409+band)
                old = (pre(xs[rid].to(device), train=True, generator=rng), labels.to(device))
                drawn.update(rid.tolist())
                for tensor in (rid, *old):
                    hash_tensor(hashes['old'], tensor)
            for j, (x, y, nw) in enumerate(batches('joint' if joint else 'er500', wake, old)):
                require(nw == 128 and len(y) == (160 if old else 128), 'batch shape')
                for src, part, size in ((wake, slice(0, nw), 128), (old, slice(nw, None), 32)):
                    if src:
                        for value, expected in zip((x, y), src):
                            require(torch.equal(value[part], expected[j*size:(j+1)*size]),
                                    'delivery mismatch')
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(x)
                    loss = (torch.nn.functional.cross_entropy(logits, y) if joint else
                            training_loss(logits, y[:nw], y[nw:], t, 'class_balanced', 4))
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
            if not joint:
                memory.admit(ids, ids, ys[ids], seen)
        require(all(torch.isfinite(v).all().item() for v in model.state_dict().values()),
                'nonfinite state')
        acc, masked, hist = eval_dual(model, xs, ys, held if joint else held[:t+1], pre, device, True)
        slots = [int(idx) for c in sorted(memory.slots) for idx in memory.slots[c]]
        row = dict(block=i, by_task=acc, masked=masked, hist=hist, metrics=score(acc, masked, hist),
                   updates=r['updates'], wake=r['wake'], replay=r['replay'], unique_old=len(drawn),
                   memory=len(slots), slots=digest(np.asarray(slots, dtype='<i8').tobytes()),
                   ids=digest(block.tobytes()), hashes={k: v.hexdigest() for k,v in hashes.items()},
                   seconds=time.monotonic()-then)
        r['tasks'].append(row)
        meta = dict(arm=name, next_block=i+1, seed=args.seed, state=model_fingerprint(model))
        path = out/(name+'.pt')
        sha = checkpoint(path, model, opt, scaler, pre, memory, meta)
        r.update(checkpoint=meta, checkpoint_sha256=sha, peak=torch.cuda.max_memory_allocated())
        if i+1 == args.tasks and name.endswith('12'):
            (out/(name+'-mid.pt')).hardlink_to(path)
            r['mid_sha256'] = sha
        if args.steps_per_epoch or i == len(schedule)-1:
            with torch.no_grad():
                next(model.parameters()).zero_()
            require(restore(path, sha, model, opt, scaler, pre, memory) == meta and
                    model_fingerprint(model) == meta['state'], 'restore failed')
        save_json(out/(name+'.json'), r)
        print(name, i+1, r['updates'], row['metrics']['global_pct'], round(time.monotonic()-start, 1),
              flush=True)
    return r


def audit(arms, plans, args):
    require(tuple(arms) == NAMES and len({r['initial'] for r in arms.values()}) == 1, 'arms')
    width = args.steps_per_epoch or 432
    for name, r in arms.items():
        joint = name.startswith('joint')
        count = args.tasks * (2 if name.endswith('12') else 1)
        require(len(r['tasks']) == count and r['skips'] == r['probes'] == 0
                and r['peak'] < 3.5*2**30, 'blocks or resources')
        replay = 0
        for i, row in enumerate(r['tasks']):
            t, offset, horizon, extra = block_info(name, i, args.tasks)
            replay += 32*width if not joint and t else 0
            updates = (i+1)*width
            require(row['updates'] == updates and row['wake'] == updates*128
                    and row['replay'] == replay, 'dose')
            require(row['memory'] == (0 if joint else (t+1)*100), 'slots')
            require(row['ids'] == digest(plans[name][i].tobytes()), 'schedule')
            rates = ''.join(window_lr(args, offset+s, horizon).hex() for s in range(width))
            require(row['hashes']['rates'] == digest(rates.encode()), 'rates')
            require(len(row['by_task']) == (args.tasks if joint else t+1)
                    and all(sum(h) == (24 if args.steps_per_epoch else 500) for h in row['hist'])
                    and row['metrics'] == score(row['by_task'], row['masked'], row['hist']),
                    'evaluation')
        require((r['wake'], r['replay'], r['updates']) == (updates*128, replay, updates), 'totals')
    old_equal = []
    for kind in ('joint', 'er'):
        for i, row in enumerate(arms[kind+'6']['tasks']):
            long = arms[kind+'12']['tasks'][i if kind == 'joint' else 2*i]
            require(long['hashes']['wake'] == row['hashes']['wake'], 'wake prefix')
            if kind == 'er' and i:
                old_equal.append(long['hashes']['old'] == row['hashes']['old'])
    return old_equal


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--smoke', action='store_true')
    opts = p.parse_args(argv)
    start = time.monotonic()
    torch.set_num_threads(2)
    require(torch.cuda.is_available(), 'CUDA required')
    args = config(opts.smoke)
    opts.out.mkdir(exist_ok=False, parents=True)
    ds = TrainingOnly(opts.data_dir, train=True, download=False)
    ys = torch.tensor(ds.targets)
    train, held = split_indices(ys.numpy(), False)
    require(len(train) == 47500 and not set(train).intersection(i for h in held for i in h),
            'partition')
    limit = 12 if opts.smoke else None
    evals = [np.asarray(held[i][:limit]+held[i+1][:limit]) for i in range(0, 2*args.tasks, 2)]
    data = torch.from_numpy(ds.data).permute(0, 3, 1, 2), ys, evals
    plans = schedules(args, ys.numpy(), train)
    src = Path(__file__).parent
    report = dict(smoke=opts.smoke, short_config=vars(args), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), holdout=digest(json.dumps(held).encode()),
                  protocol=digest((src.parent/'notes/phase16-duration.md').read_bytes()),
                  sources={f: digest((src/(f+'.py')).read_bytes())
                           for f in (*SOURCES, 'phase16_duration')}, arms={})
    save_json(opts.out/'manifest.json', report)
    for name in NAMES:
        report['arms'][name] = run_arm(name, args, plans[name], data, opts.out, start)
    report['er_replay_prefix_equal'] = audit(report['arms'], plans, args)
    if not opts.smoke:
        report['decision'] = decision({n: a['tasks'][-1]['metrics'] for n,a in report['arms'].items()})
    report['seconds'] = time.monotonic()-start
    require(report['seconds'] < 4800, 'deadline')
    report['complete'] = True
    save_json(opts.out/'summary.json', report)


if __name__ == '__main__':
    main()
