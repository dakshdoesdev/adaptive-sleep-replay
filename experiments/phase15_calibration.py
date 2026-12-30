"""One development calibration. See notes/phase15-calibration.md."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from .phase10_balance import eval_dual, training_loss
from .phase10_training import BalancedMemory, Preprocess, make_schedules
from .phase12_fixed_placement import initialize, model_fingerprint, hash_tensor, window_lr
from .replay_utility import split_indices

ARMS = dict(joint=0, er500=500, er2000=2000, mixed=500, dedicated=500)
SOURCES = ('phase15_calibration', 'phase12_fixed_placement', 'phase10_training',
           'phase10_balance', 'replay_quota', 'replay_utility', 'forgetting_prediction',
           'compare_two_stage_consolidation')


class TrainingOnly(CIFAR10):
    # Limit torchvision integrity checks to the training files as well.
    test_list = []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def config(smoke):
    return SimpleNamespace(seed=972 if smoke else 72, tasks=2 if smoke else 5,
                           epochs=1 if smoke else 6, steps_per_epoch=8 if smoke else 0,
                           batch_size=128, window=4, warmup=32, lr=.08)


def layout(name, replay):
    if not replay:
        return [(128, 0)] * 4
    if name.startswith('er'):
        return [(128, 32)] * 4
    if name == 'mixed':
        return [(102, 26)] * 3 + [(103, 25)] * 2
    require(name == 'dedicated', 'unknown replay layout')
    return [(128, 0)] * 4 + [(0, 128)]


def batches(name, wake, old):
    i = j = 0
    for nw, nr in layout(name, old is not None):
        x, y = (a[i:i+nw] for a in wake)
        if nr:
            x = torch.cat((x, old[0][j:j+nr])).contiguous(memory_format=torch.channels_last)
            y = torch.cat((y, old[1][j:j+nr]))
        yield x, y, nw
        i += nw
        j += nr
    require(i == len(wake[1]) and j == (len(old[1]) if old else 0), 'unused samples')


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def checkpoint(path, model, opt, scaler, pre, memory, metadata):
    """Keep one local task-boundary state per arm. Reservoir entries are source IDs."""
    state = dict(metadata=metadata, model=model.state_dict(), optimizer=opt.state_dict(),
                 scaler=scaler.state_dict(), augmentation=pre.generator.get_state(),
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                 slots=memory.slots, seen=memory.seen,
                 reservoir_rng=[g.getstate() for g in memory.rng])
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)
    return digest(path.read_bytes())


def restore(path, sha, model, opt, scaler, pre, memory):
    require(digest(path.read_bytes()) == sha, 'checkpoint changed')
    state = torch.load(path, weights_only=True, map_location='cpu')
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    pre.generator.set_state(state['augmentation'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])
    memory.slots, memory.seen = state['slots'], state['seen']
    for rng, saved in zip(memory.rng, state['reservoir_rng']):
        rng.setstate(saved)
    return state['metadata']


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
    memory = BalancedMemory(ARMS[name], args.seed)
    joint = name == 'joint'
    report = dict(initial=initial, capacity=ARMS[name], tasks=[], updates=0,
                  wake=0, replay=0, skips=0, probes=0)
    archive = out / (name+'.pt')
    for t, block in enumerate(schedule):
        then = time.monotonic()
        active = t > 0 and not joint
        seen, drawn = set(), set()
        hashes = {k: hashlib.sha256() for k in ('wake', 'replay', 'rates')}
        for s in range(0, len(block), 4):
            require(time.monotonic()-start < 5100, 'time cap')
            lr = window_lr(args, 432*t+s if joint else s, 2160 if joint else 432)
            opt.param_groups[0]['lr'] = lr
            ids = torch.as_tensor(block[s:s+4].reshape(-1), dtype=torch.long)
            wake = (pre(xs[ids].to(device), train=True), ys[ids].to(device))
            hash_tensor(hashes['wake'], ids)
            old = None
            if active:
                rid, labels = memory.draw(128, t, s//4, torch.device('cpu'))
                require(torch.equal(ys[rid], labels) and int(labels.max()) < 2*t, 'invalid replay')
                drawn.update(rid.tolist())
                hash_tensor(hashes['replay'], rid)
                rng.manual_seed(args.seed*10007+t*1409+s//4)
                old = (pre(xs[rid].to(device), train=True, generator=rng), labels.to(device))

            # Hash actual delivered tensors after reassembling the two streams.
            delivered = [[], []]
            for x, y, nw in batches(name, wake, old):
                delivered[0].append((x[:nw], y[:nw]))
                delivered[1].append((x[nw:], y[nw:]))
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(x)
                    if name.startswith('er'):
                        loss = training_loss(logits, y[:nw], y[nw:], t, 'class_balanced', 4)
                    else:
                        loss = torch.nn.functional.cross_entropy(logits, y)
                require(math.isfinite(loss.item()), f'{name} nonfinite task {t} step {s}')
                scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < scale:
                    report['skips'] += 1
                    raise RuntimeError(f'{name} AMP skip task {t} window {s//4}, abort')
                hashes['rates'].update(lr.hex().encode())
                report['updates'] += 1
                report['wake'] += nw
                report['replay'] += len(y)-nw
            for key, parts, expected in zip(('wake', 'replay'), delivered, (wake, old)):
                if expected is not None:
                    for group, tensor in zip(zip(*parts), expected):
                        actual = torch.cat(group)
                        require(torch.equal(actual, tensor), 'within-stream order changed')
                        hash_tensor(hashes[key], actual)
            if not joint:
                memory.admit(ids, ids, ys[ids], seen)
        require(all(torch.isfinite(v).all().item() for v in model.state_dict().values()),
                'nonfinite model')
        acc, masked, hist = eval_dual(model, xs, ys, held if joint else held[:t+1], pre, device, True)
        saved_ids = [int(i) for c in sorted(memory.slots) for i in memory.slots[c]]
        require(len(saved_ids) == len(set(saved_ids)), 'duplicate reservoir ID')
        row = dict(task=t, by_task=acc, mean=sum(acc)/len(acc), masked=masked,
                   hist=hist, unique_replay=len(drawn), memory=memory.size(),
                   slots=digest(np.asarray(saved_ids, dtype='<i8').tobytes()),
                   hashes={k: h.hexdigest() for k, h in hashes.items()},
                   seconds=time.monotonic()-then, updates=report['updates'])
        report['tasks'].append(row)
        meta = dict(arm=name, next_task=t+1, seed=args.seed, state=model_fingerprint(model))
        sha = checkpoint(archive, model, opt, scaler, pre, memory, meta)
        report.update(checkpoint=meta, checkpoint_sha256=sha, peak=torch.cuda.max_memory_allocated())
        if args.steps_per_epoch:
            with torch.no_grad():
                next(model.parameters()).zero_()
            require(restore(archive, sha, model, opt, scaler, pre, memory) == meta
                    and model_fingerprint(model) == meta['state'], 'smoke restore failed')
        save_json(out/(name+'.json'), report)
        print(name, t+1, round(row['mean']*100, 3), row['memory'], row['unique_replay'],
              round(time.monotonic()-start, 1), flush=True)
    return report


def audit(arms, smoke):
    tasks, steps = (2, 8) if smoke else (5, 432)
    require(list(arms) == list(ARMS), 'incomplete arm order')
    require(len({r['initial'] for r in arms.values()}) == 1, 'initial state mismatch')
    for name, r in arms.items():
        require(len(r['tasks']) == tasks and r['capacity'] == ARMS[name], 'task or memory config')
        require(r['wake'] == 128*steps*tasks and
                r['replay'] == (0 if name == 'joint' else 32*steps*(tasks-1)), 'exposure')
        require(r['skips'] == r['probes'] == 0 and r['peak'] < 3.5*2**30, 'skip, probe or VRAM')
        for t, row in enumerate(r['tasks']):
            require(row['memory'] == ARMS[name]*(t+1)//5, 'occupancy')
            updates = steps*(t+1) + (steps*t//4 if name in ('mixed', 'dedicated') else 0)
            require(row['updates'] == updates and row['task'] == t, 'updates')
            require(all(sum(h) == (24 if smoke else 500) for h in row['hist']), 'denominator')
            require(len(row['by_task']) == (tasks if name == 'joint' else t+1), 'evaluation')
            if name != 'joint':
                base = arms['er500']['tasks'][t]
                require(row['hashes']['wake'] == base['hashes']['wake'], 'wake mismatch')
                if name != 'er2000':
                    require(row['hashes']['replay'] == base['hashes']['replay']
                            and row['slots'] == base['slots'], 'old stream mismatch')
                pair = 'er500' if name.startswith('er') else 'mixed'
                require(row['hashes']['rates'] == arms[pair]['tasks'][t]['hashes']['rates'],
                        'LR mismatch')
        require(r['updates'] == updates, 'total updates')


def endpoints(arms):
    result = {}
    for name, report in arms.items():
        row = report['tasks'][-1]
        acc = row['by_task']
        n = len(acc)
        wrong_task = sum(sum(h)-sum(h[2*t:2*t+2]) for t, h in enumerate(row['hist']))
        total = sum(map(sum, row['hist']))
        result[name] = dict(global_pct=round(100*sum(acc)/n, 6),
                            first_four_pct=round(100*sum(acc[:-1])/(n-1), 6),
                            last_pct=round(100*acc[-1], 6),
                            masked_pct=round(100*sum(row['masked'])/n, 6),
                            cross_task_errors=wrong_task, images=total)
    def diff(a, b, k='global_pct'):
        return round(result[a][k]-result[b][k], 6)
    memory = diff('er2000', 'er500')
    grouping = diff('dedicated', 'mixed')
    return dict(percent=result, joint_gap_pp=diff('joint', 'er500'), capacity_pp=memory,
                grouping_pp=grouping, schedule_first=result['joint']['global_pct'] < 90,
                memory_flag=memory >= 2 and diff('er2000', 'er500', 'first_four_pct') > 0,
                grouping_flag=grouping >= 1 and all(diff('dedicated', 'mixed', k) >= -1
                                                     for k in ('first_four_pct', 'last_pct')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    opts = parser.parse_args(argv)
    start = time.monotonic()
    torch.set_num_threads(2)
    require(torch.cuda.is_available(), 'CUDA required')
    args = config(opts.smoke)
    out = opts.out
    out.mkdir(exist_ok=False, parents=True)
    ds = TrainingOnly(opts.data_dir, train=True, download=False)
    xs = torch.from_numpy(ds.data).permute(0, 3, 1, 2)
    ys = torch.tensor(ds.targets)
    train, held = split_indices(ys.numpy(), False)
    require(len(train) == 47500 and not set(train).intersection(i for h in held for i in h),
            'partition mismatch')
    limit = 12 if opts.smoke else None
    evals = [np.asarray(held[t][:limit]+held[t+1][:limit]) for t in range(0, 2*args.tasks, 2)]
    tasks, joint = make_schedules(args, ys.numpy(), train)
    multiset = np.sort(np.asarray(tasks).flatten())
    require(np.array_equal(multiset, np.sort(joint.flatten())), 'joint multiset mismatch')
    source = Path(__file__).parent
    report = dict(smoke=opts.smoke, config=vars(args), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), train_only=True,
                  holdout=digest(json.dumps(held).encode()), multiset=digest(multiset.tobytes()),
                  protocol=digest((source.parent/'notes/phase15-calibration.md').read_bytes()),
                  sources={f: digest((source/(f+'.py')).read_bytes()) for f in SOURCES}, arms={})
    save_json(out/'manifest.json', report)
    for name in ARMS:
        report['arms'][name] = run_arm(name, args, joint if name == 'joint' else tasks,
                                       (xs, ys, evals), out, start)
    audit(report['arms'], opts.smoke)
    report['seconds'] = time.monotonic()-start
    require(report['seconds'] < 5100, 'time cap')
    if not opts.smoke:
        report['endpoints'] = endpoints(report['arms'])
    report['complete'] = True
    save_json(out/'summary.json', report)


if __name__ == '__main__':
    main()
