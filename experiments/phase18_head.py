"""Frozen Phase 18 ER6 triplets. See notes/phase18-registration.md."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from . import phase16_duration as base, phase17_coverage as pilot
from . import audit_phase17 as audit, phase18_projection as proj
from .phase10_training import BalancedMemory, Preprocess
from .phase10_balance import training_loss, eval_dual
from .phase12_fixed_placement import initialize, hash_tensor, model_fingerprint, window_lr
from .phase15_calibration import batches, checkpoint, restore, digest, save_json, require
from .phase17_coverage import old_pool, trace, fingerprint, coverage

ORDERS = {83:'ABC', 84:'BCA', 85:'CAB', 86:'CBA'}
SMOKE = 983
ROOT = pilot.ROOT


def setup(seed, data_dir):
    require(seed in ORDERS or seed == SMOKE, 'seed')
    smoke = seed == SMOKE
    args, data, _, r = pilot.setup(smoke, data_dir)
    origin = ROOT/'artifacts/phase17_coverage/78'
    previous = json.loads((origin/'summary.json').read_text())
    for key in ('runner', 'registration', 'sources', 'holdout', 'torch', 'gpu'):
        require(r[key] == previous[key], 'ER6 provenance '+key)
    require(digest(Path(audit.__file__).read_bytes()) ==
            json.loads((origin/'cpu.json').read_text())['verifier'], 'audit provenance')
    args.seed = seed
    labels = data[1].numpy()
    train, _ = pilot.split_indices(labels, False)
    schedule = base.schedules(args, labels, train)['er6']
    files = ['notes/phase18-head-comparison-draft.md', 'notes/phase18-registration.md',
             'experiments/phase18_head.py', 'experiments/phase18_projection.py',
             'experiments/audit_phase17.py', 'experiments/phase17_replication.py']
    hashes = {k:digest((ROOT/k).read_bytes()) for k in files}
    require(hashes[files[0]] == '769a50cde05c5b333c52cd9cfcda97167beaa1ccf9b785d15fa45680dbfc97ad',
            'design changed')
    r.update(phase18=hashes, config=vars(args), order=ORDERS.get(seed,'ABC'),
             er6_runner=r.pop('runner'), er6_registration=r.pop('registration'))
    return args, data, schedule, r


def confusion(hist):
    cut = 2*(len(hist)-1)
    return dict(old_to_new=sum(sum(h[cut:cut+2]) for h in hist[:-1]),
                new_to_old=sum(hist[-1][:cut]),
                old_to_other_old=sum(sum(h[:cut])-sum(h[2*j:2*j+2]) for j,h in enumerate(hist[:-1])))


def readout(model, xs, ys, held, pre, device):
    """Observe the original eval_dual forward, then reduce the losses from its exact logits."""
    chunks = []
    def capture(_, inputs, output):
        chunks.append(output.detach())
    hook = model.fc.register_forward_hook(capture)
    try:
        acc, masked, hist = eval_dual(model, xs, ys, held, pre, device, True)
    finally:
        hook.remove()
    z = torch.cat(chunks)
    y = ys[np.concatenate(held)].to(device)
    require(len(y) == len(z) and torch.isfinite(z).all(), 'eval')
    paired = proj.losses(z, y).reshape(len(held), -1, 3).mean(1).tolist()
    correct = (z.argmax(1) == y).reshape(len(held), -1).sum(1).tolist()
    require(correct == [round(a*len(ids)) for a,ids in zip(acc,held)], 'eval alignment')
    return acc, masked, hist, dict(pair_GHU=paired, confusion=confusion(hist),
                                   images=len(y), batches=len(chunks))


def reduce_steps(tasks):
    keys = tasks[1]['sums'].keys()
    totals = {k:math.fsum(t['sums'][k] for t in tasks[1:]) for k in keys}
    steps = totals['steps']
    return dict(steps=steps, products=6*steps, macs=6*steps*32*513*10,
                mean={k:v/steps for k,v in totals.items() if k not in
                      ('steps', 'angle_rad', 'angle_defined')},
                angle_rad=totals['angle_rad']/totals['angle_defined'] if totals['angle_defined'] else None,
                angle_defined=totals['angle_defined'])


def run_arm(name, args, schedule, data, out, start):
    arm_start = time.monotonic()
    xs, ys, held = data
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    model, initial = initialize(args, device)
    monitor = proj.Monitor(model)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9,
                          nesterov=True, weight_decay=.0005, fused=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
    pre = Preprocess(device, args.seed*431+11, True)
    rng = torch.Generator(device=device)
    memory = BalancedMemory(500, args.seed)
    r = dict(initial=initial, tasks=[], updates=0, wake=0, replay=0, skips=0, probes=0)
    for i, block in enumerate(schedule):
        then = time.monotonic()
        sums = {}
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
                rid, labels = memory.draw(128, i, band, torch.device('cpu'))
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
                monitor.backward += 1
                if i:
                    before = monitor.before(model.fc)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < scale:
                    raise RuntimeError(f'AMP skip {name} {i} {s+j}')
                if i:
                    monitor.finish(model, opt, before, y[nw:], name, sums)
                hashes['rates'].update(lr.hex().encode())
                r['updates'] += 1
                r['wake'] += nw
                r['replay'] += len(y)-nw
            memory.admit(ids, ids, ys[ids], seen)
            hashes['admissions'].update(bytes.fromhex(fingerprint(memory.slots)))
        require(old_pool(memory, i) == pool, 'old pool changed')
        require(all(torch.isfinite(v).all().item() for v in model.state_dict().values()),
                'nonfinite state')
        read_start = time.monotonic()
        acc, masked, hist, evaluation = readout(model, xs, ys, held[:i+1], pre, device)
        evaluation['seconds'] = time.monotonic()-read_start
        require(monitor.calls == monitor.backward == r['updates'] and monitor.features is None,
                'backbone call count')
        require(all(int(m.num_batches_tracked) == r['updates'] for m in model.modules()
                    if isinstance(m, torch.nn.BatchNorm2d)), 'extra BN pass')
        slots = [int(idx) for c in sorted(memory.slots) for idx in memory.slots[c]]
        row = dict(block=i, by_task=acc, masked=masked, hist=hist, metrics=base.score(acc, masked, hist),
                   updates=r['updates'], wake=r['wake'], replay=r['replay'], unique_old=len(drawn),
                   sampler_seconds=sampler_seconds, coverage=coverage('replacement', pool, draws),
                   evaluation=evaluation, sums=sums,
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
    monitor.hook.remove()
    r.update(local=reduce_steps(r['tasks']), head_seconds=monitor.seconds,
             train_forwards=monitor.calls, train_backwards=monitor.backward,
             seconds=time.monotonic()-arm_start)
    save_json(out/(name+'.json'), r)
    return r


def check(report, args, plan):
    arms = report['arms']
    require(''.join(arms) == report['order'] and len({a['initial'] for a in arms.values()}) == 1,
            'order or initialization')
    width = args.steps_per_epoch or 432
    rates = digest(''.join(window_lr(args, s-s%4, 432).hex() for s in range(width)).encode())
    for arm in arms.values():
        require(arm['skips'] == arm['probes'] == 0 and arm['peak'] < 3.5*2**30, 'guard')
        require(len(arm['tasks']) == args.tasks and arm['local'] == reduce_steps(arm['tasks']),
                'incomplete')
        for i, t in enumerate(arm['tasks']):
            reference = arms['A']['tasks'][i]
            require(t['block'] == i and t['memory'] == 100*(i+1) and
                    t['ids'] == digest(plan[i].tobytes()) and t['hashes']['rates'] == rates,
                    'task or LR')
            for k in ('hashes', 'slots', 'coverage', 'unique_old'):
                require(t[k] == reference[k], 'stream '+k)
            updates = (i+1)*width
            require((t['updates'], t['wake'], t['replay']) ==
                    (updates, updates*128, i*width*32), 'dose')
            ev = t['evaluation']
            size = 24 if args.steps_per_epoch else 500
            require(len(t['hist']) == len(ev['pair_GHU']) == i+1 and
                    ev['images'] == size*(i+1) and ev['batches'] == (i+1)*math.ceil(size/128)
                    and all(sum(h) == size for h in t['hist'])
                    and ev['confusion'] == confusion(t['hist'])
                    and t['metrics'] == base.score(t['by_task'], t['masked'], t['hist'])
                    and all(abs(g+u-h)<1e-9 for g,h,u in ev['pair_GHU']), 'readout')
            sums = t['sums']
            require(sums.get('steps', 0) == (width if i else 0), 'eligible count')
            if i:
                require(all(math.isfinite(v) for v in sums.values()) and
                        sums['momentum_error'] == sums['copy_error'] == sums['sham_error'] == 0,
                        'state changed')
                for k in 'AB':
                    require(abs(sums['C_minus_'+k]-(sums['C_G']-sums[k+'_G'])) < 1e-8,
                            'local reduction')
        require(arm['train_forwards'] == arm['train_backwards'] == arm['updates'] == updates
                and all(arm[k] == t[k] for k in ('wake','replay')), 'training budget')


def contrasts(arms):
    candidate = arms['C']['tasks'][-1]
    local = arms['A']['local']['mean']
    changes = {}
    for k in 'AB':
        other = arms[k]['tasks'][-1]
        delta = pilot.decision(other, candidate)
        del delta['replicate']
        old = lambda t: mean(row[0] for row in t['evaluation']['pair_GHU'][:-1])
        changes[k] = dict(local_G=local['C_minus_'+k], old_G=old(candidate)-old(other), **delta)
    return changes


def decision(rows):
    require(0 < len(rows) <= 4 and [r['seed'] for r in rows] == list(ORDERS)[:len(rows)],
            'canonical prefix only')
    complete = len(rows) == 4
    result = dict(complete=complete, registered=list(ORDERS), rows=rows, summary={}, advance=False)
    if len(rows) < 4:
        return result
    from .phase17_replication import describe
    for k in 'AB':
        means = {key:describe([r[k][key] for r in rows]) for key in
                 ('global_pct','old_pct','newest_pct','masked_pct','cross_task_errors')}
        # Do not round either loss before the strict sign tests.
        for key in ('local_G', 'old_G'):
            values = [r[k][key] for r in rows]
            means[key] = dict(describe(values), mean=mean(values))
        result['summary'][k] = means
    result['advance'] = all(s['local_G']['mean'] < 0 and s['old_G']['mean'] < 0
                            and s['global_pct']['mean'] >= 1 and s['global_pct']['positive'] >= 3
                            and s['old_pct']['mean'] >= -1 and s['newest_pct']['mean'] >= -1
                            for s in result['summary'].values())
    return result


def run(seed, data_dir, folder):
    start = time.monotonic()
    args, data, plan, report = setup(seed, data_dir)
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == report['gpu']
            and str(torch.__version__) == report['torch'], 'environment')
    torch.backends.cuda.matmul.allow_tf32 = False
    folder.mkdir(exist_ok=False, parents=True)
    save_json(folder/'manifest.json', report)
    report['arms'] = {}
    for name in report['order']:
        report['arms'][name] = run_arm(name, args, plan, data, folder, start)
    check(report, args, plan)
    if not report['smoke']:
        report['contrasts'] = contrasts(report['arms'])
    report.update(complete=True, seconds=time.monotonic()-start)
    save_json(folder/'summary.json', report)


def verify(report, data_dir, local=None):
    seed = report['config']['seed']
    args, data, plan, expected = setup(seed, data_dir)
    require(report['complete'] and report['seconds'] < 3600 and 'decision' not in report
            and all(report[k] == v for k,v in expected.items()), 'scope or provenance')
    check(report, args, plan)
    if local:
        require(json.loads((local/'manifest.json').read_text()) == expected, 'manifest')
    states = {}
    for name, arm in report['arms'].items():
        audit.audit_streams('replacement', arm['tasks'], args, plan, data[1])
        if local:
            require(arm == json.loads((local/(name+'.json')).read_text()), 'arm file')
            states[name] = audit.reload_cpu(local, name, arm, args, data)
    require((seed == SMOKE and 'contrasts' not in report) or
            (seed != SMOKE and report['contrasts'] == contrasts(report['arms'])), 'scope')
    return dict(seed=seed, verified=True, cpu_fp32=states)


def summarize(folders, data_dir):
    require(1 <= len(folders) <= len(ORDERS), 'seed count')
    rows = []
    for seed, folder in zip(ORDERS, folders):
        raw = (folder/'summary.json').read_bytes()
        cpu = (folder/'cpu.json').read_bytes()
        r, c = json.loads(raw), json.loads(cpu)
        require(c['verified'] and seed == c['seed'] == r['config']['seed']
                and c['summary_sha256'] == digest(raw), 'seed or audit')
        verify(r, data_dir)
        for name, arm in r['arms'].items():
            t = arm['tasks'][-1]
            v = c['cpu_fp32'][name]
            require(v['cuda_correct'] == [round(500*x) for x in t['by_task']]
                    and v['cuda_cross'] == t['metrics']['cross_by_pair']
                    and len(v['cpu_correct']) == len(v['cpu_cross']) == 5, 'CPU record')
        rows.append(dict(seed=seed, sha256=digest(raw), cpu_sha256=digest(cpu), **r['contrasts']))
    return decision(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True)
    commands = p.add_subparsers(dest='action', required=True)
    train = commands.add_parser('run')
    train.add_argument('--out', type=Path, required=True)
    seeds = train.add_mutually_exclusive_group(required=True)
    seeds.add_argument('--seed', type=int, choices=ORDERS)
    seeds.add_argument('--smoke', action='store_true')
    check = commands.add_parser('verify')
    check.add_argument('summary', type=Path)
    check.add_argument('--local', type=Path)
    commands.add_parser('summarize').add_argument('folders', nargs='+', type=Path)
    opt = p.parse_args()
    torch.set_num_threads(2)
    if opt.action == 'run':
        return run(SMOKE if opt.smoke else opt.seed, opt.data_dir, opt.out)
    if opt.action == 'verify':
        raw = opt.summary.read_bytes()
        result = verify(json.loads(raw), opt.data_dir, opt.local)
        result['summary_sha256'] = digest(raw)
    else:
        result = summarize(opt.folders, opt.data_dir)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
