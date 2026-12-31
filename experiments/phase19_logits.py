"""Phase 19 shared-batch historical logit experiment. See notes/phase19-registration.md."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import phase16_duration as base, phase17_coverage as pilot
from . import audit_phase17 as audit
from .phase10_training import BalancedMemory, Preprocess
from .phase10_balance import eval_dual, training_loss
from .phase12_fixed_placement import initialize, hash_tensor, model_fingerprint, window_lr
from .phase15_calibration import batches, checkpoint, restore, digest, save_json, require
from .phase17_coverage import old_pool, trace, fingerprint, coverage

from .phase19_metrics import (ORDERS, WEIGHTS, SMOKE, Targets, residents, measures,
                              objective, endpoints, contrast, decision)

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
    files = ['notes/replay-logit-persistence-proposal.md', 'notes/phase19-registration.md',
             'experiments/phase19_logits.py', 'experiments/phase19_metrics.py',
             'experiments/audit_phase17.py', 'experiments/phase17_replication.py']
    hashes = {k:digest((ROOT/k).read_bytes()) for k in files}
    require(hashes[files[0]] == 'd3e3985b2a4eb917051e4cdd3577ee2cb5637c5fd90c1a4acc1ec3e7619f7c48'
            and hashes[files[1]] == 'f6567ae89b4f993be26e2476c8ec94b08349dca9f5a1ea0332a58bf0db376903',
            'design changed')
    r.update(phase19=hashes, config=vars(args), order=ORDERS.get(seed,'AD'),
             er6_runner=r.pop('runner'), er6_registration=r.pop('registration'))
    require(not set(schedule.ravel()).intersection(np.concatenate(data[2])), 'leak')
    return args, data, schedule, r


def stamp(ids):
    return digest(np.asarray(ids, dtype='<i8').tobytes())


def observed(tasks, i):
    return [i] if i < tasks-1 else list(range(i))


def confusion(hist):
    cut = 2*(len(hist)-1)
    return dict(old_to_new=sum(sum(h[cut:cut+2]) for h in hist[:-1]),
                new_to_old=sum(hist[-1][:cut]),
                old_to_other_old=sum(sum(h[:cut])-sum(h[2*j:2*j+2]) for j,h in enumerate(hist[:-1])))


@torch.inference_mode()
def readout(model, data, pre, device, i, slots, targets):
    xs, ys, held = data
    last = len(held)-1
    chunks = []
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    crop = pre.generator.get_state()
    torch.cuda.synchronize()
    start = time.perf_counter()
    hook = model.fc.register_forward_hook(lambda _, x, z: chunks.append(z.detach()))
    try:
        acc, masked, hist = eval_dual(model, xs, ys, held[:i+1], pre, device, True)
    finally:
        hook.remove()
    z = torch.cat(chunks).cpu()
    labels = ys[np.concatenate(held[:i+1])]
    require(len(z) == len(labels) and torch.isfinite(z).all(), 'dev')
    groups = z.reshape(i+1, -1, 10)
    dev, resident = [], []
    for j in observed(last+1, i):
        ids = held[j]
        m = measures(groups[j], ys[ids], last)
        require(m['errors'] == sum(hist[j][2*last:2*last+2]), 'dev direction')
        dev.append(dict(m, id=stamp(ids)))
    require([int((q.argmax(1)==ys[ids]).sum()) for q,ids in zip(groups,held)] ==
            [round(a*len(ids)) for a,ids in zip(acc,held)], 'dev alignment')
    ev = dict(confusion=confusion(hist), images=len(z), batches=len(chunks),
              seconds=time.perf_counter()-start)
    start = time.perf_counter()
    model.eval()
    try:
        for j in observed(last+1, i):
            ids = slots[100*j:100*(j+1)]
            require(len(ids) == 100 and (ys[ids]//2 == j).all()
                    and not set(ids).intersection(np.concatenate(held)), 'residents')
            with torch.autocast('cuda', dtype=torch.float16):
                logits = model(pre(xs[ids].to(device)))
            resident.append(dict(measures(logits, ys[ids], last, targets.fetch(ids)),
                                 id=stamp(ids), targets=targets.stamp(ids)))
    finally:
        model.train()
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(cuda)
        pre.generator.set_state(crop)
    ev['resident_seconds'] = time.perf_counter()-start
    return acc, masked, hist, ev, resident, dev


def run_arm(name, args, schedule, data, out, start):
    arm_start = time.monotonic()
    xs, ys, held = data
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    model, initial = initialize(args, device)
    calls = {True: 0, False: 0}
    def count(module, inputs, output):
        calls[module.training] += 1
    hook = model.register_forward_hook(count)
    targets = Targets()
    weight = torch.tensor(WEIGHTS[name], device=device, dtype=torch.float32)
    pending = torch.empty((512,10), dtype=torch.float32)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9,
                          nesterov=True, weight_decay=.0005, fused=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
    pre = Preprocess(device, args.seed*431+11, True)
    rng = torch.Generator(device=device)
    memory = BalancedMemory(500, args.seed)
    r = dict(initial=initial, tasks=[], updates=0, wake=0, replay=0, skips=0, weight=WEIGHTS[name], train_backwards=0)
    for i, block in enumerate(schedule):
        then = time.monotonic()
        delivered = hashlib.sha256()
        handling = mse_sum = 0.
        eligible = 0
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
            target_batch = None
            old = None
            if i:
                band = s//4
                sampled = time.perf_counter()
                rid, labels = memory.draw(128, i, band, torch.device('cpu'))
                sampler_seconds += time.perf_counter()-sampled
                draws.append(trace(hashes, rid, labels))
                require(torch.equal(ys[rid], labels) and int(labels.max()) < 2*i, 'old labels')
                tick = time.perf_counter()
                expected_targets = targets.fetch(rid)
                hash_tensor(delivered, expected_targets)
                target_batch = expected_targets.to(device)
                require(torch.equal(target_batch.cpu(), expected_targets), 'target transfer')
                handling += time.perf_counter()-tick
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
                    target = target_batch[32*j:32*(j+1)] if i else None
                    loss, mse = objective(logits, y, nw, i, target, weight)
                require(math.isfinite(loss.item()), f'nonfinite {name} {i} {s+j}')
                tick = time.perf_counter()
                pending[j*nw:(j+1)*nw].copy_(logits[:nw].detach())
                if i:
                    mse_sum += mse.item()
                    eligible += 1
                handling += time.perf_counter()-tick
                scale = scaler.get_scale()
                scaler.scale(loss).backward()
                r['train_backwards'] += 1
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < scale:
                    raise RuntimeError(f'AMP skip {name} {i} {s+j}')
                hashes['rates'].update(lr.hex().encode())
                r['updates'] += 1
                r['wake'] += nw
                r['replay'] += len(y)-nw
            tick = time.perf_counter()
            targets.admit(memory, ids, ys[ids], seen, pending, s*128)
            handling += time.perf_counter()-tick
            hashes['admissions'].update(bytes.fromhex(fingerprint(memory.slots)))
        require(old_pool(memory, i) == pool, 'old pool changed')
        require(all(torch.isfinite(v).all().item() for v in model.state_dict().values()),
                'nonfinite state')
        torch.cuda.synchronize()
        loop_seconds = time.monotonic()-then
        slots = residents(memory)
        acc, masked, hist, evaluation, resident, dev = readout(
            model, data, pre, device, i, slots, targets)
        expected_eval = sum(t['evaluation']['batches'] + len(t['resident']) for t in r['tasks'])
        require(calls[True] == r['train_backwards'] == r['updates'] and
                calls[False] == expected_eval + evaluation['batches'] + len(resident), 'calls')
        require(all(int(m.num_batches_tracked) == r['updates'] for m in model.modules()
                    if isinstance(m, torch.nn.BatchNorm2d)), 'extra BN pass')
        row = dict(block=i, by_task=acc, masked=masked, hist=hist, metrics=base.score(acc, masked, hist),
                   updates=r['updates'], wake=r['wake'], replay=r['replay'], unique_old=len(drawn),
                   sampler_seconds=sampler_seconds, coverage=coverage('replacement', pool, draws),
                   evaluation=evaluation, dev=dev, resident=resident, eligible=eligible,
                   mse_sum=mse_sum, target_seconds=handling, target_stream=delivered.hexdigest(),
                   positions=targets.stamp(slots, False), target_digest=targets.stamp(slots),
                   logical_bytes=3120*len(slots), target_bytes=40*len(slots),
                   cache_bytes=xs.nbytes+ys.nbytes, pending_bytes=pending.nbytes,
                   optimizer_bytes=sum(v['momentum_buffer'].nbytes for v in opt.state.values()),
                   index_bytes=8*len(slots), position_bytes=8*len(slots),
                   map_shallow_bytes=sys.getsizeof(targets.rows)+sys.getsizeof(targets.positions),
                   seen_shallow_bytes=sys.getsizeof(seen), loop_seconds=loop_seconds,
                   memory=len(slots), slots=digest(np.asarray(slots, dtype='<i8').tobytes()),
                   ids=digest(block.tobytes()), hashes={k: v.hexdigest() for k,v in hashes.items()},
                   seconds=time.monotonic()-then)
        r['tasks'].append(row)
        meta = dict(arm=name, next_block=i+1, seed=args.seed, state=model_fingerprint(model))
        path = out/(name+'.pt')
        sha = checkpoint(path, model, opt, scaler, pre, memory, meta)
        r.update(checkpoint=meta, checkpoint_sha256=sha, peak=torch.cuda.max_memory_allocated())
        side = out/(name+'.targets.pt')
        r['targets_sha256'] = targets.save(side)
        if args.steps_per_epoch or i == len(schedule)-1:
            with torch.no_grad():
                next(model.parameters()).zero_()
            require(restore(path, sha, model, opt, scaler, pre, memory) == meta and
                    model_fingerprint(model) == meta['state'], 'restore failed')
            targets = Targets.load(side, r['targets_sha256'])
            require(targets.stamp(residents(memory)) == row['target_digest'], 'target restore')
        require(r['peak'] < 3.5*2**30, 'memory peak')
        save_json(out/(name+'.json'), r)
        print(name, i+1, r['updates'], row['metrics']['global_pct'], round(time.monotonic()-start, 1),
              flush=True)
    hook.remove()
    r.update(train_forwards=calls[True], eval_forwards=calls[False],
             seconds=time.monotonic()-arm_start, endpoints=endpoints(r['tasks']))
    save_json(out/(name+'.json'), r)
    return r


def check(report, args, plan, data):
    arms = report['arms']
    require(''.join(arms) == report['order'] and arms['A']['initial'] == arms['D']['initial'],
            'order or initialization')
    width = args.steps_per_epoch or 432
    rates = digest(''.join(window_lr(args, s-s%4, 432).hex() for s in range(width)).encode())
    for name, arm in arms.items():
        require(arm['skips'] == 0 and arm['peak'] < 3.5*2**30 and
                arm['weight'] == WEIGHTS[name] and len(arm['tasks']) == args.tasks, 'guard')
        count = 0
        for i,t in enumerate(arm['tasks']):
            ref = arms['A']['tasks'][i]
            require(t['block'] == i and t['memory'] == 100*(i+1)
                    and t['ids'] == digest(plan[i].tobytes()) and t['hashes']['rates'] == rates,
                    'task or LR')
            for k in ('hashes','slots','coverage','unique_old','positions'):
                require(t[k] == ref[k], 'stream '+k)
            if not i:
                require(t['target_digest'] == ref['target_digest'] and
                        t['mse_sum'] == 0 and t['target_stream'] == digest(b''), 'task zero')
            updates = (i+1)*width
            require((t['updates'], t['wake'], t['replay'], t['eligible']) ==
                    (updates, updates*128, i*width*32, width if i else 0)
                    and math.isfinite(t['mse_sum']) and t['mse_sum'] >= 0
                    and t['logical_bytes'] == 3120*t['memory']
                    and t['target_bytes'] == 40*t['memory'] and t['pending_bytes'] == 20480,
                    'dose')
            ev = t['evaluation']
            size = 24 if args.steps_per_epoch else 500
            require(len(t['hist']) == len(t['masked']) == i+1 and
                    ev['images'] == size*(i+1) and ev['batches'] == (i+1)*math.ceil(size/128)
                    and all(sum(h) == size for h in t['hist'])
                    and ev['confusion'] == confusion(t['hist'])
                    and t['metrics'] == base.score(t['by_task'], t['masked'], t['hist']), 'readout')
            js = observed(args.tasks, i)
            require(len(t['resident']) == len(t['dev']) == len(js), 'diagnostic count')
            count += ev['batches']+len(js)
            for n,j in enumerate(js):
                m, v = t['resident'][n], t['dev'][n]
                acquired = arm['tasks'][j]['resident'][0]
                require(m['id'] == ref['resident'][n]['id'] == acquired['id']
                        and m['targets'] == acquired['targets']
                        and m['target_wrong'] == acquired['target_wrong']
                        and v['id'] == stamp(data[2][j]) and v['n'] == size and m['n'] == 100
                        and 0 <= m['distance'] <= 10*m['raw_mse']+1e-10
                        and 0 <= m['target_wrong'] <= 1
                        and v['errors'] == sum(t['hist'][j][2*args.tasks-2:2*args.tasks]),
                        'diagnostic alignment')
        require(arm['train_forwards'] == arm['train_backwards'] == arm['updates'] == updates
                and arm['eval_forwards'] == count
                and all(arm[k] == t[k] for k in ('wake','replay'))
                and arm['endpoints'] == endpoints(arm['tasks']), 'arm budget')
        audit.audit_streams('replacement', arm['tasks'], args, plan, data[1])
    json.dumps(report, allow_nan=False)


def check_targets(folder, name, arm, args, plan):
    """Recreate first positions and every ordered delivered target from final stable slots."""
    targets = Targets.load(folder/(name+'.targets.pt'), arm['targets_sha256'])
    state = torch.load(folder/(name+'.pt'), weights_only=True, map_location='cpu')
    pool = {c:list(map(int,v)) for c,v in state['slots'].items()}
    slots = [x for c in sorted(pool) for x in pool[c]]
    require(set(slots) == set(targets.rows) and len(slots) == 100*args.tasks, 'sidecar')
    for i,(block,t) in enumerate(zip(plan,arm['tasks'])):
        pos = {}
        for j,idx in enumerate(block.ravel().tolist()):
            pos.setdefault(idx,j)
        for idx in slots[i*100:(i+1)*100]:
            require(targets.positions[idx] == pos[idx], 'association')
        live = slots[:(i+1)*100]
        require(t['positions'] == targets.stamp(live, False) and t['slots'] == stamp(live)
                and t['target_digest'] == targets.stamp(live), 'positions or bytes')
        for row,j in zip(t['resident'], observed(args.tasks,i)):
            group = slots[j*100:(j+1)*100]
            require(row['id'] == stamp(group) and row['targets'] == targets.stamp(group),
                    'resident checkpoint')
        stream = hashlib.sha256()
        if i:
            for band in range(len(block)//4):
                ids,_ = audit.reconstruct(pool, args.seed, i, band, 'replacement')
                hash_tensor(stream, torch.stack([targets.rows[idx] for idx in ids]))
        require(stream.hexdigest() == t['target_stream'], 'target stream')


def sham_check(device):
    """Synthetic graph check only. No model call, optimizer update or RNG draw."""
    z = torch.linspace(-2, 2, 1600, device=device, dtype=torch.float16).view(160,10)
    z.requires_grad_()
    y = torch.arange(160, device=device) % 10
    with torch.autocast('cuda', dtype=torch.float16):
        ordinary = training_loss(z, y[:128], y[128:], 4, 'class_balanced', 4)
        sham, _ = objective(z, y, 128, 4, torch.ones(32,10, device=device),
                            torch.tensor(0., device=device))
    require(torch.equal(sham, ordinary) and
            torch.equal(torch.autograd.grad(sham,z)[0], torch.autograd.grad(ordinary,z)[0]),
            'CUDA sham')
    return True


def run(seed, data_dir, folder):
    start = time.monotonic()
    args, data, plan, report = setup(seed, data_dir)
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == report['gpu']
            and str(torch.__version__) == report['torch'], 'environment')
    torch.backends.cuda.matmul.allow_tf32 = False
    folder.mkdir(exist_ok=False, parents=True)
    save_json(folder/'manifest.json', report)
    if seed == SMOKE:
        report['cuda_sham_exact'] = sham_check('cuda')
    report['arms'] = {}
    for name in report['order']:
        arm = run_arm(name, args, plan, data, folder, start)
        audit.audit_streams('replacement', arm['tasks'], args, plan, data[1])
        check_targets(folder, name, arm, args, plan)
        report['arms'][name] = arm
    check(report, args, plan, data)
    if seed != SMOKE:
        report['delta'] = contrast(report['arms'])
    report.update(complete=True, seconds=time.monotonic()-start)
    save_json(folder/'summary.json', report)


def verify(report, data_dir, local=None):
    seed = report['config']['seed']
    args, data, plan, expected = setup(seed, data_dir)
    require(report['complete'] and report['seconds'] < 3600 and 'decision' not in report
            and all(report[k] == v for k,v in expected.items()), 'scope or provenance')
    check(report, args, plan, data)
    if seed == SMOKE:
        require(report['cuda_sham_exact'], 'sham mismatch')
    states = {}
    if local:
        require(json.loads((local/'manifest.json').read_text()) == expected, 'manifest')
        for name,arm in report['arms'].items():
            require(arm == json.loads((local/(name+'.json')).read_text()), 'arm file')
            states[name] = audit.reload_cpu(local, name, arm, args, data)
            check_targets(local, name, arm, args, plan)
    require(('delta' not in report if seed == SMOKE else report['delta'] == contrast(report['arms'])),
            'contrast')
    return dict(seed=seed, verified=True, local_verified=bool(local), cpu_fp32=states)


def summarize(folders, data_dir):
    require(1 <= len(folders) <= len(ORDERS), 'seed count')
    rows = []
    for seed,folder in zip(ORDERS, folders):
        raw = (folder/'summary.json').read_bytes()
        cpu = (folder/'cpu.json').read_bytes()
        r,c = json.loads(raw),json.loads(cpu)
        require(c['verified'] and c['local_verified'] and seed == c['seed'] == r['config']['seed']
                and c['summary_sha256'] == digest(raw), 'seed or audit')
        verify(r, data_dir)
        for name,arm in r['arms'].items():
            t = arm['tasks'][-1]
            v = c['cpu_fp32'][name]
            require(v['cuda_correct'] == [round(500*x) for x in t['by_task']]
                    and v['cuda_cross'] == t['metrics']['cross_by_pair']
                    and len(v['cpu_correct']) == len(v['cpu_cross']) == 5, 'CPU record')
        rows.append(dict(seed=seed, sha256=digest(raw), cpu_sha256=digest(cpu), delta=r['delta']))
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
