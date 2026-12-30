"""Offline Phase 17 reconstruction. Only use --local with trusted archives."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from . import phase17_coverage as runner
from .phase10_training import BalancedMemory, Preprocess
from .phase12_fixed_placement import hash_tensor, model_fingerprint
from .phase15_calibration import digest, require
from .replay_quota import build_model


def reconstruct(pool, seed, task, band, name):
    rng = random.Random(seed*11261 + 4099*task + 31*band)
    order = list(range(2*task))
    rng.shuffle(order)
    labels = (order*128)[:128]
    if name == 'replacement':
        return [rng.choice(pool[c]) for c in labels], labels
    stacks = {}
    for c in order:
        gen = random.Random(f'phase17/{seed}/{task}/{band}/{c}')
        seq = list(pool[c])
        stack = []
        while len(stack) < labels.count(c):
            gen.shuffle(seq)
            stack.extend(seq)
        stacks[c] = iter(stack)
    return [next(stacks[c]) for c in labels], labels


def audit_streams(name, rows, args, plans, ys):
    memory = BalancedMemory(500, args.seed)
    for i, (row, plan) in enumerate(zip(rows, plans)):
        pool = runner.old_pool(memory, i)
        hashes = {k: hashlib.sha256() for k in ('admissions', 'replay_ids', 'labels')}
        seen, draws = set(), []
        for s in range(0, len(plan), 4):
            if i:
                ids, labels = reconstruct(pool, args.seed, i, s//4, name)
                require(ys[ids].tolist() == labels, 'historical labels')
                hash_tensor(hashes['replay_ids'], torch.tensor(ids))
                hash_tensor(hashes['labels'], torch.tensor(labels))
                draws.append((ids, labels))
            wake = torch.from_numpy(plan[s:s+4].reshape(-1))
            require((ys[wake]//2 == i).all(), 'wake membership')
            memory.admit(wake, wake, ys[wake], seen)
            hashes['admissions'].update(bytes.fromhex(runner.fingerprint(memory.slots)))
        require(all(h.hexdigest() == row['hashes'][k] for k,h in hashes.items()), 'stream')
        require(row['coverage'] == runner.coverage(name, pool, draws)
                and row['unique_old'] == len({x for ids,_ in draws for x in ids})
                and row['slots'] == runner.fingerprint(memory.slots), 'pool or coverage')


@torch.inference_mode()
def reload_cpu(folder, name, arm, args, data):
    xs, ys, held = data
    path = folder/(name+'.pt')
    require(digest(path.read_bytes()) == arm['checkpoint_sha256'], 'checkpoint')
    state = torch.load(path, weights_only=True, map_location='cpu')
    model = build_model('resnet18', 'cifar10', 10).eval()
    model.load_state_dict(state['model'])
    meta = dict(arm=name, seed=args.seed, next_block=args.tasks, state=model_fingerprint(model))
    require(state['metadata'] == meta == arm['checkpoint'], 'model metadata')
    require(all(torch.isfinite(v['momentum_buffer']).all()
                for v in state['optimizer']['state'].values()), 'momentum')
    row = arm['tasks'][-1]
    require(runner.fingerprint(state['slots']) == row['slots'], 'saved slots')
    pre = Preprocess(torch.device('cpu'), 0, False)
    correct, cross = [], []
    for i, ids in enumerate(held):
        logits = torch.cat([model(pre(x)) for x in xs[ids].split(64)])
        require(torch.isfinite(logits).all(), 'CPU predictions')
        pred = logits.argmax(1)
        correct.append(int((pred == ys[ids]).sum()))
        cross.append(int((pred//2 != i).sum()))
    return dict(cpu_correct=correct, cpu_cross=cross,
                cuda_correct=[round(x*len(ids)) for x,ids in zip(row['by_task'],held)],
                cuda_cross=row['metrics']['cross_by_pair'])


def verify(report, data_dir, local=None):
    args, data, schedule, expected = runner.setup(report['smoke'], data_dir)
    require(report['complete'] and report['seconds'] < 3600 and
            all(report[k] == v for k,v in expected.items()), 'scope or provenance')
    require(runner.verify_pair(report, args, schedule) == report['coverage'], 'manipulation')
    result = {}
    for name, arm in report['arms'].items():
        audit_streams(name, arm['tasks'], args, schedule, data[1])
        if local:
            require(arm == json.loads((local/(name+'.json')).read_text()), 'arm file')
            result[name] = reload_cpu(local, name, arm, args, data)
    if report['smoke']:
        require('decision' not in report, 'no smoke decision')
    else:
        ends = [r['tasks'][-1] for r in report['arms'].values()]
        require(report['decision'] == runner.decision(*ends), 'decision')
    return dict(seed=args.seed, verified=True, cpu_fp32=result,
                verifier=digest(Path(__file__).read_bytes()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--local', type=Path)
    opt = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(json.loads(opt.summary.read_text()), opt.data_dir, opt.local), indent=2))
