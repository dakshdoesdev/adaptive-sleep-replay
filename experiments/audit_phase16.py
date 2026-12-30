"""Offline checks of the archived duration experiment, with optional CPU reload."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .phase16_duration import (SOURCES, TrainingOnly, audit, config, decision, digest,
                               hash_tensor, require, schedules, split_indices, Preprocess)
from .replay_quota import build_model
from .phase10_training import BalancedMemory


@torch.inference_mode()
def verify(report, data_dir, local=None):
    src = Path(__file__).parent
    require(report['complete'] and report['seconds'] < 4800, 'incomplete')
    require(report['protocol'] == digest((src.parent/'notes/phase16-duration.md').read_bytes()),
            'protocol digest')
    require(report['sources'] == {f: digest((src/(f+'.py')).read_bytes())
                                  for f in (*SOURCES, 'phase16_duration')}, 'source digests')
    staged = 'replication' in report
    if staged:
        from . import phase16_replication as rep
        rep.check_origin(report)
        args = rep.settings(report['short_config']['seed'])
        require(report['partial_study'] and report['smoke'] == (args.seed == 974), 'staged scope')
    else:
        args = config(report['smoke'])
    require(report['short_config'] == vars(args), 'settings')
    ds = TrainingOnly(data_dir, train=True, download=False)
    labels = np.asarray(ds.targets)
    train, held = split_indices(labels, False)
    require(report['holdout'] == digest(json.dumps(held).encode()), 'holdout')
    plans = schedules(args, labels, train)
    arms = report['arms']
    check = rep.check_pair if staged else audit
    require(report['er_replay_prefix_equal'] == check(arms, plans, args), 'replay flags')
    if staged:
        require('decision' not in report and (report['smoke'] or report['contrasts'] ==
                rep.contrasts(arms)), 'staged decision')
    elif not report['smoke']:
        require(report['decision'] == decision({k: a['tasks'][-1]['metrics'] for k,a in arms.items()}),
                'decision')
    if local:
        model = build_model('resnet18', 'cifar10', 10).eval()
        pre = Preprocess(torch.device('cpu'), 0, False)
    result = {}
    for name, arm in arms.items():
        joint = name.startswith('joint')
        steps = (8 if report['smoke'] else 432) * (2 if name.endswith('12') else 1)
        require(arm['updates'] == args.tasks*steps and arm['wake'] == args.tasks*steps*128
                and arm['replay'] == (0 if joint else (args.tasks-1)*steps*32), 'dose')
        memory = BalancedMemory(500, args.seed)
        for i, row in enumerate(arm['tasks']):
            task = i//2 if name == 'er12' else i
            require(row['block'] == i, 'block order')
            if not joint:
                require((labels[plans[name][i]]//2 == task).all(), 'task membership')
                if name != 'er12' or i % 2 == 0:
                    seen = set()
                drawn = set()
                ids = plans[name][i]
                for s in range(0, len(ids), 4):
                    if task:
                        band = (s + (len(ids) if name == 'er12' and i % 2 else 0))//4
                        rid, y = memory.draw(128, task, band, torch.device('cpu'))
                        require(np.array_equal(labels[rid.numpy()], y.numpy()), 'old identity')
                        drawn.update(rid.tolist())
                    wake = torch.from_numpy(ids[s:s+4].reshape(-1))
                    memory.admit(wake, wake, torch.tensor(labels[wake.numpy()]), seen)
                pool = [int(idx) for c in sorted(memory.slots) for idx in memory.slots[c]]
                require(row['slots'] == digest(np.asarray(pool, dtype='<i8').tobytes())
                        and len(set(pool)) == row['memory'] and len(drawn) == row['unique_old'],
                        'replay coverage')
            for key in ('wake', 'old', 'rates'):
                require(len(bytes.fromhex(row['hashes'][key])) == 32, 'stream hash')
            active = not joint and task > 0
            require(active == (row['hashes']['old'] != digest(b'')), 'old stream presence')
            hist = np.array(row['hist'])
            outside = hist.sum() - sum(h[2*j]+h[2*j+1] for j,h in enumerate(hist))
            require(outside == row['metrics']['cross_task_errors'], 'wrong pair count')
            require(abs(np.mean(row['by_task'])*100-row['metrics']['global_pct']) < 1e-6,
                    'global accuracy')
        if not local:
            continue
        for mid in ([False, True] if name.endswith('12') else [False]):
            stem = name + ('-mid' if mid else '')
            path = local/(stem+'.pt')
            sha = arm['mid_sha256' if mid else 'checkpoint_sha256']
            require(digest(path.read_bytes()) == sha, 'checkpoint digest')
            state = torch.load(path, weights_only=True, map_location='cpu')
            fp = hashlib.sha256()
            for k, v in state['model'].items():
                fp.update(k.encode())
                hash_tensor(fp, v)
            meta = state['metadata']
            require(meta['arm'] == name and meta['seed'] == args.seed and
                    meta['state'] == fp.hexdigest(), 'model provenance')
            require(all(torch.isfinite(v['momentum_buffer']).all()
                        for v in state['optimizer']['state'].values()), 'momentum')
            index = args.tasks if mid else len(arm['tasks'])
            row = arm['tasks'][index-1]
            require(meta['next_block'] == index, 'boundary')
            slots = [int(v) for c in sorted(state['slots']) for v in state['slots'][c]]
            require(len(set(slots)) == row['memory'] and set(slots) <= set(train)
                    and digest(np.array(slots, dtype='<i8').tobytes()) == row['slots'], 'memory')
            model.load_state_dict(state['model'])
            n = len(row['by_task'])
            limit = 12 if report['smoke'] else 250
            ids = np.array(held[:2*n])[:, :limit].flatten()
            x = torch.from_numpy(ds.data[ids]).permute(0, 3, 1, 2)
            logits = torch.cat([model(pre(part)) for part in x.split(64)])
            require(torch.isfinite(logits).all(), 'logits')
            pred = logits.argmax(1).numpy()
            y = labels[ids]
            result[stem] = dict(updates=row['updates'], images=len(y),
                                correct_by_pair=(pred == y).reshape(n,-1).sum(1).tolist(),
                                cross=int((pred//2 != y//2).sum()),
                                cuda_correct=round(row['metrics']['global_pct']*len(y)/100),
                                cpu_correct=int((pred == y).sum()))
    return dict(seed=args.seed, verified=True, cpu_fp32=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--local', type=Path)
    opt = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(json.loads(opt.summary.read_text()), opt.data_dir, opt.local), indent=2))
