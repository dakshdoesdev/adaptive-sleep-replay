"""Verify a saved Phase 15 summary on CPU. Optional local state verification."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .phase15_calibration import (TrainingOnly, SOURCES, ARMS, audit, config,
                                  endpoints, require, digest)
from .phase10_training import BalancedMemory, make_schedules
from .phase12_fixed_placement import hash_tensor, window_lr
from .replay_utility import split_indices


def verify(report, data_dir, local=None):
    require(report['complete'] and report['train_only'], 'incomplete study')
    smoke = report['smoke']
    args = config(smoke)
    require(report['config'] == vars(args), 'settings changed')
    src = Path(__file__).parent
    require(report['protocol'] == digest((src.parent/'notes/phase15-calibration.md').read_bytes()),
            'protocol changed')
    require(report['sources'] == {f: digest((src/(f+'.py')).read_bytes()) for f in SOURCES},
            'source changed')
    ds = TrainingOnly(data_dir, train=True, download=False)
    labels = np.asarray(ds.targets)
    train, held = split_indices(labels, False)
    require(report['holdout'] == digest(json.dumps(held).encode()), 'holdout changed')
    tasks, joint = make_schedules(args, labels, train)
    multiset = np.sort(joint.flatten())
    require(np.array_equal(multiset, np.sort(np.asarray(tasks).flatten())) and
            set(multiset) <= set(train) and digest(multiset.tobytes()) == report['multiset'],
            'exposure multiset')
    arms = report['arms']
    audit(arms, smoke)
    if not smoke:
        require(endpoints(arms) == report['endpoints'], 'decision mismatch')
    for name, r in arms.items():
        memory = BalancedMemory(ARMS[name], args.seed)
        for t, row in enumerate(r['tasks']):
            ids = (joint if name == 'joint' else tasks)[t]
            seen, old = set(), set()
            rates = hashlib.sha256()
            for s in range(0, len(ids), 4):
                lr = window_lr(args, 432*t+s if name == 'joint' else s,
                               2160 if name == 'joint' else 432)
                rates.update(lr.hex().encode() * (5 if t and name in ('mixed', 'dedicated') else 4))
                if name == 'joint':
                    continue
                if t:
                    replay, y = memory.draw(128, t, s//4, torch.device('cpu'))
                    require(np.array_equal(labels[replay.numpy()], y.numpy()), 'old labels')
                    old.update(replay.tolist())
                wake = torch.from_numpy(ids[s:s+4].reshape(-1))
                memory.admit(wake, wake, torch.tensor(labels[wake.numpy()]), seen)
            slots = [int(i) for c in sorted(memory.slots) for i in memory.slots[c]]
            require(digest(np.asarray(slots, dtype='<i8').tobytes()) == row['slots']
                    and row['unique_replay'] == len(old), 'reservoir replay')
            require(rates.hexdigest() == row['hashes']['rates'], 'LR schedule')
            require(row['mean'] == sum(row['by_task'])/len(row['by_task']), 'accuracy')
            for j, (h, acc, mask) in enumerate(zip(row['hist'], row['by_task'], row['masked'])):
                require(0 <= acc <= mask <= 1 and
                        round(acc*sum(h)) <= sum(h[2*j:2*j+2]), 'impossible accuracy')
        if local:
            path = local/(name+'.pt')
            require(digest(path.read_bytes()) == r['checkpoint_sha256'], 'checkpoint digest')
            state = torch.load(path, map_location='cpu', weights_only=True)
            fp = hashlib.sha256()
            for key, tensor in state['model'].items():
                fp.update(key.encode())
                hash_tensor(fp, tensor)
            require(fp.hexdigest() == r['checkpoint']['state'] and
                    state['metadata'] == r['checkpoint'] and
                    state['metadata']['next_task'] == args.tasks, 'state metadata')
            require(all(torch.isfinite(v['momentum_buffer']).all()
                        for v in state['optimizer']['state'].values()), 'optimizer state')
    print('PASS', args.seed, 'arms', len(arms), 'local checkpoints', bool(local))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary', type=Path)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--local', type=Path)
    opts = p.parse_args()
    torch.set_num_threads(2)
    verify(json.loads(opts.summary.read_text()), opts.data_dir, opts.local)
