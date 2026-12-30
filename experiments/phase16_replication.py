"""Stage one ER-only pair, delegating training unchanged to Phase 16."""
import argparse
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from . import phase16_duration as base
from .phase16_duration import digest, require, save_json

SEEDS = (74, 75, 76, 77)
ARMS = ('er6', 'er12')
ROOT = Path(__file__).resolve().parents[1]


def settings(seed):
    require(seed in (*SEEDS, 974), 'unregistered seed')
    args = base.config(seed == 974)
    args.seed = seed
    return args


def provenance():
    return dict(registration=digest((ROOT/'notes/phase16-er-replication.md').read_bytes()),
                selector=digest(Path(__file__).read_bytes()))


def check_origin(report):
    original = json.loads((ROOT/'artifacts/phase16_seed73/summary.json').read_text())
    for k in ('protocol', 'sources', 'gpu', 'torch', 'holdout'):
        require(report[k] == original[k], 'changed '+k)
    require(report['replication'] == provenance(), 'registration or selector changed')


def check_pair(arms, plans, args):
    require(tuple(arms) == ARMS, 'expected exactly two ER arms')
    require(arms['er6']['initial'] == arms['er12']['initial'], 'initialization')
    width = args.steps_per_epoch or 432
    for name, r in arms.items():
        require(r['skips'] == r['probes'] == 0 and r['peak'] < 3.5*2**30, 'skip or resource')
        require(len(r['tasks']) == len(plans[name]), 'blocks')
        replay = 0
        for i, row in enumerate(r['tasks']):
            task, offset, horizon, _ = base.block_info(name, i, args.tasks)
            updates = width*(i+1)
            replay += 32*width if task else 0
            require((row['updates'], row['wake'], row['replay']) == (updates, updates*128, replay),
                    'block dose')
            require(row['memory'] == (task+1)*100 and row['ids'] == digest(plans[name][i].tobytes()),
                    'slots or IDs')
            rates = ''.join(base.window_lr(args, offset+s, horizon).hex() for s in range(width))
            require(row['hashes']['rates'] == digest(rates.encode()), 'LR schedule')
            require(len(row['by_task']) == task+1 and
                    all(sum(h) == (24 if args.steps_per_epoch else 500) for h in row['hist'])
                    and row['metrics'] == base.score(row['by_task'], row['masked'], row['hist']),
                    'evaluation')
        require((r['updates'], r['wake'], r['replay']) == (updates, updates*128, replay), 'dose')
    flags = []
    for i, row in enumerate(arms['er6']['tasks']):
        long = arms['er12']['tasks'][2*i]
        require(row['hashes']['wake'] == long['hashes']['wake'], 'prefix')
        if i:
            flags.append(row['hashes']['old'] == long['hashes']['old'])
    return flags


def contrasts(arms):
    a, b = [arms[n]['tasks'][-1] for n in ARMS]
    result = {k: round(b['metrics'][k]-a['metrics'][k], 6)
              for k in ('global_pct', 'old_pct', 'newest_pct', 'masked_pct', 'cross_task_errors')}
    result['pairs'] = [round(100*(y-x), 6) for x,y in zip(a['by_task'], b['by_task'])]
    return result


def gate(rows):
    require(0 < len(rows) <= len(SEEDS) and [r['seed'] for r in rows] == list(SEEDS[:len(rows)]),
            'must be canonical fresh prefix')
    complete = len(rows) == len(SEEDS)
    summary = {}
    for k in ('global_pct', 'old_pct', 'newest_pct', 'masked_pct', 'cross_task_errors'):
        v = [r[k] for r in rows]
        summary[k] = dict(mean=round(mean(v), 8), positive=sum(x > 0 for x in v), span=[min(v), max(v)])
    pairs = [round(mean(r['pairs'][j] for r in rows), 8) for j in range(5)]
    g, o, n = [summary[k] for k in ('global_pct', 'old_pct', 'newest_pct')]
    return dict(complete=complete, registered=list(SEEDS), rows=rows, summary=summary,
                pair_means=pairs, advance=complete and g['mean'] >= 2 and g['positive'] >= 3
                and o['mean'] > 0 and o['positive'] >= 3 and n['mean'] >= -1
                and n['span'][0] >= -3 and min(pairs[:2]) >= -2)


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--out', type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--seed', type=int, choices=SEEDS)
    return p.parse_args(argv)


def main(argv=None):
    opts = options(argv)
    start = time.monotonic()
    torch.set_num_threads(2)
    require(torch.cuda.is_available(), 'CUDA required')
    args = settings(974 if opts.smoke else opts.seed)
    opts.out.mkdir(exist_ok=False, parents=True)
    ds = base.TrainingOnly(opts.data_dir, train=True, download=False)
    ys = torch.tensor(ds.targets)
    train, held = base.split_indices(ys.numpy(), False)
    require(len(train) == 47500 and not set(train).intersection(i for h in held for i in h), 'split')
    limit = 12 if opts.smoke else None
    evals = [np.asarray(held[i][:limit]+held[i+1][:limit]) for i in range(0, 2*args.tasks, 2)]
    data = torch.from_numpy(ds.data).permute(0, 3, 1, 2), ys, evals
    plans = base.schedules(args, ys.numpy(), train)
    report = dict(smoke=opts.smoke, short_config=vars(args), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), holdout=digest(json.dumps(held).encode()),
                  protocol=digest((ROOT/'notes/phase16-duration.md').read_bytes()),
                  sources={f: digest((ROOT/'experiments'/(f+'.py')).read_bytes())
                           for f in (*base.SOURCES, 'phase16_duration')}, arms={},
                  replication=provenance(), partial_study=True)
    check_origin(report)
    save_json(opts.out/'manifest.json', report)
    for name in ARMS:
        report['arms'][name] = base.run_arm(name, args, plans[name], data, opts.out, start)
    report['er_replay_prefix_equal'] = check_pair(report['arms'], plans, args)
    if not opts.smoke:
        report['contrasts'] = contrasts(report['arms'])
    report['seconds'] = time.monotonic()-start
    require(report['seconds'] < 4800, 'deadline')
    report['complete'] = True
    save_json(opts.out/'summary.json', report)


if __name__ == '__main__':
    main()
