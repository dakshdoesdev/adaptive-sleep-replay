"""Stage, verify and summarize the registered Phase 17 pairs without retraining the pilot."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys
import time

import torch

from . import phase17_coverage as pilot
from . import audit_phase17 as audit
from .phase15_calibration import digest, require, save_json

SEEDS = (79, 80, 81, 82)
SMOKE = 979
KEYS = ('global_pct', 'old_pct', 'newest_pct', 'masked_pct', 'cross_task_errors')
T95 = {1: 12.7062047364, 2: 4.3026527297, 3: 3.1824463053}


def order(seed):
    if seed == SMOKE:
        return pilot.ARMS[::-1]
    require(seed in SEEDS, 'unregistered seed')
    return pilot.ARMS[::-1] if SEEDS.index(seed) % 2 else pilot.ARMS


def setup(seed, data_dir):
    names = order(seed)
    args, data, _, report = pilot.setup(seed == SMOKE, data_dir)
    previous = pilot.ROOT/'artifacts/phase17_coverage/78'
    origin = json.loads((previous/'summary.json').read_text())
    for k in ('runner', 'registration', 'sources', 'holdout', 'torch', 'gpu'):
        require(report[k] == origin[k], 'changed '+k)
    verifier = digest(Path(audit.__file__).read_bytes())
    require(verifier == json.loads((previous/'cpu.json').read_text())['verifier'], 'audit source')
    args.seed = seed
    labels = data[1].numpy()
    train, _ = pilot.split_indices(labels, False)
    plan = pilot.base.schedules(args, labels, train)['er6']
    report.update(config=vars(args), order=list(names), verifier=verifier,
                  selector=digest(Path(__file__).read_bytes()),
                  replication=digest((pilot.ROOT/'notes/phase17-replication.md').read_bytes()))
    return args, data, plan, report


def contrasts(arms):
    a, b = [arms[name]['tasks'][-1] for name in pilot.ARMS]
    changes = pilot.decision(a, b)
    del changes['replicate']  # The pilot flag has no role in this study.
    changes['masked_pairs'] = [round((y-x)*100, 6) for x,y in zip(a['masked'], b['masked'])]
    changes['wrong_pairs'] = [y-x for x,y in zip(a['metrics']['cross_by_pair'],
                                                  b['metrics']['cross_by_pair'])]
    return changes


def run(seed, data_dir, folder):
    start = time.monotonic()
    args, data, plan, report = setup(seed, data_dir)
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == report['gpu']
            and str(torch.__version__) == report['torch'], 'environment')
    folder.mkdir(exist_ok=False, parents=True)
    save_json(folder/'manifest.json', report)
    finished = {}
    for name in report['order']:
        finished[name] = pilot.run_arm(name, args, plan, data, folder, start)
    # Store named arms in the canonical analysis order regardless of execution order.
    report['arms'] = {name: finished[name] for name in pilot.ARMS}
    report['coverage'] = pilot.verify_pair(report, args, plan)
    if seed != SMOKE:
        report['contrasts'] = contrasts(report['arms'])
    report.update(complete=True, seconds=time.monotonic()-start,
                  permutation_bytes=sys.getsizeof(bytearray(range(50))),
                  random_bytes=sys.getsizeof(pilot.random.Random(0)))
    save_json(folder/'summary.json', report)


def verify(report, data_dir, local=None):
    seed = report['config']['seed']
    args, data, plan, expected = setup(seed, data_dir)
    require(report['complete'] and report['seconds'] < 3600 and 'decision' not in report
            and all(report[k] == v for k,v in expected.items()), 'scope or provenance')
    require(pilot.verify_pair(report, args, plan) == report['coverage'], 'manipulation')
    if seed == SMOKE:
        require('contrasts' not in report, 'smoke')
    else:
        require(report['contrasts'] == contrasts(report['arms']), 'contrasts')
    states = {}
    if local:
        require(json.loads((local/'manifest.json').read_text()) == expected, 'manifest')
    for name, arm in report['arms'].items():
        audit.audit_streams(name, arm['tasks'], args, plan, data[1])
        if local:
            require(arm == json.loads((local/(name+'.json')).read_text()), 'arm file')
            states[name] = audit.reload_cpu(local, name, arm, args, data)
    return dict(seed=seed, verified=True, cpu_fp32=states)


def describe(x):
    n = len(x)
    m = mean(x)
    stats = dict(mean=round(m, 8), positive=sum(t > 0 for t in x), span=[min(x), max(x)])
    if n > 1:
        sd = stdev(x)
        h = T95[n-1]*sd/sqrt(n)
        stats.update(sd=round(sd, 8), t95=[round(m-h, 8), round(m+h, 8)])
    return stats


def gate(rows):
    require(0 < len(rows) <= len(SEEDS) and [r['seed'] for r in rows] == list(SEEDS[:len(rows)]),
            'require canonical prefix')
    stats = {k: describe([r[k] for r in rows]) for k in KEYS}
    for k in ('pairs', 'masked_pairs', 'wrong_pairs'):
        stats[k] = [describe([r[k][j] for r in rows]) for j in range(5)]
    g, o, n = [stats[k] for k in KEYS[:3]]
    complete = len(rows) == len(SEEDS)
    return dict(registered=list(SEEDS), complete=complete, rows=rows, summary=stats,
                advance=complete and g['mean'] >= 1 and g['positive'] >= 3
                and o['mean'] > 0 and o['positive'] >= 3 and n['mean'] >= -1
                and n['span'][0] >= -3 and min(p['mean'] for p in stats['pairs'][:2]) >= -2)


def summarize(folders, data_dir):
    require(1 <= len(folders) <= len(SEEDS), 'prefix length')
    rows = []
    for seed, folder in zip(SEEDS, folders):
        raw = (folder/'summary.json').read_bytes()
        cpu = (folder/'cpu.json').read_bytes()
        report, check = json.loads(raw), json.loads(cpu)
        require(report['config']['seed'] == check['seed'] == seed and check['verified']
                and check['summary_sha256'] == digest(raw), 'order or missing audit')
        verify(report, data_dir)
        for name, arm in report['arms'].items():
            end = arm['tasks'][-1]
            state = check['cpu_fp32'][name]
            require(state['cuda_correct'] == [round(a*500) for a in end['by_task']]
                    and state['cuda_cross'] == end['metrics']['cross_by_pair']
                    and len(state['cpu_correct']) == len(state['cpu_cross']) == 5, 'CPU record')
        rows.append(dict(seed=seed, sha256=digest(raw), cpu_sha256=digest(cpu),
                         **report['contrasts']))
    return gate(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True)
    commands = p.add_subparsers(dest='action', required=True)
    train = commands.add_parser('run')
    train.add_argument('--out', type=Path, required=True)
    seeds = train.add_mutually_exclusive_group(required=True)
    seeds.add_argument('--seed', type=int, choices=SEEDS)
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
