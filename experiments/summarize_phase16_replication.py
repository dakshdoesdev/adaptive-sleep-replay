"""Recheck a canonical prefix of staged ER replications and compute its decision."""
import argparse
import json
from pathlib import Path

from .audit_phase16 import verify
from .phase16_replication import ARMS, SEEDS, contrasts, digest, gate, require


def summarize(folders, data_dir):
    require(1 <= len(folders) <= len(SEEDS), 'use a nonempty registered prefix')
    rows = []
    for folder, seed in zip(folders, SEEDS):
        raw = (folder/'summary.json').read_bytes()
        record = json.loads(raw)
        require(record['short_config']['seed'] == seed and not record['smoke']
                and record['partial_study'], 'seed order or scope')
        verify(record, data_dir)
        cpu = (folder/'cpu.json').read_bytes()
        check = json.loads(cpu)
        require(check['verified'] and check['seed'] == seed, 'CPU check missing')
        for key in (*ARMS, 'er12-mid'):
            state = check['cpu_fp32'][key]
            arm, sep, _ = key.partition('-')
            row = record['arms'][arm]['tasks'][4 if sep else -1]
            n = 500*len(row['by_task'])
            require(state['updates'] == row['updates'] and state['images'] == n and
                    state['cuda_correct'] == round(row['metrics']['global_pct']*n/100) and
                    state['cpu_correct'] == sum(state['correct_by_pair']), 'CPU record mismatch')
        rows.append(dict(seed=seed, sha256=digest(raw), cpu_sha256=digest(cpu),
                         **contrasts(record['arms'])))
    return gate(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('folders', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folders, args.data_dir), indent=2, allow_nan=False))
