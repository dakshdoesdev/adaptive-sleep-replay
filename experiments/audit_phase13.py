"""CPU-only closure check of the four archived Phase 13A records."""
import hashlib
import itertools
import json
from pathlib import Path

from .phase13_momentum import LABELS, SEEDS, decision, effects, matching, validate_counts


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    root = Path(__file__).resolve().parents[1]
    protocol = root/'notes/phase13-momentum-protocol.md'
    artifacts = root/'artifacts'
    closure = json.loads((artifacts/'phase13a_seed57/complete.json').read_text())
    require(closure['complete'] and tuple(closure['seeds']) == SEEDS and len(closure['rows']) == 4,
            'seed set')
    require(hashlib.sha256(protocol.read_bytes()).hexdigest() == closure['protocol_sha256'],
            'protocol digest')
    reports = []
    for i, seed in enumerate(SEEDS):
        row = closure['rows'][i]
        folder = artifacts/f'phase13a_seed{seed}'
        data = (folder/'seed.json').read_bytes()
        require(hashlib.sha256(data).hexdigest() == row['sha256'], 'record digest')
        r = json.loads(data)
        stage = json.loads((folder/'study.json').read_text())
        require(r['complete'] and r['partial_study'] and not r['official_test_loaded']
                and not r['smoke_only'] and row['seed'] == r['config']['seed'] == seed,
                'invalid scope')
        require(stage['partial_study'] and not stage['complete'] and stage['seeds'] == [seed]
                and stage['decision'] == decision([r]), 'staged decision')
        for f, h in r['source_sha256'].items():
            require(hashlib.sha256((root/'experiments'/f).read_bytes()).hexdigest() == h, f)
        if reports:
            for k in ('source_sha256', 'optimizer', 'heldout_partition_sha256', 'protocol'):
                require(r[k] == reports[0][k], k)
            require(r['config'] == dict(reports[0]['config'], seed=seed, no_amp=not row['amp']),
                    'configuration')
        arms = r['arms']
        require(tuple(arms) == tuple(r['order']) == LABELS[i:]+LABELS[:i], 'rotation')
        for name, arm in arms.items():
            validate_counts(arm, False)
            require(not any(arm[k] for k in ('skipped_updates', 'monitor_calls', 'monitor_examples')),
                    'skipped or monitored')
            require(len(arm['tasks']) == 5, 'task count')
            for j, task in enumerate(arm['tasks']):
                slots = list(range(0 if name.endswith('early') else 3, 432, 4)) if j else []
                require(task['chosen_slots'] == slots and task['wake_steps'] == 432
                        and task['replay_steps'] == len(slots) and task['memory_examples'] == 100*(j+1),
                        'per-task budget')
            acc = arm['tasks'][-1]['class_il_by_task']
            forget = sum(max(t['class_il_by_task'][j] for t in arm['tasks'][j:-1])-acc[j]
                         for j in range(4))/4
            require([sum(acc)/5, sum(acc[:-1])/4, acc[-1], forget] == [
                arm[k] for k in ('final_class_il_accuracy', 'final_old_accuracy',
                                 'final_last_task_accuracy', 'mean_forgetting')], 'metrics')
            require(round(100*acc[-1], 8) == row['newest_pct'][name], 'newest')
        checks = {f'{k}_vs_{l}': matching(arms[k], arms[l], 4)
                  for k, l in itertools.combinations(LABELS, 2)}
        flags = [v for pair in checks.values() for v in pair.values()]
        require(checks == r['matching'] and len(flags) == row['matching_flags'] == 126
                and all(flags), 'matching')
        require(effects(arms) == r['effects'] == stage['seed_effects'][str(seed)], 'effects')
        pct = row['newest_pct']
        ref = round(pct['reference_early'] - pct['reference_late'], 8)
        plain = round(pct['plain_early'] - pct['plain_late'], 8)
        require([ref, plain, round(plain-ref, 8)] ==
                [row[k] for k in ('reference_pp', 'plain_pp', 'interaction_pp')], 'contrasts')
        reports.append(r)
    require(decision(reports) == closure['decision'], 'gate')
    print('PASS', SEEDS, decision(reports))


if __name__ == '__main__':
    main()
