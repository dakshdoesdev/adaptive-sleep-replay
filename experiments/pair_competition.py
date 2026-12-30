"""CPU audit of trusted Phase 15 states. No fitting. See notes/pair-competition.md."""
import argparse
import itertools
import json
from pathlib import Path

import torch

from .phase15_calibration import TrainingOnly, require, digest
from .replay_quota import build_model
from .replay_utility import split_indices
from .phase10_training import Preprocess


def contradictions(z, y, inside):
    maxima = z.reshape(len(y), -1, 2).amax(2)
    required = maxima - z.gather(1, y[:, None])
    available = inside.clone()
    pairs = []
    for a, b in itertools.combinations(range(maxima.shape[1]), 2):
        def ranked(group, other):
            ids = torch.where(available & (y//2 == group))[0]
            return ids[required[ids, other].argsort(descending=True, stable=True)]
        for i, j in zip(ranked(a, b), ranked(b, a)):
            if required[i, b] + required[j, a] <= 1e-10:
                break
            available[i] = available[j] = False
            pairs.append((int(i), int(j)))
    require(len(set(itertools.chain.from_iterable(pairs))) == 2*len(pairs), 'reused row')
    return pairs


def measure(logits, y):
    z = logits.double()
    ids = torch.arange(len(y))
    group = y//2
    pair = z.reshape(len(y), -1, 2)[ids, group]
    inside = (pair.argmax(1) == y % 2)
    pred = z.argmax(1)
    correct = pred == y
    outside = torch.arange(z.shape[1])[None, :]//2 != group[:, None]
    outsider = z.masked_fill(~outside, -torch.inf).argmax(1)
    own, other = z[ids, y], z[ids, outsider]
    beats = (own > other) | ((own == other) & (y < outsider))
    require(torch.equal(inside & beats, correct), 'top-1 identity')
    within = pair.logsumexp(1)-own
    between = z.logsumexp(1)-pair.logsumexp(1)
    ce = torch.nn.functional.cross_entropy(z, y, reduction='none')
    error = (ce-within-between).abs().max().item()
    require(error < 1e-10, 'CE identity')
    cross = (pred//2 != group)
    gap = int((inside & ~beats).sum())
    require(gap == int(inside.sum()-correct.sum()) and
            gap == int(cross.sum()-(cross & ~inside).sum()), 'error partition')
    conflicts = len(contradictions(z, y, inside))
    upper = int(inside.sum())-conflicts
    require(upper >= int(correct.sum()), 'invalid ceiling')
    return dict(n=len(y), correct=int(correct.sum()), masked=int(inside.sum()),
                cross=int(cross.sum()), masked_rescues=gap, both_wrong_cross=int((cross & ~inside).sum()),
                conflicts=conflicts, static_upper_pct=100*upper/len(y), global_ce=ce.mean().item(),
                within_ce=within.mean().item(), group_ce=between.mean().item(), residual=error)


@torch.inference_mode()
def run(archive, data_dir):
    root = Path(__file__).resolve().parents[1]/'artifacts/phase15_seed72'
    report = json.loads((root/'summary.json').read_text())
    previous = json.loads((root/'cpu-verification.json').read_text())
    data = TrainingOnly(data_dir, train=True, download=False)
    y = torch.tensor(data.targets)
    _, held = split_indices(y.numpy(), False)
    require(report['holdout'] == digest(json.dumps(held).encode()), 'split')
    ids = torch.tensor(held).flatten()
    x = torch.from_numpy(data.data).permute(0, 3, 1, 2)[ids]
    pre = Preprocess(torch.device('cpu'), 0, False)
    model = build_model('resnet18', 'cifar10', 10).eval()
    result = {}
    for name, r in report['arms'].items():
        path = archive/(name+'.pt')
        require(digest(path.read_bytes()) == r['checkpoint_sha256'], 'state digest')
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'])
        logits = torch.cat([model(pre(batch)) for batch in x.split(64)])
        require(torch.isfinite(logits).all(), 'logits')
        row = measure(logits, y[ids])
        require(row['correct'] == previous[name]['correct'], name+' CPU count changed')
        result[name] = row
    return dict(seed=72, precision='CPU FP32, FP64 reductions', torch=str(torch.__version__),
                summary_sha256=digest((root/'summary.json').read_bytes()), arms=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--data-dir', required=True)
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
