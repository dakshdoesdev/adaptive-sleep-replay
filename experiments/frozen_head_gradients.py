"""In-sample terminal-memory diagnostic. No update or proposed projection is applied."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .phase15_calibration import TrainingOnly, require, digest, Preprocess
from .replay_quota import build_model
from .replay_utility import split_indices


def measure(features, weight, y):
    x = F.pad(features.double(), (0, 1), value=1.)
    w = weight.double().detach().requires_grad_(True)
    z = x @ w.T
    mask = torch.arange(10)[None, :]//2 != y[:, None]//2
    restricted = z.masked_fill(mask, -torch.inf)
    p, q = z.detach().softmax(1), restricted.detach().softmax(1)
    e = F.one_hot(y, 10)
    old = y < 8
    require(int(old.sum()) == 400 and len(y) == 500, 'memory size')
    g = (p-e)[~old].T @ x[~old]/100
    terms = dict(within=q-e, group=p-q, full=p-e)
    losses = dict(within=F.cross_entropy(restricted[old], y[old]),
                  group=(z[old].logsumexp(1)-restricted[old].logsumexp(1)).mean(),
                  full=F.cross_entropy(z[old], y[old]))
    by_pair = {}
    worst = 0.
    for key, coeff in terms.items():
        grads = torch.stack([coeff[y//2 == t].T @ x[y//2 == t]/100 for t in range(4)])
        manual = grads.mean(0)
        auto, = torch.autograd.grad(losses[key], w, retain_graph=True)
        worst = max(worst, (auto-manual).abs().max().item())
        by_pair[key] = torch.cat([manual[None], grads])
    residual = (by_pair['within']+by_pair['group']-by_pair['full']).abs().max().item()
    require(worst < 1e-10 and residual < 1e-10, 'gradient mismatch')
    rows = {}
    for i, name in enumerate(('pooled', '01', '23', '45', '67')):
        rows[name] = {}
        for key, values in by_pair.items():
            h = values[i]
            denom = (g.norm()*h.norm()).item()
            dot = (g*h).sum().item()
            rows[name][key] = dict(dot=dot, cosine=dot/denom if denom else None)
    return dict(rows=rows, max_autograd_error=worst, max_sum_error=residual)


def run(archive, data_dir):
    root = Path(__file__).resolve().parents[1]
    summary = root/'artifacts/phase15_seed72/summary.json'
    report = json.loads(summary.read_text())
    ds = TrainingOnly(data_dir, train=True, download=False)
    labels = np.asarray(ds.targets)
    train, held = split_indices(labels, False)
    require(report['holdout'] == digest(json.dumps(held).encode()), 'partition')
    model = build_model('resnet18', 'cifar10', 10).eval()
    pre = Preprocess(torch.device('cpu'), 0, False)
    results = {}
    expected = report['arms']['er500']['tasks'][-1]['slots']
    for name in ('er500', 'mixed', 'dedicated'):
        path = archive/(name+'.pt')
        arm = report['arms'][name]
        require(digest(path.read_bytes()) == arm['checkpoint_sha256'], 'checkpoint digest')
        state = torch.load(path, weights_only=True, map_location='cpu')
        ids = np.array([int(i) for k in sorted(state['slots']) for i in state['slots'][k]], dtype='<i8')
        require(digest(ids.tobytes()) == expected == arm['tasks'][-1]['slots'], 'different IDs')
        require(len(set(ids)) == 500 and set(ids) <= set(train), 'invalid IDs')
        y = torch.tensor(labels[ids])
        require(torch.bincount(y).tolist() == [50]*10, 'class balance')
        model.load_state_dict(state['model'])
        with torch.no_grad():
            backbone = torch.nn.Sequential(*list(model.children())[:-1]).eval()
            x = torch.from_numpy(ds.data[ids]).permute(0,3,1,2)
            features = torch.cat([backbone(pre(v)).flatten(1) for v in x.split(64)])
            weight = torch.cat([model.fc.weight, model.fc.bias[:, None]], dim=1)
        results[name] = measure(features, weight, y)
    return dict(source=digest(summary.read_bytes()), slots=expected, arms=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--data-dir', required=True)
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
