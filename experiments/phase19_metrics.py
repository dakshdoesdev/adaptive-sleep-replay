"""Registered historical-target bookkeeping, measurements and seed-paired gates."""
import hashlib
import math
from statistics import mean

import torch
from torch.nn import functional as F

from .phase10_balance import training_loss
from .phase12_fixed_placement import hash_tensor
from .phase15_calibration import require
from .phase17_replication import describe

ORDERS = {87: 'AD', 88: 'DA', 89: 'AD', 90: 'DA'}
WEIGHTS = {'A': 0., 'D': .2}
SMOKE = 987
ADVANTAGES = ('distance_reduction', 'resident_margin', 'dev_margin', 'error_reduction')


def objective(z, y, nw, task, targets, weight):
    base = training_loss(z, y[:nw], y[nw:], task, 'class_balanced', 4)
    if task == 0:
        require(len(y) == nw and targets is None, 'wake only')
        return base, None
    require(targets.shape == z[nw:].shape and targets.dtype == torch.float32
            and not targets.requires_grad, 'target shape or gradient')
    mse = F.mse_loss(z[nw:].float(), targets)
    return base + (task/(1+task))*weight*mse, mse


def residents(memory):
    return [int(x) for c in sorted(memory.slots) for x in memory.slots[c]]


class Targets:
    """Synchronize the ID map after each atomic reservoir window."""
    def __init__(self):
        self.rows = {}
        self.positions = {}

    def admit(self, memory, ids, labels, seen, pending, offset):
        require(pending.shape == (len(ids), 10) and pending.dtype == torch.float32
                and not pending.requires_grad and torch.isfinite(pending).all(), 'pending')
        first = {}
        for j, idx in enumerate(ids.tolist()):
            if idx not in seen:
                first.setdefault(idx, j)
        memory.admit(ids, ids, labels, seen)
        live = set(residents(memory))
        require(len(live) == memory.size(), 'duplicate resident')
        for idx in self.rows.keys() - live:
            del self.rows[idx], self.positions[idx]
        for idx in sorted(live - self.rows.keys()):
            require(idx in first, 'missing first occurrence')
            self.rows[idx] = pending[first[idx]].clone()
            self.positions[idx] = offset + first[idx]

    def fetch(self, ids):
        return torch.stack([self.rows[int(x)] for x in ids])

    def stamp(self, ids, include_values=True):
        h = hashlib.sha256()
        hash_tensor(h, torch.tensor([[i, self.positions[i]] for i in ids], dtype=torch.long))
        if include_values:
            hash_tensor(h, self.fetch(ids))
        return h.hexdigest()

    def save(self, path):
        tmp = path.with_suffix('.tmp')
        torch.save((self.positions, self.rows), tmp)
        tmp.replace(path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path, sha):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, 'target checkpoint')
        obj = cls()
        obj.positions, obj.rows = torch.load(path, weights_only=True, map_location='cpu')
        require(obj.rows.keys() == obj.positions.keys() and
                all(x.dtype == torch.float32 and x.shape == (10,) and torch.isfinite(x).all()
                    for x in obj.rows.values()), 'saved targets')
        return obj


def measures(z, y, last, target=None):
    z, y = z.detach().double().cpu(), y.cpu()
    require(torch.isfinite(z).all() and z.shape == (len(y), 10)
            and (y < 2*last).all(), 'earlier readout')
    ix = torch.arange(len(y))
    truth = z[ix, y]
    result = dict(n=len(y), newest=(truth-z[:, 2*last:2*last+2].amax(1)).mean().item(),
                  within=(truth-z[ix, y ^ 1]).mean().item(),
                  errors=int((z.argmax(1)//2 == last).sum()))
    if target is not None:
        delta = z-target.double()
        centered = delta-delta.mean(1, keepdim=True)
        result.update(distance=centered.square().sum(1).mean().item(),
                      raw_mse=delta.square().mean().item(),
                      target_wrong=(target.argmax(1) != y).double().mean().item())
        require(0 <= result['distance'] <= 10*result['raw_mse']+1e-10, 'centering')
    return result


def endpoints(tasks):
    end = tasks[-1]
    result = dict(end['metrics'])
    result['pairs'] = [round(100*x, 6) for x in end['by_task']]
    result.update(end['evaluation']['confusion'])
    for key in ('resident', 'dev'):
        first = [t[key][0] for t in tasks[:-1]]
        final = end[key]
        require(len(final) == len(first) and
                [a['id'] for a in first] == [a['id'] for a in final], 'paired population')
        for field in ('newest', 'within'):
            result[key+'_'+field] = mean(b[field]-a[field] for a,b in zip(first, final))
    for field in ('distance', 'raw_mse', 'target_wrong'):
        result[field] = mean(x[field] for x in end['resident'])
    require(sum(x['errors'] for x in end['dev']) == result['old_to_new'], 'error direction')
    return result


def contrast(arms):
    a,d = [endpoints(arms[k]['tasks']) for k in 'AD']
    result = dict(distance_reduction=a['distance']-d['distance'],
                  resident_margin=d['resident_newest']-a['resident_newest'],
                  dev_margin=d['dev_newest']-a['dev_newest'],
                  error_reduction=a['old_to_new']-d['old_to_new'])
    for key in ('resident_within','dev_within','raw_mse','target_wrong',
                'new_to_old','old_to_other_old','cross_task_errors'):
        result[key] = d[key]-a[key]
    for key in ('global_pct','old_pct','newest_pct','masked_pct'):
        result[key] = round(d[key]-a[key], 6)
    result['pairs'] = [round(x-y, 6) for x,y in zip(d['pairs'],a['pairs'])]
    return result


def decision(rows):
    require(0 < len(rows) <= 4 and [r['seed'] for r in rows] == list(ORDERS)[:len(rows)],
            'canonical prefix')
    complete = len(rows) == 4
    result = dict(registered=list(ORDERS), complete=complete, rows=rows,
                  status='pending', advance=False)
    if len(rows) < 2:
        return result
    def stats(values):
        require(all(math.isfinite(v) for v in values), 'finite endpoints')
        return dict(describe(values), mean=mean(values))
    s = {k:stats([r['delta'][k] for r in rows]) for k in rows[0]['delta'] if k != 'pairs'}
    result.update(summary=s, pairs=[stats([r['delta']['pairs'][j] for r in rows])
                                    for j in range(5)])
    if complete:
        flags = {k:s[k]['mean'] > 0 and s[k]['positive'] >= 3 for k in ADVANTAGES}
        flags.update(global_gain=s['global_pct']['mean'] >= 1,
                     global_signs=s['global_pct']['positive'] >= 3,
                     earlier=s['old_pct']['mean'] > 0,
                     newest=s['newest_pct']['mean'] >= -1,
                     masked=s['masked_pct']['mean'] >= -1)
        passed = all(flags.values())
        result.update(criteria=flags, advance=passed, status='pass' if passed else 'fail')
    return result
