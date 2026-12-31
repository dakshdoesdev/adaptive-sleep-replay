"""Causal stream, masked objectives and registered Phase 20 criteria."""
import hashlib
import math
import random

import torch
from torch.nn import functional as F

from .phase12_fixed_placement import hash_tensor
from .phase15_calibration import require
from .phase17_coverage import fingerprint
from .phase17_replication import describe

ORDERS = {91: 'RE', 92: 'ER', 93: 'RE', 94: 'ER'}
SMOKE = 991
BIAS_FIELDS = ('wake_mass', 'replay_mass', 'current_fraction', 'wake_bias',
               'replay_bias', 'pair_bias', 'identity_error')
SCALARS = ('global_pct', 'old_pct', 'newest_pct', 'masked_pct', 'cross_task_errors',
           'old_to_new', 'new_to_old', 'old_to_other_old')
VECTORS = ('pairs', 'masked_pairs', 'wrong_pairs')


def snapshot_draw(slots, seed, task, window):
    """No wake inputs. Only resident IDs as of the previous window."""
    pool = {c:tuple(map(int, rows)) for c,rows in slots.items() if rows}
    require(task > 0 and pool, 'no replay at task zero or from empty memory')
    rng = random.Random(11261*seed + 4099*task + 31*window)
    order = sorted(pool)
    rng.shuffle(order)
    labels = [order[i % len(order)] for i in range(128)]
    ids = [pool[c][rng.randrange(len(pool[c]))] for c in labels]
    return torch.tensor(ids), torch.tensor(labels)


def record_write(h, label, slot, old_id, new_id):
    h.update(f'{label},{slot},{old_id},{new_id}\n'.encode('ascii'))


class _TrackedSlots(list):
    """Observe even an admission immediately evicted in the same window."""
    def __init__(self, values, label, h):
        super().__init__(values)
        self.label, self.h = label, h

    def append(self, value):
        record_write(self.h, self.label, len(self), -1, int(value))
        super().append(value)

    def __setitem__(self, j, value):
        record_write(self.h, self.label, j, int(self[j]), int(value))
        super().__setitem__(j, value)


def commit_window(memory, ids, labels, unique, hashes):
    classes = set(labels.tolist())
    for c in classes:
        memory.slots[c] = _TrackedSlots(memory.slots.get(c, []), c, hashes['writes'])
    memory.admit(ids, ids, labels, unique)
    for c in classes:
        memory.slots[c] = list(memory.slots[c])
    hashes['admissions'].update(bytes.fromhex(fingerprint(memory.slots)))


def supports(observed, incoming):
    """Pure transition, called once on the current wake mini-batch."""
    present = torch.zeros(10, dtype=torch.bool)
    require(incoming.ndim == 1 and len(incoming) and
            bool(((incoming >= 0) & (incoming < 10)).all()), 'invalid wake class')
    present[incoming] = True
    return present, observed | present


def masked(z, labels, support):
    require(bool(((labels >= 0) & (labels < 10)).all()) and bool(support[labels].all()),
            'target outside support')
    return z.float().masked_fill(~support, -torch.inf)


def loss_and_bias(logits, y, nw, present, union, task, arm):
    """Dense FP32 training loss and detached FP64 bias decomposition."""
    require(arm in 'RE' and len(arm) == 1 and bool((~present | union).all()), 'arm or support')
    require((len(y) > nw) == (task > 0) and len(y) == len(logits), 'replay eligibility')
    require(0 < nw <= len(y) and 0 <= task < 5, 'invalid batch or task')
    wake = masked(logits[:nw], y[:nw], present if arm == 'E' else union)
    loss = F.cross_entropy(wake, y[:nw])
    replay = None
    if task:
        replay = masked(logits[nw:], y[nw:], union)
        loss = (loss + task*F.cross_entropy(replay,y[nw:]))/(1+task)
    with torch.no_grad():
        pair = slice(2*task, 2*task+2)
        require(bool((y[:nw]//2 == task).all()), 'wrong wake task')
        def terms(rows, target):
            prob = rows.detach().double().softmax(1)
            one = (torch.arange(10, device=y.device)[None,:] == target[:,None]).double()
            return (prob[:,pair].sum(1).mean(), one[:,pair].sum(1).mean(),
                    (prob-one).mean(0)[pair].sum())
        pw, _, direct_w = terms(wake, y[:nw])
        pr = frac = direct_r = pw.new_zeros(())
        if task:
            pr, frac, direct_r = terms(replay, y[nw:])
        gw = (pw-1)/(1+task)
        gr = task*(pr-frac)/(1+task)
        err = torch.maximum((gw-direct_w/(1+task)).abs(), (gr-task*direct_r/(1+task)).abs())
        if arm == 'E':
            err = torch.maximum(err, gw.abs())
        values = torch.stack((pw,pr,frac,gw,gr,gw+gr,err)).tolist()
        require(all(math.isfinite(v) for v in values) and values[-1] < 1e-12, 'bias identity')
    return loss, dict(zip(BIAS_FIELDS, values))


def reconstruct(args, schedule, labels, rows):
    """Independent Python replay of admissions, draws and prefix support from training IDs."""
    pools = [[] for _ in range(10)]
    streams = [random.Random(args.seed*7237+191*c) for c in range(10)]
    counts = [0]*10
    observed = set()
    require(len(rows) == len(schedule) == args.tasks, 'incomplete stream')
    for t,(plan,row) in enumerate(zip(schedule,rows)):
        seen = set()
        current = singles = 0
        h = {k:hashlib.sha256() for k in
             ('writes','admissions','replay_ids','labels','supports','wake_ids','wake_labels')}
        for w,ids in enumerate(plan.reshape(-1,512).tolist()):
            if t:
                rng = random.Random(args.seed*11261 + t*4099 + w*31)
                keys = [c for c in range(10) if pools[c]]
                rng.shuffle(keys)
                classes = (keys*128)[:128]
                draw = [rng.choice(pools[c]) for c in classes]
                require(labels[draw].tolist() == classes and set(classes) <= observed, 'pool')
                now = sum(c//2 == t for c in classes)
                require(w != 0 or now == 0, 'early admission')
                current += now
                hash_tensor(h['replay_ids'],torch.tensor(draw))
                hash_tensor(h['labels'],torch.tensor(classes))
            for j in range(4):
                ix = ids[j*128:j*128+128]
                y = labels[ix]
                batch = set(y.tolist())
                require(all(c//2 == t for c in batch), 'wake labels')
                observed.update(batch)
                singles += len(batch)==1
                hash_tensor(h['wake_ids'],torch.tensor(ix))
                hash_tensor(h['wake_labels'],y)
                hash_tensor(h['supports'],torch.tensor([[c in group for c in range(10)]
                                                       for group in (batch,observed)]))
            for idx,c in zip(ids,labels[ids].tolist()):
                if idx in seen:
                    continue
                seen.add(idx)
                counts[c] += 1
                index = counts[c]-1 if counts[c] <= 50 else streams[c].randrange(counts[c])
                if index < 50:
                    old = -1
                    if len(pools[c]) < 50:
                        pools[c].append(idx)
                    else:
                        old,pools[c][index] = pools[c][index],idx
                    record_write(h['writes'],c,index,old,idx)
            live = dict(enumerate(pools))
            h['admissions'].update(bytes.fromhex(fingerprint(live)))
        require(all(v.hexdigest()==row['hashes'][k] for k,v in h.items()), 'prefix or memory')
        require(row['slots']==fingerprint(live) and row['current_replay']==current
                and row['older_replay']==(32*len(plan) if t else 0)-current
                and row['singletons']==singles, 'resident or label dose')


def confusion(hist):
    cut = 2*(len(hist)-1)
    return dict(old_to_new=sum(sum(row[cut:cut+2]) for row in hist[:-1]),
                new_to_old=sum(hist[-1][:cut]),
                old_to_other_old=sum(sum(row[:cut])-sum(row[2*i:2*i+2])
                                     for i,row in enumerate(hist[:-1])))


def contrast(arms):
    r,e = [arms[k]['tasks'][-1] for k in 'RE']
    out = {k:round(e['metrics'][k]-r['metrics'][k],6) for k in SCALARS}
    for dst,src in [('pairs','by_task'),('masked_pairs','masked')]:
        out[dst] = [round(100*(b-a),6) for a,b in zip(r[src],e[src])]
    out['wrong_pairs'] = [b-a for a,b in zip(r['metrics']['cross_by_pair'],e['metrics']['cross_by_pair'])]
    return out


def decision(rows):
    require(0 < len(rows) <= 4 and [r['seed'] for r in rows] == list(ORDERS)[:len(rows)],
            'canonical prefix only')
    def stats(vals):
        return dict(describe(vals), negative=sum(v<0 for v in vals))
    s = {k:stats([r['delta'][k] for r in rows]) for k in SCALARS}
    for key in VECTORS:
        s[key] = [stats([r['delta'][key][j] for r in rows]) for j in range(5)]
    result = dict(registered=list(ORDERS),complete=len(rows)==4,advance=False,
                  status='pending',rows=rows,summary=s)
    if len(rows)==4:
        g,o,n = (s[k] for k in ('global_pct','old_pct','newest_pct'))
        flags = dict(global_gain=g['mean']>=1, global_sign=g['positive']>=3,
                     earlier_gain=o['mean']>0, earlier_sign=o['positive']>=3,
                     newest_mean=n['mean']>=-1, newest_min=n['span'][0]>=-3,
                     masked_mean=s['masked_pct']['mean']>=-1,
                     first=s['pairs'][0]['mean']>=-2, second=s['pairs'][1]['mean']>=-2)
        protection = s['old_to_new']['mean']<0 and s['old_to_new']['negative']>=3
        passed = all(flags.values())
        result.update(criteria=flags,protection=protection,advance=passed,
                      status='pass' if passed else 'fail')
    return result
