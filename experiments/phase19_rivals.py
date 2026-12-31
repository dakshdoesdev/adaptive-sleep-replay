"""Read-only CPU analysis of the archived Phase 19 pairs. No training entry point."""
import argparse
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
from statistics import mean, stdev
import time

import numpy as np
import torch

from . import phase19_logits as frozen
from .phase10_training import Preprocess
from .phase12_fixed_placement import model_fingerprint
from .phase15_calibration import require
from .phase19_metrics import Targets
from .replay_quota import build_model

ROOT = frozen.ROOT
BASE = ROOT/'artifacts/phase19_logits'
SEEDS = (87, 88, 89, 90)
COMPLETE = '63dd6357ec1843e45801076d55981fe56f38fec3fabfadde53ef29f8de97c658'
DESIGN = 'a48b24db1f473ac89eda03b6d59caf17b5a75361b038b10e858c484a2b2b94a1'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def direction(z, a, y, j):
    """Components of the analytic logit margin direction, never backpropagated."""
    p = z.softmax(1)
    ix = torch.arange(len(y))
    margin = z[ix,y]-z[ix,j]
    anchor = a[ix,y]-a[ix,j]
    return 1-p[ix,y]+p[ix,j], -.04*(margin-anchor)


def rival(a, y):
    x = a.clone()
    x[torch.arange(len(y)),y] = -torch.inf
    j = x.argmax(1)
    ties = (x == x.amax(1,keepdim=True)).sum(1) > 1
    return j, ties


def avg(x):
    return x.double().mean().item() if x.numel() else None


def count(x):
    return int(x.sum())


def did(strata, key):
    w,c = (strata[k] for k in ('wrong','correct'))
    if key == 'rate':
        if not w['n'] or not c['n']:
            return None
        def shift(t):
            return Fraction(t['D']['hits']-t['A']['hits'], t['n'])
        return float(shift(w)-shift(c))
    if any(t[k][key] is None for t in (w,c) for k in 'AD'):
        return None
    return (w['D'][key]-w['A'][key])-(c['D'][key]-c['A'][key])


def pair_stats(targets, logits, y):
    a = targets['A']
    j, rival_ties = rival(a, y)
    ix = torch.arange(len(y))
    wrong = a.argmax(1) != y
    norms = {k:(v-v.mean(1,keepdim=True)).norm(dim=1) for k,v in logits.items()}
    common = (norms['A'] > 0) & (norms['D'] > 0)
    strata = {}
    for group,mask in [('wrong',wrong),('correct',~wrong)]:
        usable = mask & common
        row = dict(n=count(mask), scaled_n=count(usable), rival_ties=count(mask & rival_ties))
        for k,z in logits.items():
            t = targets[k]
            ce,penalty = direction(z,t,y,j)
            raw = z[ix,y]-z[ix,j]
            anchor = t[ix,y]-t[ix,j]
            hit = z.argmax(1) == j
            tied = (t == t.amax(1,keepdim=True)).sum(1) > 1
            row[k] = dict(hits=count(mask & hit), rate=avg(hit[mask]), raw=avg(raw[mask]),
                          scaled=avg(raw[usable]/norms[k][usable]), norm=avg(norms[k][mask]),
                          zero_norm=count(mask & (norms[k] == 0)), target_ties=count(mask & tied),
                          terminal_ties=count(mask & ((z == z.amax(1,keepdim=True)).sum(1)>1)),
                          target_wrong=count(mask & (t.argmax(1) != y)), anchor=avg(anchor[mask]),
                          below=count(mask & (anchor < -25)), fraction_below=avg(anchor[mask] < -25),
                          equal=count(mask & (anchor == -25)), ce=avg(ce[mask]),
                          penalty_at_point_two=avg(penalty[mask]))
        strata[group] = row
    return dict(strata=strata, disagreement=count(a.argmax(1) != targets['D'].argmax(1)),
                contrasts={key:did(strata,key) for key in ('rate','raw','scaled')})


def alignment(u, v):
    require(len(u) == len(v) == 8, 'rival support')
    numerator = 8*sum(x*y for x,y in zip(u,v))-sum(u)*sum(v)
    return numerator/(8*50*250)


def dev_stats(z, y, arm, cpu):
    pred = z.argmax(1)
    pair = y//2
    newest = pair == 4
    both = torch.arange(2)[None,:]+2*pair[:,None]
    masked = 2*pair + z.gather(1,both).argmax(1)
    correct = [count((pred == y) & (pair == j)) for j in range(5)]
    cross = [count((pred//2 != j) & (pair == j)) for j in range(5)]
    oracle = [count((masked == y) & (pair == j)) for j in range(5)]
    require(all(count(y == c) == 250 for c in range(10)), 'dev counts')
    end = arm['tasks'][-1]
    cuda = dict(correct=[round(a*500) for a in end['by_task']],
                cross=end['metrics']['cross_by_pair'], oracle=[round(a*500) for a in end['masked']])
    require(cpu['cuda_correct'] == cuda['correct'] and cpu['cuda_cross'] == cuda['cross'],
            'CUDA provenance')
    counts = dict(correct=correct, cross=cross, oracle=oracle)
    def changes(ref):
        return {key:[a-b for a,b in zip(counts[key],ref[key])] for key in ref}
    first = count(newest & (pred < 2))
    earlier = count(newest & (pred < 8))
    require(earlier == cross[4], 'newest direction')
    return dict(**counts, global_pct=sum(correct)/25, masked_pct=sum(oracle)/25,
                wrong_pair=sum(cross), within_error=len(y)-sum(correct)-sum(cross),
                newest_first=first, newest_earlier=earlier,
                minus_cuda=changes(cuda),
                first_minus_cuda=first-sum(end['hist'][4][:2]),
                minus_archived_cpu=changes(dict(correct=cpu['cpu_correct'],cross=cpu['cpu_cross'])))


def class_rows(targets, logits, train_y, dev_y):
    wins = targets.argmax(1)
    predictions = {k:v.argmax(1) for k,v in logits.items()}
    rows = []
    for c in range(8):
        other = [j for j in range(10) if j//2 != c//2]
        train = train_y == c
        held = dev_y == c
        require(count(train) == 50 and count(held) == 250, 'class denominator')
        u = torch.bincount(wins[train], minlength=10)[other].tolist()
        bins = {k:torch.bincount(v[held], minlength=10)[other].tolist()
                for k,v in predictions.items()}
        v = [d-a for a,d in zip(bins['A'],bins['D'])]
        rows.append(dict(label=c, rivals=other, admission=u, dev=bins, score=alignment(u,v)))
    return rows


def describe(values):
    if None in values:
        return dict(values=values, status='inconclusive')
    m = mean(values)
    sd = stdev(values)
    half = sd*3.182446305284263/2
    return dict(values=values, mean=m, span=[min(values),max(values)], sd=sd,
                positive=sum(x>0 for x in values), negative=sum(x<0 for x in values),
                t95=[m-half,m+half])


def decision(rows):
    require([r['seed'] for r in rows] == list(SEEDS), 'four seeds in order')
    def stats(fn):
        return describe([fn(r) for r in rows])
    pairs = [{k:stats(lambda r:r['pairs'][j]['contrasts'][k]) for k in ('rate','raw','scaled')}
             for j in range(4)]
    scores = [stats(lambda r:r['classes'][j]['score']) for j in range(8)]
    def dev_diff(r,k):
        return r['development']['D'][k]-r['development']['A'][k]
    dev = {k:stats(lambda r:dev_diff(r,k)) for k in
           ('newest_first','newest_earlier','global_pct','masked_pct','wrong_pair','within_error')}
    overall = stats(lambda r:mean(x['score'] for x in r['classes']))
    first = stats(lambda r:mean(x['score'] for x in r['classes'][:2]))
    def positive(x):
        return x['mean'] > 0 and x['positive'] >= 3
    rate,scaled = pairs[0]['rate'],pairs[0]['scaled']
    valid = 'mean' in rate and 'mean' in scaled
    signature = (positive(rate) and scaled['mean'] < 0 and scaled['negative'] >= 3
                 if valid else None)
    return dict(pairs=pairs, classes=scores, alignment=overall, first_alignment=first, dev=dev,
                wrong_rival=signature, development_alignment=positive(overall),
                newest_to_first=positive(dev['newest_first']))


def state_at(folder, k, arm):
    path = folder/(k+'.pt')
    require(sha(path) == arm['checkpoint_sha256'], 'model digest')
    state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    require(state['metadata'] == arm['checkpoint'] and
            all(torch.isfinite(v['momentum_buffer']).all()
                for v in state['optimizer']['state'].values()), 'checkpoint state')
    return state


def audit_seed(entry, archive, data_dir):
    seed = entry['seed']
    tracked, folder = BASE/str(seed), archive/str(seed)
    for filename,key in (('summary.json','sha256'),('cpu.json','cpu_sha256')):
        require(sha(tracked/filename) == sha(folder/filename) == entry[key], 'summary or CPU')
    report = json.loads((tracked/'summary.json').read_text())
    cpu = json.loads((tracked/'cpu.json').read_text())
    args,data,plan,expected = frozen.setup(seed,data_dir)
    require(cpu['seed'] == seed and cpu['verified'] and cpu['local_verified']
            and cpu['summary_sha256'] == entry['sha256'] and report['complete']
            and json.loads((folder/'manifest.json').read_text()) == expected
            and all(report[k] == v for k,v in expected.items()), 'archive provenance')
    frozen.check(report,args,plan,data)
    require(frozen.contrast(report['arms']) == report['delta'] == entry['delta'], 'prior outcomes')
    positions, targets, proofs = {}, {}, {}
    slots = None
    held = np.concatenate(data[2]).tolist()
    require(len(set(held)) == len(held) == 2500, 'holdout')
    for k,arm in report['arms'].items():
        require(json.loads((folder/(k+'.json')).read_text()) == arm, 'arm report')
        state = state_at(folder,k,arm)
        ids = [int(idx) for j in range(10) for idx in state['slots'][j]]
        require(len(set(ids)) == len(ids) == 500 and not set(held).intersection(ids)
                and all(int(data[1][idx]) == j//50 for j,idx in enumerate(ids))
                and (slots is None or ids == slots), 'ordered members')
        slots = ids
        del state
        frozen.check_targets(folder,k,arm,args,plan)
        bank = Targets.load(folder/(k+'.targets.pt'), arm['targets_sha256'])
        positions[k] = bank.positions
        targets[k] = bank.fetch(slots[:400])
        proofs[k] = dict(model=arm['checkpoint_sha256'], targets=arm['targets_sha256'],
                         first=bank.stamp(slots[:100]), state=arm['checkpoint']['state'])
    require(positions['A'] == positions['D'] and proofs['A']['first'] == proofs['D']['first']
            and targets['A'][:100].numpy().tobytes() == targets['D'][:100].numpy().tobytes(),
            'first targets or positions changed')
    return dict(folder=folder, seed=seed, slots=slots[:400], dev=held, targets=targets,
                report=report, cpu=cpu, proofs=proofs, entry=entry), data


def predict(job, name, data):
    start = time.monotonic()
    arm = job['report']['arms'][name]
    state = state_at(job['folder'],name,arm)
    model = build_model('resnet18','cifar10',10).eval().requires_grad_(False)
    model.load_state_dict(state['model'])
    del state
    fingerprint = model_fingerprint(model)
    require(arm['checkpoint']['state'] == fingerprint and
            all(not m.training for m in model.modules()), 'model mismatch')
    pre = Preprocess(torch.device('cpu'),0,False)
    calls = []
    def count_call(net, inputs, output):
        require(not net.training and not torch.is_grad_enabled() and
                output.device.type == 'cpu' and output.dtype == torch.float32
                and output.shape == (100,10) and torch.isfinite(output).all(), 'eval call')
        calls.append(len(output))
    hook = model.register_forward_hook(count_call)
    ids = job['slots']+job['dev']
    try:
        z = torch.cat([model(pre(data[0][ids[i:i+100]])) for i in range(0,len(ids),100)])
    finally:
        hook.remove()
    require(calls == [100]*29 and model_fingerprint(model) == fingerprint, 'BN or cost')
    return z.double(), dict(forwards=len(calls), rows=sum(calls), seconds=time.monotonic()-start,
                            unchanged=True)


def seed_result(job, data):
    require(np.concatenate(data[2]).tolist() == job['dev'], 'development order')
    targets = {k:t.double() for k,t in job['targets'].items()}
    y,held = data[1][job['slots']],data[1][job['dev']]
    costs, resident, dev, readouts = {}, {}, {}, {}
    for k in 'AD':
        z,costs[k] = predict(job,k,data)
        resident[k],dev[k] = z[:400],z[400:]
        readouts[k] = dev_stats(dev[k],held,job['report']['arms'][k],job['cpu']['cpu_fp32'][k])
        gc.collect()
    pairs = []
    for j in range(4):
        s = slice(100*j,100*j+100)
        t = {k:v[s] for k,v in targets.items()}
        z = {k:v[s] for k,v in resident.items()}
        stat = pair_stats(t,z,y[s])
        crosscheck(t,z,y[s],stat)
        pairs.append(stat)
    classes = class_rows(targets['A'],dev,y,held)
    for r in classes:
        u = np.array(r['admission'])/50.
        v = (np.array(r['dev']['D'])-r['dev']['A'])/250.
        require(abs(r['score']-np.dot(u-u.mean(),v-v.mean()))<1e-12, 'alignment')
    for k in 'AD':
        require(sum(sum(c['dev'][k]) for c in classes) == sum(readouts[k]['cross'][:4]),
                'dev histogram')
    return dict(seed=job['seed'], pairs=pairs, classes=classes, development=readouts,
                cost=costs, proof=job['proofs'], summary=job['entry']['sha256'],
                cpu=job['entry']['cpu_sha256'], verified=True)


def crosscheck(targets, logits, labels, stats):
    """Independently select rivals and reconstruct stratum summaries without more forwards."""
    def winner(v):
        return max(range(10), key=v.__getitem__)
    a = targets['A'].tolist()
    y = labels.tolist()
    js = [max((j for j in range(10) if j != c), key=v.__getitem__) for v,c in zip(a,y)]
    norm = lambda v: math.sqrt(sum((x-sum(v)/10)**2 for x in v))
    z = {k:v.tolist() for k,v in logits.items()}
    for wrong,tag in ((True,'wrong'),(False,'correct')):
        group = [i for i,c in enumerate(y) if (winner(a[i]) != c)==wrong]
        use = [i for i in group if all(norm(z[k][i])>0 for k in 'AD')]
        row = stats['strata'][tag]
        require(len(group)==row['n'] and len(use)==row['scaled_n'], 'stratum')
        for k in 'AD':
            m = [v[c]-v[j] for v,c,j in zip(z[k],y,js)]
            require(sum(winner(z[k][i])==js[i] for i in group)==row[k]['hits'], 'winner')
            if group:
                require(abs(mean(m[i] for i in group)-row[k]['raw'])<1e-10, 'raw')
            if use:
                require(abs(mean(m[i]/norm(z[k][i]) for i in use)-row[k]['scaled'])<1e-10,
                        'normalization')


@torch.inference_mode()
def run(archive, data_dir):
    start = time.monotonic()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(),
            'CPU scope')
    require(sha(BASE/'complete.json') == COMPLETE and
            sha(ROOT/'notes/phase19-target-quality-diagnostic.md') == DESIGN, 'frozen inputs')
    complete = json.loads((BASE/'complete.json').read_text())
    require(complete['complete'] and complete['status']=='fail' and
            tuple(r['seed'] for r in complete['rows'])==SEEDS, 'scope')
    jobs = []
    for entry in complete['rows']:
        job,data = audit_seed(entry,archive,data_dir)
        jobs.append(job)
        if len(jobs)<4:
            del data
        gc.collect()
    print('Verified eight checkpoints and target streams. First targets match.',flush=True)
    rows = []
    for job in jobs:
        rows.append(seed_result(job,data))
        print('Seed',job['seed'],'checked, 58 CPU forwards',flush=True)
    costs = [c for r in rows for c in r['cost'].values()]
    require(sum(c['forwards'] for c in costs)==232 and sum(c['rows'] for c in costs)==23200
            and not torch.cuda.is_initialized(), 'resource accounting')
    source = ['notes/phase19-rival-contract.md','experiments/phase19_rivals.py',
              'experiments/test_phase19_rivals.py']
    return dict(design=DESIGN, complete_sha256=COMPLETE, files={p:sha(ROOT/p) for p in source},
                exploratory=True, rows=rows, summary=decision(rows),
                cost=dict(forwards=232, images=23200, updates=0, torch=str(torch.__version__),
                          device='cpu', threads=torch.get_num_threads(),
                          interop=torch.get_num_interop_threads(), seconds=time.monotonic()-start,
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--data-dir',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    opt = parser.parse_args()
    require(not opt.out.exists(), 'output already exists')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = run(opt.archive,opt.data_dir)
    payload = json.dumps(result,indent=2,allow_nan=False)
    with opt.out.open('x') as stream:
        stream.write(payload+'\n')
