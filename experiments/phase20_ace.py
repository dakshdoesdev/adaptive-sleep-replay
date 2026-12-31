"""Phase 20 internals. Use experiments.phase20_guard for any execution."""
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import audit_phase17 as audit, phase17_coverage as pilot
from .phase10_balance import eval_dual
from .phase10_training import BalancedMemory, Preprocess
from .phase12_fixed_placement import hash_tensor, initialize, model_fingerprint, window_lr
from .phase15_calibration import checkpoint, digest, require, restore, save_json
from .phase20_protocol import (BIAS_FIELDS, ORDERS, SMOKE, commit_window, confusion,
                               contrast, decision, fingerprint, loss_and_bias,
                               reconstruct, snapshot_draw, supports)

ROOT = pilot.ROOT
PROPOSAL = 'bd84a37ed33b12e99e1a6efb5a415bf275d33c131be6304e31d1d6a08930bab8'
REGISTRATION = 'bf6ec27898bea2af8d186a594d7f1e3bc6f4140b1ad75fdaecb4d69cc52e0ea2'


def setup(seed, data_dir):
    require(seed in ORDERS or seed == SMOKE, 'unregistered seed')
    args,data,_,report = pilot.setup(seed == SMOKE,data_dir)
    baseline = ROOT/'artifacts/phase17_coverage/78'
    ref = json.loads((baseline/'summary.json').read_text())
    for k in ('runner','registration','sources','holdout','torch','gpu'):
        require(report[k] == ref[k], 'upstream source '+k)
    require(digest(Path(audit.__file__).read_bytes()) ==
            json.loads((baseline/'cpu.json').read_text())['verifier'], 'audit source')
    args.seed = seed
    y = data[1].numpy()
    train,_ = pilot.split_indices(y,False)
    plan = pilot.base.schedules(args,y,train)['er6']
    require(not set(plan.ravel()).intersection(np.concatenate(data[2])), 'held ID')
    files = ['notes/phase20-er-ace-proposal.md','notes/phase20-registration.md',
             'experiments/phase20_protocol.py','experiments/phase20_ace.py',
             'experiments/phase20_guard.py','experiments/phase17_replication.py',
             'experiments/audit_phase17.py','experiments/test_phase20_ace.py']
    hashes = {k:digest((ROOT/k).read_bytes()) for k in files}
    require((hashes[files[0]], hashes[files[1]]) == (PROPOSAL, REGISTRATION), 'protocol')
    report.update(phase20=hashes, order=ORDERS.get(seed,'RE'), config=vars(args),
                  er6_runner=report.pop('runner'), er6_registration=report.pop('registration'))
    return args,data,plan,report


def run_arm(name, args, data, plan, folder, reference=None):
    start = time.monotonic()
    xs,ys,held = data
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    model,initial = initialize(args,device)
    if reference:
        require(initial == reference['initial'], 'initialization')
    model.train()
    opt = torch.optim.SGD(model.parameters(),lr=args.lr,momentum=.9,
                          weight_decay=.0005,nesterov=True,fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=1024.)
    memory = BalancedMemory(500,args.seed)
    pre = Preprocess(device,args.seed*431+11,True)
    rng = torch.Generator(device=device)
    observed = torch.zeros(10,dtype=torch.bool)
    calls = {True:0,False:0}
    def count(module, inputs, z):
        require(bool(torch.isfinite(z).all()), 'nonfinite logits')
        calls[module.training] += 1
    hook = model.register_forward_hook(count)
    arm = dict(initial=initial,tasks=[],updates=0,wake=0,replay=0,skips=0,backwards=0)
    for t,block in enumerate(plan):
        tick = time.monotonic()
        h = {key:hashlib.sha256() for key in
             ('wake','wake_ids','wake_labels','replay','replay_ids','labels','rates',
              'crop_rng','wake_rng','supports','admissions','writes')}
        unique = set()
        current = singles = 0
        sums = dict.fromkeys(BIAS_FIELDS,0.)
        peak_error = 0.
        for s in range(0,len(block),4):
            lr = window_lr(args,s,432)
            opt.param_groups[0]['lr'] = lr
            if t:
                rid,labels = snapshot_draw(memory.slots,args.seed,t,s//4)
                require(torch.equal(ys[rid],labels) and bool(observed[labels].all()),
                        'replay membership')
                now = int((labels//2 == t).sum())
                require(s != 0 or now == 0, 'premature admission')
                current += now
                hash_tensor(h['replay_ids'],rid)
                hash_tensor(h['labels'],labels)
                rng.manual_seed(10007*args.seed+1409*t+s//4)
                hash_tensor(h['crop_rng'],rng.get_state())
                replay = pre(xs[rid].to(device),train=True,generator=rng)
                hash_tensor(h['crop_rng'],rng.get_state())
            # Transform positions together as in ER6. Fetch wake labels one step at a time.
            ids = torch.as_tensor(block[s:s+4].reshape(-1),dtype=torch.long)
            hash_tensor(h['wake_rng'],pre.generator.get_state())
            wake = pre(xs[ids].to(device),train=True)
            hash_tensor(h['wake_rng'],pre.generator.get_state())
            for j in range(4):
                part = slice(128*j,128*(j+1))
                ix = ids[part]
                y = ys[ix]
                present,observed = supports(observed,y)
                singles += int(present.sum()) == 1
                hash_tensor(h['supports'],torch.stack((present,observed)))
                hash_tensor(h['wake_ids'],ix)
                hash_tensor(h['wake_labels'],y)
                x = wake[part]
                if t:
                    sl = slice(32*j,32*(j+1))
                    x = torch.cat((x,replay[sl])).contiguous(memory_format=torch.channels_last)
                    y = torch.cat((y,labels[sl]))
                    require(torch.equal(y[128:],ys[rid[sl]]) and
                            torch.equal(x[128:],replay[sl]), 'replay delivery')
                    hash_tensor(h['replay'],x[128:])
                hash_tensor(h['wake'],x[:128])
                require(torch.equal(x[:128],wake[part]) and len(y)==len(x)==(160 if t else 128),
                        'wake delivery')
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    logits = model(x)
                loss,diag = loss_and_bias(logits,y.to(device),128,present.to(device),
                                          observed.to(device),t,name)
                require(math.isfinite(loss.item()), 'nonfinite loss')
                for key,value in diag.items():
                    sums[key] += value
                peak_error = max(peak_error,diag['identity_error'])
                scale = scaler.get_scale()
                scaler.scale(loss).backward()
                arm['backwards'] += 1
                scaler.step(opt)
                scaler.update()
                require(scaler.get_scale() >= scale, 'AMP skip')
                require(torch.cuda.max_memory_allocated() < 3.5*2**30, 'allocated GPU memory')
                h['rates'].update(lr.hex().encode())
                arm['updates'] += 1
                arm['wake'] += 128
                arm['replay'] += len(y)-128
            commit_window(memory,ids,ys[ids],unique,h)
        torch.cuda.synchronize()
        training_s = time.monotonic()-tick
        hashes = {k:v.hexdigest() for k,v in h.items()}
        if reference:
            require(hashes == reference['tasks'][t]['hashes'], 'stream divergence')
        require(all(torch.isfinite(x).all().item() for x in model.state_dict().values())
                and all(torch.isfinite(v['momentum_buffer']).all().item()
                        for v in opt.state.values()), 'nonfinite state')
        tick = time.monotonic()
        acc,masked,hist = eval_dual(model,xs,ys,held[:t+1],pre,device,True)
        eval_s = time.monotonic()-tick
        require(calls[True] == arm['backwards'] == arm['updates'] and
                all(int(m.num_batches_tracked)==arm['updates'] for m in model.modules()
                    if isinstance(m,torch.nn.BatchNorm2d)), 'training forwards or BN')
        metrics = dict(pilot.base.score(acc,masked,hist),**confusion(hist))
        row = dict(block=t, by_task=acc, masked=masked, hist=hist, metrics=metrics,
                   wake=arm['wake'],replay=arm['replay'],updates=arm['updates'],
                   current_replay=current,older_replay=(32*len(block) if t else 0)-current,
                   singletons=singles, bias={k:v/len(block) for k,v in sums.items()},
                   max_bias_error=peak_error, hashes=hashes, ids=digest(block.tobytes()),
                   memory=memory.size(),slots=fingerprint(memory.slots),
                   logical_bytes=3080*memory.size(),index_bytes=8*memory.size(),
                   cache_bytes=xs.nbytes+ys.nbytes,
                   momentum_bytes=sum(v['momentum_buffer'].nbytes for v in opt.state.values()),
                   training_seconds=training_s,evaluation_seconds=eval_s)
        arm['tasks'].append(row)
        meta = dict(arm=name,seed=args.seed,next_block=t+1,state=model_fingerprint(model))
        path = folder/(name+'.pt')
        sha = checkpoint(path,model,opt,scaler,pre,memory,meta)
        if args.steps_per_epoch or t+1 == args.tasks:
            with torch.no_grad():
                next(model.parameters()).zero_()
            require(restore(path,sha,model,opt,scaler,pre,memory) == meta and
                    model_fingerprint(model) == meta['state'] and
                    fingerprint(memory.slots) == row['slots'], 'checkpoint reload')
        arm.update(checkpoint=meta,checkpoint_sha256=sha,peak=torch.cuda.max_memory_allocated(),
                   train_forwards=calls[True],eval_forwards=calls[False])
        require(arm['peak'] < 3.5*2**30, 'allocated GPU memory')
        save_json(folder/(name+'.json'),arm)
        print(name,t+1,arm['updates'],metrics['global_pct'],round(time.monotonic()-start,2),
              flush=True)
    hook.remove()
    arm['seconds'] = time.monotonic()-start
    save_json(folder/(name+'.json'),arm)
    return arm


def check_arm(name,arm,args,data,plan):
    width = args.steps_per_epoch or 432
    size = 24 if args.steps_per_epoch else 500
    rates = digest(''.join(window_lr(args,s-s%4,432).hex() for s in range(width)).encode())
    require(arm['skips']==0 and arm['peak'] < 3.5*2**30, 'guard')
    reconstruct(args,plan,data[1],arm['tasks'])
    for t,row in enumerate(arm['tasks']):
        updates = (t+1)*width
        require(row['block']==t and row['ids']==digest(plan[t].tobytes())
                and row['hashes']['rates']==rates and row['memory']==100*(t+1)
                and row['logical_bytes']==3080*row['memory'], 'plan, memory or LR')
        require((row['updates'],row['wake'],row['replay'])==(updates,128*updates,32*t*width),
                'training exposure')
        hist = row['hist']
        require(len(hist)==len(row['by_task'])==len(row['masked'])==t+1
                and all(len(x)==10 and sum(x)==size for x in hist)
                and row['metrics']==dict(pilot.base.score(row['by_task'],row['masked'],hist),
                                         **confusion(hist)), 'evaluation')
        d = row['bias']
        require(set(d)==set(BIAS_FIELDS) and 0<=row['max_bias_error']<1e-12
                and abs(d['current_fraction']-row['current_replay']/(32*width))<1e-10
                and abs(d['wake_bias']-(d['wake_mass']-1)/(t+1))<1e-10
                and abs(d['replay_bias']-t*(d['replay_mass']-d['current_fraction'])/(t+1))<1e-10
                and abs(d['pair_bias']-d['wake_bias']-d['replay_bias'])<1e-10
                and (name!='E' or abs(d['wake_bias'])<1e-12), 'bias audit')
    require(arm['backwards']==arm['train_forwards']==arm['updates']==width*args.tasks
            and all(arm[k]==arm['tasks'][-1][k] for k in ('updates','wake','replay'))
            and arm['eval_forwards']==math.ceil(size/128)*args.tasks*(args.tasks+1)//2,
            'arm totals')
    json.dumps(arm,allow_nan=False)


def check_pair(report):
    arms = report['arms']
    require(''.join(arms)==report['order'] and arms['R']['initial']==arms['E']['initial'],
            'order or initialization')
    for r,e in zip(arms['R']['tasks'],arms['E']['tasks']):
        require(all(r[k]==e[k] for k in ('hashes','slots','current_replay',
                                          'older_replay','singletons')), 'matching')
    if report['smoke']:
        require('delta' not in report, 'smoke cannot enter decision')
    else:
        require(report['delta']==contrast(arms), 'paired contrast')


def run(seed,data_dir,folder):
    start = time.monotonic()
    args,data,plan,report = setup(seed,data_dir)
    require(torch.cuda.is_available() and torch.cuda.get_device_name()==report['gpu']
            and str(torch.__version__)==report['torch'], 'registered hardware or software')
    folder.mkdir(parents=True,exist_ok=False)
    save_json(folder/'manifest.json',report)
    arms = {}
    for name in report['order']:
        arm = run_arm(name,args,data,plan,folder,next(iter(arms.values()),None))
        check_arm(name,arm,args,data,plan)
        arms[name] = arm
        gc.collect()
    report.update(arms=arms,complete=True,seconds=time.monotonic()-start)
    if seed != SMOKE:
        report['delta'] = contrast(arms)
    check_pair(report)
    save_json(folder/'summary.json',report)


def verify(folder,data_dir,local):
    raw = (folder/'summary.json').read_bytes()
    r = json.loads(raw)
    args,data,plan,manifest = setup(r['config']['seed'],data_dir)
    require(r['complete'] and all(r[k]==v for k,v in manifest.items()), 'provenance')
    check_pair(r)
    states = {}
    if local:
        require(json.loads((folder/'manifest.json').read_text())==manifest,'manifest')
    for name,a in r['arms'].items():
        check_arm(name,a,args,data,plan)
        if local:
            require(json.loads((folder/(name+'.json')).read_text())==a, 'arm file')
            states[name] = audit.reload_cpu(folder,name,a,args,data)
    return dict(verified=True,local_verified=local,seed=args.seed,summary_sha256=digest(raw),
                cpu_fp32=states)


def summarize(folders,data_dir):
    require(0<len(folders)<=4, 'seed count')
    rows = []
    for seed,folder in zip(ORDERS,folders):
        proof = verify(folder,data_dir,False)
        cpu = (folder/'cpu.json').read_bytes()
        verified = json.loads(cpu)
        require(verified['verified'] and verified['local_verified']
                and seed==proof['seed']==verified['seed']
                and verified['summary_sha256']==proof['summary_sha256'], 'pair identity')
        r = json.loads((folder/'summary.json').read_text())
        for name,arm in r['arms'].items():
            v = verified['cpu_fp32'][name]
            t = arm['tasks'][-1]
            require(v['cuda_correct']==[round(500*a) for a in t['by_task']]
                    and v['cuda_cross']==t['metrics']['cross_by_pair']
                    and len(v['cpu_correct'])==len(v['cpu_cross'])==5, 'CPU audit')
        rows.append(dict(seed=seed,sha256=proof['summary_sha256'],
                         cpu_sha256=digest(cpu),delta=r['delta']))
    return decision(rows)
