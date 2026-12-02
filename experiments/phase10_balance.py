"""Phase 10B: isolate classifier loss geometry in the matched CIFAR calibration."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .phase10_training import (BalancedMemory, Preprocess, partitions, make_schedules, slots_and_draws,
                               lr_at, old_score, build_model, clock, set_seed)

METHODS = ("legacy_masked", "unmasked_equal_exposure", "class_balanced",
           "balanced_periodic", "balanced_random", "balanced_old_loss")
TIMING = {"balanced_periodic", "balanced_random", "balanced_old_loss"}


def training_loss(logits, y, yr, task, method, window):
    pred = logits[:len(y)]
    if task and method == "legacy_masked":
        old = torch.arange(10, device=y.device) < 2*task
        pred = pred.masked_fill(old, torch.finfo(pred.dtype).min)
    current = F.cross_entropy(pred, y)
    old = F.cross_entropy(logits[len(y):], yr) if len(yr) else current.new_zeros(())
    if method in ("legacy_masked", "unmasked_equal_exposure") or not task:
        return current+(len(yr)/len(y))*old
    # Stable aggregate gradient across a complete timing window: the same
    # present-class mass each step, and all older class mass at the trigger.
    # Per-step variance and mixing still differ across schedules.
    return (current + task*(window if method in TIMING else 1)*old)/(task+1)


@torch.no_grad()
def eval_dual(model, xs, ys, held, preprocess, device, amp):
    model.eval()
    global_acc, oracle_acc, hist = [], [], []
    for task, rows in enumerate(held):
        cc = mc = 0
        pred = torch.zeros(10, dtype=torch.long, device=device)
        for indices in np.array_split(rows, max(1, math.ceil(len(rows)/128))):
            y = ys[indices].to(device)
            if not bool(((y//2)==task).all()):
                raise AssertionError("holdout label/task misalignment")
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(preprocess(xs[indices].to(device)))
            p = logits.argmax(1)
            cc += int((p==y).sum().item())
            mc += int(((logits[:,2*task:2*task+2].argmax(1)+2*task)==y).sum().item())
            pred += torch.bincount(p,minlength=10)
        global_acc.append(cc/len(rows))
        oracle_acc.append(mc/len(rows))
        hist.append(pred.cpu().tolist())
    model.train()
    return global_acc, oracle_acc, hist


def fit(args, method, xs, ys, schedules, held, device):
    set_seed(args.seed)
    amp = device.type=="cuda" and not args.no_amp
    model = build_model("resnet18","cifar10",10).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(),lr=args.lr,momentum=.9,weight_decay=5e-4,
                          nesterov=True,fused=device.type=="cuda")
    scaler = torch.amp.GradScaler(device.type,enabled=amp,init_scale=1024.)
    pre = Preprocess(device,args.seed*431+11,not args.no_aug)
    memory = BalancedMemory(args.buffer_size,args.seed)
    r = {k:0 for k in ("wake_examples","wake_steps","replay_examples","replay_steps",
                         "monitor_calls","monitor_examples","skipped_updates")}
    r.update({"method":method,"training_seconds":0.,"monitor_seconds":0.,"tasks":[]})
    for task, batches in enumerate(schedules):
        start=clock(device)
        schedule=slots_and_draws(len(batches),args.window,args.seed,task)
        seen, selected = set(), set()
        history=deque(maxlen=24)
        rng=torch.Generator(device=device)
        chosen=[]
        replay0 = r["replay_steps"]
        for s, ids in enumerate(batches):
            opt.param_groups[0]["lr"]=lr_at(args,s,len(batches))
            raw, labels=xs[ids],ys[ids]
            x, y = pre(raw.to(device), train=True), labels.to(device)
            band, offset = divmod(s,args.window)
            fire = bool(task)
            if task and method in TIMING:
                risk=None
                if method=="balanced_old_loss" or args.match_probe:
                    t0=clock(device)
                    risk=old_score(model,memory.draw(args.probe_size,task,-1,device),pre,amp)
                    r["monitor_calls"]+=1
                    r["monitor_examples"]+=args.probe_size
                    r["monitor_seconds"]+=clock(device)-t0
                if method=="balanced_periodic" or (method=="balanced_old_loss" and len(history)<4):
                    fire=s==schedule[band][0]
                elif method=="balanced_random":
                    fire=s==schedule[band][1]
                else:
                    fire=(offset==args.window-1 or risk>float(np.quantile(history,1-1/(args.window-offset))))
                if method=="balanced_old_loss":
                    history.append(risk)
                fire=fire and band not in selected
                if fire:
                    selected.add(band)
                    chosen.append(s)
            yr=y[:0]
            if fire:
                oldraw, yr = memory.draw(args.replay_per_wake*args.window,task,band,device)
                rng.manual_seed(args.seed*10007+task*1409+band)
                xr=pre(oldraw,train=True,generator=rng)
                if method not in TIMING:
                    k=offset*args.replay_per_wake
                    xr,yr=xr[k:k+args.replay_per_wake],yr[k:k+args.replay_per_wake]
                x=torch.cat((x,xr)).contiguous(memory_format=torch.channels_last)
                r["replay_examples"]+=len(yr)
                r["replay_steps"]+=1
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.float16,enabled=amp):
                loss=training_loss(model(x),y,yr,task,method,args.window)
            if not math.isfinite(float(loss.detach().item())):
                raise FloatingPointError(f"{method}: non-finite loss at task={task}, step={s}")
            scale=scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            r["skipped_updates"]+=scaler.get_scale()<scale
            r["wake_steps"]+=1
            r["wake_examples"]+=len(y)
            memory.admit(ids,raw,labels,seen)
        if task and method in TIMING and len(chosen)!=len(schedule):
            raise RuntimeError("timing quota violation")
        r["training_seconds"]+=clock(device)-start
        cl, oracle, hist=eval_dual(model,xs,ys,held[:task+1],pre,device,amp)
        r["tasks"].append({"class_il_by_task":cl,"task_masked_diagnostic":oracle,
                           "class_il_predictions_by_label_group":hist,"memory_examples":memory.size(),
                           "wake_steps":len(batches),"replay_steps":r["replay_steps"]-replay0,
                           "chosen_slots":chosen})
        print(json.dumps({"method":method,"task":task,"class_il":sum(cl)/len(cl),
                          "latest_class_il":cl[-1],"latest_task_masked":oracle[-1]}),flush=True)
    final=r["tasks"][-1]["class_il_by_task"]
    r["final_class_il_accuracy"]=sum(final)/len(final)
    r["final_last_task_accuracy"]=final[-1]
    r["final_old_accuracy"]=sum(final[:-1])/len(final[:-1])
    r["mean_forgetting"]=sum(max(row["class_il_by_task"][t] for row in r["tasks"][t:-1])-final[t]
                             for t in range(len(final)-1))/(len(final)-1)
    r["final_task_masked_diagnostic"]=sum(r["tasks"][-1]["task_masked_diagnostic"])/len(final)
    return r


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",required=True); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda"); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--tasks",type=int,default=5); p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--steps-per-epoch",type=int,default=0); p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--window",type=int,default=4); p.add_argument("--replay-per-wake",type=int,default=32)
    p.add_argument("--buffer-size",type=int,default=500); p.add_argument("--probe-size",type=int,default=16)
    p.add_argument("--lr",type=float,default=.08); p.add_argument("--warmup",type=int,default=32)
    p.add_argument("--holdout-limit",type=int,default=0)
    p.add_argument("--methods",choices=METHODS,nargs="+",default=list(METHODS[:4]))
    p.add_argument("--no-amp",action="store_true"); p.add_argument("--no-aug",action="store_true")
    p.add_argument("--match-probe",action="store_true")
    args=p.parse_args(argv)
    if (not 2<=args.tasks<=5 or args.buffer_size<10 or args.buffer_size%10 or
            min(args.window,args.epochs,args.batch_size,args.warmup,args.probe_size,args.replay_per_wake)<=0 or
            min(args.holdout_limit,args.steps_per_epoch)<0 or
            not math.isfinite(args.lr) or args.lr<=0 or len(set(args.methods))!=len(args.methods)):
        p.error("invalid development configuration")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("requested CUDA unavailable")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    xs,ys,train,held=partitions(args.data_dir)
    schedules,_=make_schedules(args,ys.numpy(),train)
    evals=[np.asarray(held[2*t][:args.holdout_limit or None]+held[2*t+1][:args.holdout_limit or None])
           for t in range(args.tasks)]
    paths=[Path(__file__),Path(__file__).with_name("phase10_training.py")]
    report={"protocol":"phase10b-class-balance-dev-v1","official_test_loaded":False,
            "primary_metric":"development Class-IL/global 10-way argmax; task-aware result diagnostic only",
            "smoke_only":bool(args.tasks<5 or args.holdout_limit),
            "hardware":torch.cuda.get_device_name(device) if device.type=="cuda" else str(device),
            "torch":str(torch.__version__),"config":{k:v for k,v in vars(args).items() if k not in ("data_dir","out")},
            "source_sha256":{z.name:hashlib.sha256(z.read_bytes()).hexdigest() for z in paths},"arms":[]}
    for method in args.methods:
        report["arms"].append(fit(args,method,xs,ys,schedules,evals,device))
        arms=report["arms"]
        budgets={k:len(set(a[k] for a in arms))==1 for k in ("wake_examples","wake_steps","replay_examples")}
        budgets["buffer_examples"]=len({a["tasks"][-1]["memory_examples"] for a in arms})==1
        ta=[a for a in arms if a["method"] in TIMING]
        budgets["timing_replay_steps"]=len({a["replay_steps"] for a in ta})<=1
        budgets["timing_probe_examples"]=len({a["monitor_examples"] for a in ta})<=1 if args.match_probe else None
        if any(v is False for v in budgets.values()):
            raise RuntimeError("matched budget failure")
        report["budget_checks"]=budgets
        report["complete"]=len(arms)==len(args.methods)
        tmp=args.out/"summary.tmp"
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        tmp.replace(args.out/"summary.json")
    return report


if __name__=="__main__":
    main()
